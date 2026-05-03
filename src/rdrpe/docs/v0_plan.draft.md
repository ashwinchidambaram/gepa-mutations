# RDRPE v0 — Implementation Plan

**Goal:** end-to-end RDRPE prototype on the SupportVectors raycluster (Qwen3.5-27B), benchmarked head-to-head against `dspy.GEPA` on HotpotQA + IFBench, gated by a 1-seed smoke test before any full sweep.

**Source of truth for behavior:** `src/rdrpe/docs/decisions.md`. Anything contradicting that file is a bug.

**Source of truth for the algorithm:** `src/rdrpe/IDEA.md`.

---

## Build order

The plan is staged so each phase ends in a runnable artifact. Don't start phase N+1 until phase N runs locally on a tiny synthetic case.

### Phase 0 — Repo plumbing (no algorithm yet)
**Goal:** RDRPE has its own importable Python package, registered in `pyproject.toml`, with config and runner stubs.

1. Add `[tool.uv.workspace]` member or relevant `[tool.hatch]` entry so `import rdrpe` resolves.
2. Create `src/rdrpe/config/default.yaml` with all hyperparameters from `decisions.md` (minibatch=8, pareto_pool=12, reflector_max_tokens=1024, mutation_mix=[0.7, 0.3], early_stop_patience=10, seeds=[42,123,456,789,1024], etc.).
3. Stub `src/rdrpe/experiments/run_rdrpe.py` — argparse only, prints the resolved config.
4. **Exit criterion:** `uv run python -m rdrpe.experiments.run_rdrpe --benchmark hotpotqa --seed 42 --dry-run` prints the config and exits 0.

### Phase 1 — Cluster client + ExecutionTrace
**Goal:** can call Qwen3.5-27B on the cluster, capture an `ExecutionTrace` per call.

1. `src/rdrpe/models/cluster_client.py` — thin wrapper around the existing `ClusterLM` pattern (see `feedback_cluster_lm_patterns.md` memory; handles both string and list inputs, has timeout). Two factory fns: `make_executor()` and `make_reflector()` — same endpoint, different sampling params (executor: greedy-ish, reflector: temp=0.6, top_p=0.95, max_tokens=1024).
2. `src/rdrpe/optimization/trace.py` — `ExecutionTrace` dataclass exactly as specified in D12, plus serialization to/from JSON.
3. `src/rdrpe/evaluators/runner.py` — given `(prompt, examples, executor)`, returns `list[ExecutionTrace]`. Uses a shared bounded thread pool (per `feedback_thread_pool_pattern.md` — never per-call ThreadPoolExecutor).
4. **Exit criterion:** unit test that runs 4 toy examples through the cluster, asserts every trace has non-empty `raw_output` and integer token counts.

### Phase 2 — Benchmarks: stratified sampling
**Goal:** sample 8-example minibatches stratified by `type` (HotpotQA) or `instruction_id` family (IFBench).

1. `src/rdrpe/data/sampler.py` — `StratifiedMinibatchSampler(dataset, stratify_key, minibatch_size, seed)`. Deterministic given seed.
2. Reuse the existing benchmark loaders from `src/gepa_mutations/benchmarks/`. **No fork.** Just thin wrappers in `src/rdrpe/data/{hotpotqa,ifbench}.py` that pull the benchmark and tag each example with its stratum.
3. **Exit criterion:** unit test asserts a 1000-example HotpotQA run produces minibatches with ≥2 of each type 99%+ of the time.

### Phase 3 — Pareto frontier (3D)
**Goal:** maintain a pool of candidates with 3D dominance (accuracy, token count, consistency).

1. `src/rdrpe/optimization/candidate.py` — `PromptCandidate` dataclass with id, text, parent_ids, mutation_kind ("compress"|"merge"|"seed"), accuracy, token_count, consistency, generation, scores_per_example.
2. `src/rdrpe/optimization/pareto.py` — `MultiObjectiveParetoFrontier(max_size=12)`. Dominance test per D9: $P_1$ dominates $P_0$ iff `acc_1 ≥ acc_0 AND tokens_1 ≤ tokens_0 AND consistency_1 ≥ consistency_0` (with at least one strict). Frequency-weighted parent sampling per spec.
3. `src/rdrpe/optimization/metrics.py` — `task_subset_variance(scores_per_example, strata)` → float. Returns `1 - variance` so larger = better consistency. Edge case from D10: if any subset has < 3 examples, fall back to global variance and log a warning.
4. **Exit criterion:** unit test with hand-crafted candidates verifies dominance pruning and parent sampling.

### Phase 4 — RD-ASI synthesizer
**Goal:** given a candidate's rollout traces, produce a structured RD-ASI artifact (utility_gradient + rate_gradient).

1. `src/rdrpe/prompts/rd_asi_synthesizer.txt` — prompt template instructing the model to (a) compare best-vs-worst trace from the same prompt across different inputs (D11), (b) emit JSON with `utility_gradient: str` and `rate_gradient: str`, (c) follow Level-A rhetoric on MI peaks (D3) — "identify high-leverage tokens to preserve, identify low-information filler to prune."
2. `src/rdrpe/optimization/rd_asi.py` — `RDASISynthesizer.synthesize(candidate, traces) -> RDASI`:
   - Pick `best_trace = max(traces, key=score)`, `worst_trace = min(traces, key=score)`.
   - Build the prompt from the template, call the reflector LM.
   - Parse JSON with strict schema validation (pydantic). On parse failure: 1 retry with stricter instructions, then mark RD-ASI as `degraded=True` and pass raw text to the Reflector.
   - Persist the RD-ASI to `<run_dir>/generations/<gen>/rd_asi.json` per D17.
3. **Exit criterion:** unit test using fixture traces produces a parseable RD-ASI; degraded path also tested.

### Phase 5 — Reflector (compression + merge)
**Goal:** generate a mutated candidate from RD-ASI, biased 70/30 between two strategies.

1. `src/rdrpe/prompts/reflector_compress.txt` — Minimal Modification Principle (D3), preserve high-leverage tokens, aggressively prune anything flagged in `rate_gradient`, only add new rules when `utility_gradient` indicates a *repeating* failure mode.
2. `src/rdrpe/prompts/reflector_merge.txt` — given two parents (one accuracy-strong, one rate-strong), graft the high-utility logic onto the concise grammatical structure of the rate-strong one.
3. `src/rdrpe/optimization/reflector.py`:
   - `mutate(parent, rd_asi, kind="compress") -> PromptCandidate`
   - `merge(parent_acc, parent_rate, rd_asi) -> PromptCandidate`
   - Reflector LM call uses `max_tokens=1024` (D16).
   - Output extracted from a fenced block (e.g. ```\nNEW PROMPT\n``` markers in the prompt template); parse failures → retry once → fall back to passing the parent through unchanged (logged).
4. **Exit criterion:** unit test produces a mutated candidate from a fixture parent + RD-ASI; the output is non-empty and structurally different from the parent.

### Phase 6 — Optimization loop
**Goal:** the actual RDRPE algorithm: select → execute → synthesize → mutate → curate → repeat, with token-budget tracking and early stopping.

1. `src/rdrpe/optimization/loop.py` — `RDRPEOptimizer.optimize(executor, reflector, dataset, token_budget) -> OptimizationResult`:
   - Initialize pool with seed prompt (D8).
   - Per generation:
     1. Sample a parent from the Pareto frontier (frequency-weighted).
     2. Sample a minibatch (D15).
     3. Execute parent on minibatch → traces.
     4. Score each trace, compute candidate accuracy and consistency.
     5. Insert candidate into pool (Pareto curation; pool capped at 12).
     6. Synthesize RD-ASI from these traces (Phase 4).
     7. Bernoulli draw `p=0.7`: compression mutation (1 parent) vs. merge mutation (sample 2 parents). Generate child candidate.
     8. Score the child on the same minibatch (so it enters the pool with comparable evaluation).
     9. Track cumulative tokens used (executor + synthesizer + reflector).
     10. Check stop conditions: token budget exhausted (D5), or Pareto frontier unchanged for 10 generations (D21).
   - Return `OptimizationResult(final_pool, history, total_tokens, stop_reason)`.
2. `src/rdrpe/optimization/logging_schemas.py` — JSONL writer for `<run_dir>/trajectory.jsonl` with one row per generation: gen, parent_id, child_id, mutation_kind, child_accuracy, child_tokens, child_consistency, frontier_size, frontier_changed, cumulative_tokens.
3. **Exit criterion:** end-to-end run on 5 toy examples completes without crashing; trajectory JSONL is well-formed.

### Phase 7 — GEPA budget calibration runner
**Goal:** run `dspy.GEPA` on the same setup, measure its total token spend, output a budget cap for RDRPE.

1. `src/rdrpe/experiments/run_gepa_baseline.py` — single-seed GEPA run on a benchmark, `max_metric_calls=150`, with TrackedLM-style total token counting wrapped around the cluster client. Writes `<run_dir>/result.json` with `final_test_accuracy`, `final_prompt`, `final_prompt_token_count`, `total_tokens_used` (D5 currency).
2. **Exit criterion:** smoke run on HotpotQA seed=42 completes; `total_tokens_used` is logged and reasonable.

### Phase 8 — RDRPE runner with calibrated budget
**Goal:** run RDRPE under the token budget measured in Phase 7.

1. `src/rdrpe/experiments/run_rdrpe.py` — fleshed out:
   - `--token-budget` arg (or auto-read from sibling GEPA run's `result.json`).
   - Wires Phase 1–6 together, persists everything to the standard run directory layout (D19).
   - Writes `result.json` with the same schema as the GEPA runner for direct comparison.
2. **Exit criterion:** smoke run on HotpotQA seed=42 completes within the budget; `result.json` validates against the schema.

### Phase 9 — `compare_optimizers.py` reporting
**Goal:** the final markdown table per the spec and D14.

1. `src/rdrpe/reports/compare_optimizers.py` — reads paired `<rdrpe>/result.json` and `<gepa>/result.json`, emits markdown table with columns: Test Accuracy, Total Optimization Tokens, Final Prompt Length, Compression Ratio (vs. seed), Average Inference Latency (test set).
2. Aggregates across seeds (mean ± std) when more than one seed is present.
3. **Exit criterion:** runs against Phase 7 + 8 outputs, produces a sensible table.

### Phase 10 — Smoke test on the cluster
**Goal:** Phase-1-of-D20 — 1 seed × 2 benchmarks × 2 methods, ~24h.

1. `scripts/raycluster/run_rdrpe_smoke.sh` — deploys current source via `rsync`, kicks off the 4-run smoke suite on `gho-vm-2` in tmux, tags results with `infra=raycluster`.
2. Monitor: hourly health check (existing pattern), Telegram on completion / failure.
3. **Exit criterion (gate to Phase 11):**
   - Both RDRPE runs completed without crashing.
   - RDRPE final prompts are coherent English (manual inspection — not gibberish, not empty, not the seed unchanged).
   - RDRPE accuracy within 10pp of GEPA on at least one benchmark.
   - RDRPE prompt length is *measurably shorter* than GEPA's on at least one benchmark.

If any of the gates fail: stop, diagnose, do not proceed to Phase 11.

### Phase 11 — Full sweep
**Goal:** 5 seeds × 2 benchmarks × 2 methods = 20 runs, ~60h+.

1. Same scaffold as Phase 10 but loops over all seeds.
2. Aggregate via Phase 9's reporter.
3. **Deliverable:** `experiments/04-rdrpe-v0-2026-05/REPORT.md` with the comparison table, qualitative observations on the resulting prompts, and a recommendation (continue → RunPod with Qwen3-8B, or revise the framework).

---

## Test discipline

- Each phase has unit tests in `tests/unit/rdrpe/test_<phase>.py`. No phase ships without them.
- Cluster-touching tests live in `tests/validation/rdrpe/` and are gated by an env var (don't run in normal `pytest tests/unit/`).
- Existing repo conventions for test layout apply.

---

## What this plan deliberately does NOT do

- No MIPROv2 / ISO / STAMP_v2 baselines (per D7 — v1 territory).
- No Level B/C MI peak detection (per D3 — v1 territory).
- No new benchmark integration (per D4 — v1 territory).
- No Qwen3-8B thinking-mode wiring (per D2 — promote-to-RunPod territory).
- No multi-step / agentic trace capture (per D12 — v1 territory).
- No piggybacked RD-ASI (per D17 — v1 cost optimization).
