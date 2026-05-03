# RDRPE — Locked Decisions (v0)

Captured 2026-05-03. These supersede ambiguities in `IDEA.md`. Each decision
is the answer that v0 implements; deviations require a new entry below the
original (do not edit history).

---

## D1. Code reuse vs. independence
**Decision:** Reuse STAMP_v2 *patterns and ideas*, but **fork the code into `src/rdrpe/`** rather than importing from `src/stamp_v2/`.
- No `from stamp_v2 import …` anywhere in `src/rdrpe/`.
- We can copy a primitive (e.g. a Pareto sorter, a candidate dataclass) into `src/rdrpe/optimization/`, then specialize it for RDRPE's needs (3D dominance, token-count axis, RD-ASI).
- Rationale: clean ablation (RDRPE vs. STAMP_v2 vs. GEPA must be pairwise-comparable with no shared mutable surface) and freedom to evolve the algorithm without breaking STAMP_v2.

## D2. Testbed
**Decision:** **SupportVectors raycluster** for v0.
- Endpoint: `http://10.0.10.66:8123/v1`, model alias `openai/gpt-oss-120b` (Qwen3.5-27B underneath, 131K context).
- **No Qwen3 thinking-mode toggle** is available on this endpoint. The Reflector cannot rely on `enable_thinking=True` / `thinking_budget` semantics yet.
- **Adaptation for v0:** the Reflector budget is enforced via `max_tokens` on a single completion call. The "thinking budget" mechanism in the spec is **postponed** to the Qwen3-8B phase.
- If RDRPE shows merit on raycluster, promote to RunPod with native Qwen3-8B and re-enable the Thinking Budget regularizer.

## D3. Mutual Information Peaks — operationalization
**Decision:** **Level A (rhetorical)** for v0.
- The Reflector system prompt explicitly tells the model to identify and preserve high-leverage tokens and prune low-information filler — no measurement.
- IB framing still does real work: it shapes (1) the Reflector's instructions and (2) the Pareto axes (token count is a real, measured axis).
- **Promotion path:** if v0 shows promise but the Reflector keeps cutting the wrong spans, graduate to **Level B (ablation-based)**. Skip Level C (logprobs) until we're on a stable Qwen3-8B deployment with confirmed `logprobs` exposure.

## D4. Benchmarks for v0
**Decision:** **HotpotQA + IFBench.** Both already wired up. Different enough (multi-hop QA vs. instruction-following) to test cross-task generality without burning compute on new benchmark integration.

## D5. Budget parity vs. GEPA
**Decision:** **Match total LM token spend.**
- This is the only honest way to measure RDRPE's economic claim. If RDRPE's RD-ASI synthesis + Reflector calls don't count against its budget, the cost narrative is invalid.
- **Implementation:** track cumulative input + output tokens across all LM calls (executor rollouts, RD-ASI synthesis, reflector mutations). Stop when the budget matches GEPA's measured total spend.
- Pin GEPA at `max_metric_calls=150` (its native budget knob), measure its total token spend at completion, then run RDRPE under that same token cap. Repeat per benchmark.

## D6. Reflector model
**Decision:** **Same endpoint serves both Executor and Reflector** (single Qwen3.5-27B instance on the cluster).
- Self-contained, no external API costs, matches the spec's "single foundation model self-optimizes" claim.
- Switch to a separate stronger model only if reflection quality becomes the demonstrated bottleneck.

## D7. Other baselines besides GEPA
**Decision:** **GEPA only for v0.** Clean 1:1 head-to-head matches the spec's framing. Add MIPROv2 / ISO / STAMP_v2 once the RDRPE ↔ GEPA delta is verified.

## D8. Seed prompt
**Decision:** **`"You are a helpful assistant."`** (GEPA-canonical, matches existing repo runs for parity).

## D9. Generalization Entropy — direction
**Decision:** **Lower variance is better** (i.e. higher consistency dominates).
- Spec wording was misleading. Dominance test: candidate $P_1$ dominates $P_0$ iff $\text{var}(P_1) \leq \text{var}(P_0)$ on this axis.
- Equivalent formulation: store `consistency = 1 - variance` and use $\geq$ in the dominance test.

## D10. Generalization Entropy — operationalization
**Decision:** **Task-subset variance** (option 1).
- Lowest overhead (no embedding models, no reference scorer).
- Cross-benchmark comparable: most benchmarks ship with metadata categories we can partition on.
- v0 implementation per benchmark:
  - **HotpotQA:** partition by `type` field (`bridge` vs. `comparison`).
  - **IFBench:** partition by `instruction_id` family (e.g. length-constraint, format-constraint, content-constraint).
  - Variance = sample variance of mean-accuracy across the partition.
  - **Edge case:** if any subset has < 3 examples in the current minibatch, fall back to global variance for that step (don't crash; log a warning).

## D11. Dyadic RD-ASI comparison axis
**Decision:** **Same prompt × different inputs.**
- For a given candidate prompt, take its rollout across the minibatch, identify the worst-scoring input and the best-scoring input, and feed both traces (with their inputs) to the RD-ASI synthesizer.
- This isolates *which input properties trip the prompt's logic* — exactly what the Reflector needs.

## D12. Execution trace contents
**Decision:** v0 trace shape:
```python
@dataclass
class ExecutionTrace:
    prompt: str
    input: str
    raw_output: str
    parsed_answer: str
    score: float
    input_tokens: int
    output_tokens: int
```
- Sufficient for single-turn HotpotQA / IFBench.
- CoT and tool-call fields will be added if/when an agentic benchmark is wired up.

## D13. Mutation strategy mix
**Decision:** **70% compression / 30% Pareto-merge.**
- Compression-heavy ratio biases the engine toward the spec's stated novelty (token reduction).
- Merge keeps enough genetic diversity to escape local optima.
- v0 implements this as a per-step Bernoulli draw (p=0.7 for compression).

## D14. Win/loss verdict
**Decision:** **Markdown table only**, no scalar verdict for v0.
- We need empirical distribution of the accuracy / compression trade-off before hardcoding a winning threshold.
- Reporting columns: Test Set Accuracy, Total Optimization Tokens Expended, Final Prompt Length, Compression Ratio vs. seed, Average Inference Latency (test set).

## D15. Minibatch and population sizes
**Decision:**
- **Minibatch size:** 8 examples per generation.
- **Pareto pool max size:** 12 candidates.
- **Initial seed pool:** 1 (the canonical seed prompt; evolution generates the rest).

## D16. Reflector `max_tokens`
**Decision:** **1024** for the Reflector's completion call.
- Enough room for brief reasoning + the mutated prompt (typically < 400 tokens).
- Prevents accidental truncation of the output prompt itself.

## D17. RD-ASI synthesis as separate LM call
**Decision:** **Two LM calls per mutation** (synthesizer → Reflector).
- RD-ASI is emitted as structured JSON, persisted to disk per generation as `rd_asi.json`.
- Inspectable artifact for debugging the utility/rate gradients.
- v1 may piggyback to save cost once the gradients are verified stable.

## D18. HotpotQA stratified sampling
**Decision:** **Stratified minibatch sampling** by `type` (`bridge` vs. `comparison`).
- Guarantees ≥2 examples of each type per minibatch (size 8 → ~4/4 split).
- Eliminates the global-variance fallback path almost entirely.
- IFBench: stratify by `instruction_id` family when minibatch size permits; otherwise random sample (instruction families are too numerous to guarantee coverage at size 8).

## D19. Run directory layout
**Decision:** Standard repo convention.
```
experiments/04-rdrpe-v0-2026-05/runs/
  rdrpe/{hotpotqa,ifbench}/seed-{42,123,456,789,1024}/
  gepa/{hotpotqa,ifbench}/seed-{42,123,456,789,1024}/
```

## D20. Smoke test before full sweep
**Decision:** **Smoke test first.**
- Phase 1: 1 seed (42) × 2 benchmarks × 2 methods = 4 runs (~24h cluster time).
- Inspect: did RDRPE produce a coherent compressed prompt? Did the Reflector aggressively gut critical instructions?
- Phase 2 (gated on Phase 1): full 5-seed sweep = 20 runs (~60h+).

## D21. Early stopping
**Decision:** **Stop if Pareto frontier hasn't changed for 10 consecutive generations.**
- "No change" = identical set of non-dominated candidates by ID.
- Logged as `early_stop_reason: pareto_stagnation` in the run metadata.
- Token budget cap from D5 is the hard upper bound; early stopping is a soft lower bound that saves cluster time.
