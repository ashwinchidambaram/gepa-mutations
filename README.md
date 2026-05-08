# Prompt Optimization Research Framework

Research framework for comparing prompt optimization methods across multiple benchmarks. Evaluates novel optimization algorithms against [GEPA](https://arxiv.org/abs/2507.19457) (ICLR 2026 Oral) and other baselines.

## Status

Active experiments running on SupportVectors GPU cluster (Qwen3.5-27B). Hover benchmark complete across all methods. Remaining benchmarks in progress. Planned replication on Qwen3-8B (GEPA paper's original model) to validate that results generalize.

---

## Methods

### GEPA (Genetic-Pareto Prompt Evolution) — Baseline

The reference method from Agrawal et al. 2025. Evolutionary prompt optimization via reflective mutation: execute candidate on a minibatch, reflect on failures to produce "Actionable Side Information," rewrite the full prompt, accept if improved on the Pareto validation set.

- **Difference from GEPA:** N/A — this IS GEPA
- **Hypothetical pros:** Battle-tested, simple, fast (~2 min/seed with parallel eval)
- **Hypothetical cons:** No token efficiency control (prompts bloat to 500+ tokens), full-prompt rewrites are wasteful (most tokens unchanged), no convergence detection (always exhausts budget)

### RDRPE (Rate-Distortion Reflective Prompt Evolution)

An information-theoretic framework that marries GEPA's reflective evolution with the Information Bottleneck principle. Optimizes a 3D Pareto frontier over accuracy, token count, and consistency. Uses "Rate-Distortion Actionable Side Information" (RD-ASI) — contrastive dyadic traces that surface both WHY a failure occurred and WHERE tokens are wasted.

- **Difference from GEPA:** Dual mutation operators (70% compress, 30% merge) instead of full rewrites. Explicitly minimizes prompt length via information-theoretic pressure. Stops via Pareto stagnation rather than fixed budget.
- **Hypothetical pros:** Finds minimal sufficient prompts (~15 tokens vs GEPA's 500+). Best accuracy in experiments. Self-terminating (no wasted compute after convergence).
- **Hypothetical cons:** Higher variance between seeds. Reflector parsing can fail (~10-15% of generations). Sequential reflector calls limit parallelism of the outer loop.

### STAMP-V2/V3 (Sparse Token-Adaptive Meta-Prompting)

Budget-aware optimization via synergistic instruction bundles. Instead of rewriting the full prompt, STAMP proposes bundles of 2-4 related instructions, screens them on a diagnostic set, and promotes winners to a validation set. Maintains a Pareto frontier over score and token count with budget-aware UCB selection rotating through token targets.

- **Difference from GEPA:** Bundle-level mutations (not full rewrites). Two-tier evaluation (cheap diagnostic screening → expensive validation). Explicit token budgets as optimization axes. V3 adds convergence detection (stagnation patience) and larger diagnostic batches.
- **Hypothetical pros:** Low variance (most consistent across seeds). Principled exploration via UCB. V3 converges in ~10 min vs V2's 170 min.
- **Hypothetical cons:** High token consumption (14x more than GEPA in V2). Parallel variant loses quality (noisy screening under server contention). Bundle approach may struggle with tasks requiring holistic prompt restructuring.

### SCALPEL (Surrogate-guided Cluster-Aware Localized Patch Evolution with Lessons)

Replaces GEPA's expensive full-prompt rewrites with patch-only edits on addressable spans. Uses failure-mode clustering (k-means on embeddings) to amortize one reflection across many failures, successive-halving racing to cheaply identify winning candidates, and a learned LightGBM surrogate to skip low-probability evaluations.

- **Difference from GEPA:** Patch-only edits via span-addressable EDIT grammar (REPLACE/APPEND/DELETE/INSERT) instead of full rewrites. Successive-halving racing instead of flat Pareto validation. Persistent Lesson Book for cross-iteration knowledge transfer.
- **Hypothetical pros:** Token-efficient in theory (fewer total rollouts via racing). Structured edits are more targeted than full rewrites. Surrogate skips wasted evaluations.
- **Hypothetical cons:** Edit grammar too rigid for minimal seed prompts. Successive halving may be too aggressive on noisy tasks. Requires additional dependencies (sentence-transformers, lightgbm). Underperforms on hover specifically.

### ISO (Inductive Strategy Optimization)

Discovers task-specific skills via LLM reflection, then evolves candidates through tournament-style pruning and cross-mutation. Operates in two phases: skill discovery (analyze failures, generate strategy clusters) and tournament optimization (instantiate, evaluate, prune, reflect, mutate).

- **Difference from GEPA:** Explicit skill discovery phase before optimization. Tournament selection instead of Pareto. Multiple variants (grove, sprint, tide, lens, storm) with different aggressiveness profiles.
- **Hypothetical pros:** Strategy-level mutations (not just text rewrites). Multiple variant profiles let you trade off exploration vs exploitation.
- **Hypothetical cons:** Slow (~160 min/seed). Many variants to tune. Similar accuracy to GEPA on hover despite higher complexity.

---

## Experimental Setup

### Models

| Model | Role | Status |
|-------|------|--------|
| **Qwen3.5-27B** | Initial evaluation model | Active — hover complete, hotpotqa in progress |
| **Qwen3-8B** | GEPA paper's original model (primary target) | Planned — to validate results hold on the paper's exact setup |

### Configuration

| Parameter | Value |
|-----------|-------|
| Temperature | 0.6 (task) / 0.7 (reflection) |
| Top-p | 0.95 |
| Thinking mode | Disabled (Qwen3 series) |
| Seeds | 42, 123, 456, 789, 1024 |
| Seed prompt | "You are a helpful assistant." |
| LM interface | Direct HTTP (shared `ClusterLM` class) |
| Parallelism | 16 workers (where applicable) |

### Benchmarks

| Benchmark | Task | Test Size | Status |
|-----------|------|-----------|--------|
| **HoVer** | Multi-hop fact verification | 300 | Complete |
| HotpotQA | Multi-hop QA | 300 | Pending |
| IFBench | Instruction following | 300 | Pending |
| PUPA | Privacy redaction | 300 | Pending |
| LiveBench | Math reasoning | ~100 | Pending |
| AIME-2025 | Competition math | 30 | Pending |

---

## Results

### Hover Benchmark (Qwen3.5-27B, 5 seeds)

| Rank | Method | Mean | Std | Wall Clock/Seed | Tokens/Run |
|------|--------|------|-----|-----------------|------------|
| 1 | **RDRPE (par)** | **0.800** | 0.013 | ~5-22 min | ~556K |
| 2 | RDRPE (seq) | 0.751 | 0.034 | ~32 min | ~556K |
| 3 | STAMP-V3 | 0.749 | 0.057 | ~10 min | ~2M (est) |
| 4 | STAMP-V2 (seq) | 0.731 | 0.014 | ~170 min | ~6.4M |
| 5 | ISO (grove) | 0.707 | 0.025 | ~160 min | ~1M |
| 6 | GEPA | 0.703 | 0.028 | ~2 min | ~450K |
| 7 | STAMP-V2 (par) | 0.702 | 0.025 | ~45 min | ~6.4M |
| 8 | Baseline | 0.673 | 0.025 | — | — |
| 9 | SCALPEL (par) | 0.371 | 0.010 | ~60 min | ~2M |

*RDRPE par and STAMP-V3 results are from the ClusterLM run (2026-05-04). Some seeds still completing.*

**Key findings:**
- RDRPE achieves the best accuracy (+9.7 pts over GEPA) while using similar token budget (556K vs 450K)
- RDRPE discovers ultra-compressed prompts (~15 tokens) that just specify the output format constraint
- STAMP-V3's convergence detection (stagnation patience=10) cuts runtime from 170 min to 10 min with minimal accuracy loss
- SCALPEL's patch-edit approach fails on hover (below baseline) — the edit grammar is too rigid for a minimal seed prompt
- Parallel evaluation doesn't hurt RDRPE (actually improves it slightly due to more generations explored)

### Planned: Qwen3-8B (Primary Evaluation)

The above results use Qwen3.5-27B as an initial evaluation model for rapid iteration. The primary target is **Qwen3-8B** — the GEPA paper's exact model:
- All methods will be re-run on Qwen3-8B to validate that findings hold
- This is the model the paper reports all headline numbers on
- Qwen3-8B is less capable, so prompt quality matters more — method differences may be amplified
- Self-reflection (same model for both task and reflection) per the GEPA paper protocol

---

## Data Collection

### Metrics Collected Per Run

Every method produces `runs/{model_tag}/{benchmark}/{method}/{seed}/result.json` with:

| Field | Type | Purpose |
|-------|------|---------|
| `test_score` | float | Primary comparison metric — accuracy on held-out test set |
| `val_score` | float | Best validation score during optimization (overfitting detection) |
| `test_example_scores` | list[float] | Per-example binary scores for paired statistical tests (McNemar, bootstrap CI) |
| `best_prompt` | str | Final optimized prompt text (qualitative analysis, prompt length comparison) |
| `wall_clock_seconds` | float | Total runtime including optimization + test evaluation |
| `metadata.seed` | int | Random seed for reproducibility |
| `metadata.benchmark` | str | Which benchmark was evaluated |
| `metadata.method` | str | Which optimization method produced this result |
| `metadata.model_tag` | str | Which model was used (e.g., "qwen3.5-27b") |
| `metadata.seed_prompt` | str | Starting prompt before optimization |
| `metadata.inference_endpoint` | str | Which endpoint served the model |
| `metadata.timestamp` | str | ISO-format completion time |

### Method-Specific Metrics

| Field | Methods | Purpose |
|-------|---------|---------|
| `total_tokens_used` | RDRPE | Exact LM token budget consumed (all calls) |
| `token_breakdown` | RDRPE | Split: task_input, task_output, reflection_input, reflection_output |
| `total_generations` | RDRPE | Number of evolutionary generations before stopping |
| `stop_reason` | RDRPE | Why optimization stopped (pareto_stagnation / budget_exhausted) |
| `rounds_completed` | STAMP | Number of optimization rounds |
| `candidate_evals_used` | STAMP | Budget consumption (candidate-evals) |
| `frontier_size` | STAMP | Pareto frontier size at termination |
| `termination` | STAMP | Why stopped (budget_exhausted / frontier_stagnation) |
| `rollout_count` | GEPA, ISO | Number of LM evaluation calls |

### Statistical Analysis Capabilities

With `test_example_scores` collected for all methods, we can compute:
- **Paired bootstrap confidence intervals** on score differences between methods
- **McNemar's test** for significance of per-example improvements
- **Per-instance error analysis** — which examples does method A solve that B doesn't?
- **Variance decomposition** — seed variance vs method variance

---

## Repository Structure

```
src/
  gepa_mutations/          Shared infrastructure (benchmarks, metrics, models, CLI)
  iso_harness/             ISO optimizer + experiment orchestration
  stamp_v2/                STAMP optimization framework
  rdrpe/                   RDRPE optimization framework
  scalpel/                 SCALPEL optimization framework

scripts/raycluster/        Cluster runner scripts + configuration
configs/                   Experiment YAML configs
tests/                     Unit + validation tests (~320 tests)
gepa/                      GEPA submodule (v0.1.1, patched)
docs/                      Design decisions, method details, infrastructure guides
```

---

## Quick Start

### Install

```bash
git clone --recurse-submodules <repo-url>
cd gepa-mutations
pip install uv && uv sync
```

### Run experiments

```bash
export PYTHONPATH=src/rdrpe:src/stamp_v2:src/scalpel:src/iso_harness:src:$PYTHONPATH

# RDRPE parallel (recommended — best accuracy)
python scripts/raycluster/run_rdrpe_benchmark.py --benchmark hover --seeds 42 --parallel 16

# STAMP-V3 (recommended — best efficiency)
python scripts/raycluster/run_stamp_v2_benchmark.py --variant v3 --benchmark hover --seeds 42

# GEPA
python scripts/raycluster/run_gepa.py --benchmark hover --seeds 42

# Baseline
python scripts/raycluster/run_baseline.py --benchmark hover --seeds 42
```

### Run tests

```bash
uv run pytest tests/unit/rdrpe/ tests/stamp_v2/ tests/scalpel/ -q
```

---

## Known Issues

- SCALPEL underperforms on hover (patch-edit grammar too rigid for minimal seed prompts)
- RDRPE reflector has ~10-15% parse failure rate per generation (recovers gracefully)
- STAMP-V2 parallel variant loses ~3 pts quality vs sequential (noisy screening under contention)

See [CLAUDE/known_bugs_and_fixes.md](CLAUDE/known_bugs_and_fixes.md) for full details.

---

## License

MIT
