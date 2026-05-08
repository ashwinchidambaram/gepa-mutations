# Optimization Methods

All methods optimize a system prompt for a target benchmark, starting from "You are a helpful assistant." They are evaluated on the same test set with identical scoring functions.

## Method Variants

| Method | Package | Runner Script | CLI | Result Dir |
|--------|---------|--------------|-----|------------|
| **Baseline** | — | `run_baseline.py` | `--benchmark hover` | `baseline/{seed}/` |
| **GEPA** | gepa (submodule) | `run_gepa.py` | `--benchmark hover` | `gepa/{seed}/` |
| **ISO** (5 variants) | `src/iso_harness/` | `run_iso.py` | `--benchmark hover --variant grove` | `iso_grove/{seed}/` |
| **STAMP-V2** (seq) | `src/stamp_v2/` | `run_stamp_v2_benchmark.py` | `--benchmark hover` | `stamp_v2/{seed}/` |
| **STAMP-V2** (par) | `src/stamp_v2/` | `run_stamp_v2_benchmark.py` | `--benchmark hover --parallel 16` | `stamp_v2_par/{seed}/` |
| **STAMP-V3** | `src/stamp_v2/` | `run_stamp_v2_benchmark.py` | `--benchmark hover --variant v3` | `stamp_v3/{seed}/` |
| **RDRPE** (seq) | `src/rdrpe/` | `run_rdrpe_benchmark.py` | `--benchmark hover` | `rdrpe/{seed}/` |
| **RDRPE** (par) | `src/rdrpe/` | `run_rdrpe_benchmark.py` | `--benchmark hover --parallel 16` | `rdrpe_par/{seed}/` |
| **SCALPEL** (par) | `src/scalpel/` | `run_scalpel.py` | `--benchmark hover --parallel 16` | `scalpel_par/{seed}/` |

All results live under `runs/qwen3.5-27b/{benchmark}/{method}/{seed}/result.json`.

---

## Method Descriptions

### GEPA (Genetic-Pareto)
- **Paper:** Agrawal et al. 2025, arXiv:2507.19457
- **Approach:** Evolutionary prompt optimization via reflective mutation + Pareto frontier over task subsets
- **Budget:** ~2400 rollouts for hover (paper-faithful)
- **Speed:** ~2 min/seed (16 parallel workers, direct HTTP)
- **Prompts:** Long, detailed (500-700 tokens)

### STAMP-V2 (Sparse Token-Adaptive Meta-Prompting)
- **Package:** `src/stamp_v2/`
- **Approach:** Budget-aware bundle optimization with diagnostic screening + validation promotion + Pareto frontier over score x token count
- **Budget:** 200 candidate-evals (exhausts budget every run)
- **Speed:** ~170 min/seed (sequential), ~45 min/seed (parallel 16 workers)
- **Prompts:** Medium length (~200 tokens), includes examples
- **Variants:**
  - `stamp_v2` — sequential evaluation, original
  - `stamp_v2_par` — parallel evaluation (16 workers), ~5 pts quality drop due to noisy screening under contention
  - `stamp_v3` — convergence detection (stagnation_patience=10), larger diagnostic batch (32), reduced budget (120), always parallel (16 workers)

### RDRPE (Rate-Distortion Reflective Prompt Evolution)
- **Package:** `src/rdrpe/`
- **Approach:** Information-theoretic optimization via Information Bottleneck. 3D Pareto frontier (accuracy x tokens x consistency). RD-ASI (Rate-Distortion Actionable Side Information) provides contrastive dyadic feedback. Dual mutation: 70% compress, 30% merge.
- **Budget:** Token-budget stopping (matched to GEPA) + Pareto stagnation early-stop (10 unchanged generations)
- **Speed:** ~32 min/seed (sequential), ~5-8 min/seed (parallel 16 workers, estimated)
- **Prompts:** Ultra-compressed (~15 tokens) — finds minimal sufficient instruction
- **Variants:**
  - `rdrpe` — sequential LM calls via LiteLLM
  - `rdrpe_par` — parallel evaluation (16 workers via ThreadPoolExecutor)

### SCALPEL (Surrogate-guided Cluster-Aware Localized Patch Evolution with Lessons)
- **Package:** `src/scalpel/`
- **Approach:** Patch-only edits via addressable-span EDIT grammar, failure-mode clustering (k-means on BGE embeddings), successive-halving racing (K=8, rungs [8,16,32,64]), LightGBM surrogate for skip policy, persistent Lesson Book
- **Budget:** Fixed iterations (11 for hover) with rollout-efficient racing
- **Speed:** ~1 hr/seed (parallel 16 workers)
- **Prompts:** Structured spans (S1-S6) materialized to clean text
- **Note:** Requires `sentence-transformers`, `lightgbm`, `mmh3` dependencies

### ISO (Inductive Strategy Optimization)
- **Package:** `src/iso_harness/`
- **Approach:** Discovery → Tournament → Pruning → Reflection loop. 5 variants (grove, lens, sprint, storm, tide) with different hyperparameter profiles.
- **Budget:** Varies by variant
- **Speed:** ~5-10 min/seed
- **Prompts:** Strategy-focused (~100-300 tokens)

---

## Hover Results (Qwen3.5-27B)

| Method | Mean (5 seeds) | Std | Wall Clock | Tokens |
|--------|---------------|-----|------------|--------|
| **RDRPE** | **0.751** | 0.034 | 32 min | 556K |
| STAMP-V2 (seq) | 0.731 | 0.014 | 170 min | 6.4M |
| ISO (grove) | 0.707 | 0.027 | ~8 min | ~1M |
| GEPA | 0.703 | 0.028 | 2 min | ~450K |
| STAMP-V2 (par) | 0.702 | 0.025 | 45 min | 6.4M |
| Baseline | 0.673 | 0.025 | — | — |
| SCALPEL (par, v1 bugs) | 0.371 | 0.010 | 60 min | ~2M |

---

## Key Differences

| Dimension | GEPA | RDRPE | STAMP-V2 | SCALPEL |
|-----------|------|-------|----------|---------|
| Mutation strategy | Full prompt rewrite | Compress/merge (70/30) | Bundle patches | Span-level EDIT grammar |
| Stopping | Budget exhausted | Pareto stagnation | Budget exhausted (v2) / Stagnation (v3) | Fixed iterations |
| Evaluation | Flat Pareto validation | 8-example minibatch | Diagnostic (16/32) → Validation (64) | Successive halving racing |
| Token efficiency | No constraint | Information Bottleneck (minimize) | Token-budget rotation | Surrogate skip policy |
| Parallelism | 16 workers (built-in) | Optional (--parallel) | Optional (--parallel / v3) | Optional (--parallel) |
| LM interface | Direct HTTP (ClusterLM) | LiteLLM (hosted_vllm) | Direct HTTP (OpenAICompatibleClient) | LiteLLM (hosted_vllm) |

---

## Running on Cluster

All scripts are in `scripts/raycluster/`. From `~/local-projects/gepa-mutations-cluster`:

```bash
# Set PYTHONPATH (adjust per method)
export PYTHONPATH=src/stamp_v2:src/rdrpe:src/scalpel:src/iso_harness:src:$PYTHONPATH

# STAMP-V3 (recommended)
python scripts/raycluster/run_stamp_v2_benchmark.py --variant v3 --benchmark hover --seeds 42 123 456 789 1024

# RDRPE parallel (recommended)
python scripts/raycluster/run_rdrpe_benchmark.py --parallel 16 --benchmark hover --seeds 42 123 456 789 1024

# SCALPEL parallel
python scripts/raycluster/run_scalpel.py --parallel 16 --benchmark hover --seeds 42 123 456 789 1024
```
