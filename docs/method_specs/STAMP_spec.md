# STAMP — Sparse Token-Adaptive Meta-Prompting

> **Source:** Design spec evolved through iterative development, 2026-05-03.
> **Status:** Implemented (V2 + V3). Running experiments.

---

## Sparse Token-Adaptive Meta-Prompting: A Budget-Aware Framework for Synergistic Instruction Bundle Optimization

### The Fundamental Problem: Optimization Without Resource Awareness

Contemporary prompt optimization frameworks treat the search process as unbounded — they mutate, evaluate, and select candidates with no explicit model of the computational cost each candidate imposes at inference time. GEPA (Agrawal et al. 2025) demonstrates that reflective text-space optimization dramatically outperforms weight-space methods (GRPO) in sample efficiency, achieving up to 19% improvements with 35× fewer rollouts. However, GEPA's evolutionary loop contains a fundamental economic blind spot: it evaluates candidates exclusively on task accuracy, with no mechanism to penalize — or even measure — the token cost of the prompts it produces.

This oversight leads to three concrete pathologies in practice:

1. **Instruction Bloat.** Each reflective mutation cycle tends to ADD rules, examples, and caveats to handle edge cases discovered in the current minibatch. Over 50+ generations, prompts routinely swell to 500–1000 tokens. These bloated prompts increase inference cost linearly (prefill-dominated) and may trigger "lost in the middle" degradation where the model ignores instructions buried in excessive context.

2. **Evaluation Waste.** GEPA evaluates every candidate on a large Pareto validation set (~300 examples). When the optimizer produces 200+ candidates across a run, the majority of tokens are consumed by validation rollouts (96% by GEPA's own cost decomposition), not by the reflective mutations that actually improve the prompt.

3. **No Convergence Signal.** The optimizer runs until budget exhaustion, regardless of whether the frontier is still improving. In practice, most gains occur in the first 30–40% of the budget; the remaining 60–70% explores diminishing-returns territory without any mechanism to detect stagnation.

STAMP addresses all three pathologies through a unified framework built on three principles: **bundled synergistic mutations**, **tiered budget-aware evaluation**, and **Pareto-frontier convergence detection**.

---

### Core Insight: Synergistic Instruction Bundles

The fundamental unit of optimization in STAMP is not a full-prompt rewrite (as in GEPA) nor a single-instruction patch (as in ablation methods), but a **bundle** — a group of 2–4 related instructions that address a single failure cluster and are evaluated together as a synergistic unit.

The bundle abstraction captures a key observation from analyzing GEPA's successful mutations: improvements rarely come from isolated instruction additions. Instead, effective mutations typically involve a *cluster* of related changes — a formatting rule paired with an example that demonstrates it, or a reasoning strategy paired with an anti-pattern warning. These instructions are synergistic: they work together but provide minimal value in isolation.

By grouping related instructions and evaluating them as atomic units, STAMP:
- Tests synergistic combinations that per-instruction ablation would miss
- Reduces the search space (evaluate bundles, not individual instructions)
- Produces interpretable intermediate results (each accepted bundle has a named failure cluster, rationale, and measured utility)

---

### Architecture

#### Phase 1: Seed Evaluation

The optimization begins with a seed prompt (typically "You are a helpful assistant.") evaluated on a validation set to establish the baseline score. This seed candidate forms the initial Pareto frontier.

#### Phase 2: Iterative Bundle Optimization

Each round proceeds through four stages:

**Stage A: Candidate Selection (Budget-Aware UCB)**

Select a base candidate from the current Pareto frontier using a modified Upper Confidence Bound formula that incorporates token budget awareness:

$$UCB(c) = \bar{s}_c + \alpha \sqrt{\frac{\ln N}{n_c}} - \lambda \cdot \max(0, T_c - B_t)$$

Where $\bar{s}_c$ is the candidate's mean score, $n_c$ is its evaluation count, $N$ is the total evaluations, $T_c$ is the candidate's token count, and $B_t$ is the current target budget. The budget target rotates through a predefined set [64, 128, 256, 512, 1024] to ensure exploration across the token-efficiency spectrum.

**Stage B: Failure Clustering + Reflection**

Sample a diagnostic batch (32 examples in V3) and evaluate the base candidate. Cluster the failure modes (constraint violations, format errors, reasoning gaps) and present the failure analysis to a reflector LM. The reflector proposes 2–3 bundles, each targeting a specific failure cluster:

```json
{
  "bundle_name": "evidence_verification_exemplars",
  "failure_cluster": "multi_hop_reasoning",
  "patches": [
    {"patch": "Before answering, identify each claim component separately."},
    {"patch": "For each component, locate supporting evidence explicitly."},
    {"patch": "If any component lacks evidence, the claim is NOT_SUPPORTED."}
  ],
  "rationale": "Model fails to decompose multi-part claims."
}
```

**Stage C: Diagnostic Screening**

Each proposed bundle is applied to the base candidate and evaluated on the diagnostic batch. Screening criteria:
- `min_delta_score ≥ 0.005` — measurable improvement
- `min_examples_improved ≥ 1` — at least one example fixed
- `max_examples_regressed ≤ 4` — limited regression

Bundles that pass screening are promoted to full validation. This two-tier approach avoids wasting expensive validation evaluations on clearly bad bundles (the 96% token waste problem that GEPA suffers from).

**Stage D: Validation + Frontier Update**

Promoted bundles are evaluated on the full validation set (64 examples). If the new candidate (base + bundle) improves the Pareto frontier (higher score OR fewer tokens with comparable score), it's added to the frontier. The frontier is maintained via standard Pareto dominance: a candidate dominates another if it has ≥ score AND ≤ tokens with at least one strict inequality.

#### Phase 3: Convergence Detection (V3)

After each round, check if the frontier has changed (any new candidate added). If the frontier remains unchanged for `stagnation_patience` consecutive rounds (default: 10), terminate early. This captures the observation that once the optimizer exhausts productive failure clusters, further reflection produces only rejected bundles.

#### Phase 4: Best Selection

From the final Pareto frontier, select the "best" candidate via one of:
- `select_best_by_budget(frontier, budgets)` — best candidate per token budget tier
- `select_shortest_near_best(frontier, delta)` — shortest candidate within δ of the best score
- `best_raw` — highest absolute score regardless of length

---

### Key Design Decisions

| Decision | Choice | Rationale |
|----------|--------|-----------|
| Bundle size | 2–4 patches | Captures synergy without combinatorial explosion |
| Diagnostic batch | 32 examples (V3) | Enough signal for screening, cheap to evaluate |
| Validation batch | 64 examples | Sufficient for reliable score estimates |
| Stagnation patience | 10 rounds | Empirically, gains plateau by round 20–40 |
| Budget targets | [64, 128, 256, 512, 1024] | Spans the practical deployment range |
| UCB alpha | 0.2 | Mild exploration bonus (exploitation-heavy) |
| Screening threshold | delta ≥ 0.005 | Rejects noise-level improvements |
| Parallel workers (V3) | 16 | Parallelizes diagnostic + validation evaluation |

---

### Theoretical Motivation: Budget-Aware Multi-Objective Optimization

STAMP's optimization objective can be formalized as a constrained bi-objective problem:

$$\max_{\pi \in \Pi} \; s(\pi) \quad \text{subject to} \quad T(\pi) \leq B$$

Where $s(\pi)$ is the task accuracy of prompt $\pi$, $T(\pi)$ is its token count, and $B$ is the target budget. By rotating $B$ through multiple targets, STAMP traces the full Pareto frontier rather than collapsing to a single operating point.

The UCB selection mechanism provides theoretical regret guarantees: under standard bandit assumptions, the cumulative regret scales as $O(\sqrt{K \cdot T \cdot \ln T})$ where $K$ is the frontier size and $T$ is the number of rounds. The stagnation detector provides an adaptive stopping rule that fires when the estimated improvement rate drops below the noise floor.

---

### Comparison to GEPA

| Dimension | GEPA | STAMP |
|-----------|------|-------|
| Mutation unit | Full prompt rewrite | 2–4 instruction bundle |
| Evaluation | Flat: all candidates on full Pareto set | Tiered: diagnostic screening → validation |
| Token awareness | None | Explicit budget targets + Pareto over tokens |
| Stopping | Budget exhaustion | Convergence detection (V3) |
| Reflection input | Raw traces + ASI | Failure cluster analysis |
| Output | Single best prompt | Pareto frontier (best per budget tier) |
| Typical prompt length | 500–1000 tokens | 100–300 tokens |
| Token efficiency | ~450K tokens consumed | ~2M tokens (V3) / ~6.4M (V2) |
| Wall clock | ~2 min (parallel) | ~10 min (V3) / ~170 min (V2) |

---

### Variants

**STAMP-V2 (Original)**
- Budget: 200 candidate-evals (always exhausted)
- Diagnostic: 16 examples
- Parallel: optional (--parallel flag)
- Stopping: budget exhaustion only
- Wall clock: ~170 min/seed (sequential), ~45 min (parallel)

**STAMP-V3 (Efficient)**
- Budget: 120 candidate-evals (rarely reached)
- Diagnostic: 32 examples (less noisy screening)
- Parallel: always 16 workers
- Stopping: frontier stagnation (patience=10) — typically fires at round 10–20
- Wall clock: ~10 min/seed

---

### Experimental Results (Qwen3.5-27B)

#### Hover (Binary Fact Verification)

| Variant | Mean (5 seeds) | Std | Wall Clock |
|---------|---------------|-----|------------|
| STAMP-V3 | 0.722 | 0.052 | 10 min/seed |
| STAMP-V2 (seq) | 0.731 | 0.014 | 170 min/seed |
| STAMP-V2 (par) | 0.702 | 0.025 | 45 min/seed |
| GEPA | 0.703 | 0.028 | 2 min/seed |
| Baseline | 0.673 | 0.025 | — |

STAMP-V3 achieves similar accuracy to V2 in 1/17th the time. The stagnation detector correctly identifies when further optimization is futile.

#### HotpotQA (Multi-hop QA)

| Variant | Seed 42 | GEPA mean |
|---------|---------|-----------|
| STAMP-V3 | 0.750 | 0.773 |

STAMP-V3 approaches GEPA's performance on complex QA tasks where detailed instructions matter.

---

### Implementation

```
src/stamp_v2/
  config.py                 StampConfig + stamp_v3_defaults()
  optimization/
    stamp_optimizer.py      Main loop (seed eval → iterative bundles → convergence)
    reflector.py            Bundle proposal via failure clustering
    evaluator_runner.py     Two-tier evaluation (diagnostic + validation)
    budget_selection.py     Budget-aware UCB
    pareto.py               Frontier management
    prompt_candidate.py     Candidate with bundle history
    patch.py / patch_bundle.py  Bundle data structures
  models/
    openai_compatible_client.py  Direct HTTP (now uses shared ClusterLM)
  data/
    schemas.py              TaskExample, EvalResult, BenchmarkSplit
    synthetic_constraints.py  Synthetic benchmark for unit testing
```

---

### Future Directions

1. **Adaptive diagnostic size** — increase diagnostic batch when screening is noisy (many borderline bundles)
2. **Bundle decomposition** — if a bundle fails screening, try its individual patches
3. **Cross-seed warm-start** — initialize frontier from a prior seed's best candidates
4. **Hybrid with RDRPE** — use RDRPE's compression pass to identify minimal instructions, then STAMP's expansion pass to add detail where compression hurt
