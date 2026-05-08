# CARD-STAMP — Complexity-Adaptive Rate-Distortion Sparse Token-Adaptive Meta-Prompting

> **Source:** Hybrid design derived from Ashwin's RDRPE and STAMP-V3 specifications, plus follow-up design analysis. **Status:** Proposed implementation spec — ready for Claude Code scaffolding. **Primary Goal:** Build a prompt optimizer that compresses aggressively when detail is unnecessary, expands selectively when reasoning structure improves performance, and automatically learns the right tradeoff from validation evidence.

---

## Executive Summary

CARD-STAMP, short for **Complexity-Adaptive Rate-Distortion Sparse Token-Adaptive Meta-Prompting**, is a hybrid prompt optimization framework that combines the strongest parts of two prior methods:

1. **RDRPE — Rate-Distortion Reflective Prompt Evolution**

   - Excellent at discovering extremely short prompts for constrained tasks.
   - Optimizes over accuracy, token count, and consistency.
   - Treats prompt search as a compression problem: preserve only the instructions that materially improve output quality.

2. **STAMP-V3 — Sparse Token-Adaptive Meta-Prompting**

   - Excellent at incrementally building medium-length prompts for complex reasoning tasks.
   - Uses small instruction bundles, diagnostic screening, validation, budget-aware UCB selection, and Pareto-frontier convergence.
   - Adds detail only when failure clusters show that the current prompt lacks needed guidance.

The core insight behind CARD-STAMP is:

> The right prompt length is not fixed by the benchmark. It is learned from the marginal utility of tokens on observed failure clusters.

A binary task can still need reasoning instructions if errors are caused by evidence-decomposition failures. An open-ended task can still benefit from compression if the model already knows the reasoning pattern and only needs answer-format control. Therefore CARD-STAMP does not choose between RDRPE and STAMP globally. Instead, it routes each **failure cluster** to the most appropriate mutation type:

- **Compress** redundant or low-utility text.
- **Expand** with a small synergistic bundle when a failure cluster needs additional guidance.
- **Merge** complementary prompts from the Pareto frontier.
- **Reallocate** tokens by removing generic bloat and adding targeted high-value instructions.
- **Preserve** when the evidence is too noisy to justify mutation.

The result is a unified optimizer that learns a prompt's empirical distortion-rate curve and maintains a Pareto frontier of candidates across score, token count, robustness, and failure-cluster coverage.

---

## 1. Problem Statement

Prompt optimization has two opposite failure modes.

### 1.1 Instruction Bloat

Reflective prompt optimizers tend to add new rules, examples, and caveats every time they observe a failure. This often improves training-set performance but increases:

- prompt token cost,
- prefill latency,
- instruction interference,
- lost-in-the-middle risk,
- overfitting to diagnostic examples.

A long prompt is only justified if the extra tokens produce measurable generalization benefit.

### 1.2 Over-Compression

Compression-focused optimizers can remove reasoning scaffolds that are necessary for complex tasks. A short prompt such as:

```text
Answer directly.
```

may work well when the model already knows the task and only needs output-format control. But it can fail when the task requires:

- multi-hop decomposition,
- evidence aggregation,
- schema discipline,
- tool-use policy,
- mathematical scratchwork,
- answer normalization,
- hallucination prevention.

A compressed prompt is only justified if the removed tokens do not materially increase distortion.

### 1.3 The Hybrid Objective

CARD-STAMP treats prompt optimization as a **budgeted information-allocation problem**:

> Allocate prompt tokens only where they reduce task distortion more than they increase prompt complexity.

This means the optimizer must answer two questions repeatedly:

1. **Where are tokens wasted?**
2. **Where are more tokens needed?**

RDRPE is strong at the first question. STAMP is strong at the second. CARD-STAMP combines them in a single optimization loop.

---

## 2. Design Principles

### Principle 1 — Marginal Information per Token

Every token should justify itself by improving validation utility, reducing variance, or preventing a known failure mode.

For a mutation that changes prompt length by `ΔT` and validation utility by `ΔU`, estimate:

```text
marginal_token_utility = ΔU / ΔT
```

Positive high marginal utility supports expansion. Near-zero or negative marginal utility supports compression.

### Principle 2 — Route Failure Clusters, Not Whole Benchmarks

The optimizer should not globally label a dataset as “constrained” or “complex.” Instead, it should identify failure clusters and choose mutation actions locally.

Example:

| Failure Cluster                                    | Likely Mutation                 |
| -------------------------------------------------- | ------------------------------- |
| Output label casing errors                         | Compress / format constraint    |
| Multi-hop bridge entity failures                   | Expand                          |
| Redundant generic instructions                     | Compress                        |
| Prompt has useful details but too much boilerplate | Reallocate                      |
| One prompt solves format, another solves reasoning | Merge                           |
| Diagnostic signal is unstable                      | Preserve / increase sample size |

### Principle 3 — Expansion Must Be Earned

New instruction bundles should only be accepted when validation evidence shows that the improvement exceeds the cost of added tokens.

CARD-STAMP should not add detail just because the reflector can explain a failure. The reflector must propose a patch, but the evaluator must prove that the patch is worth keeping.

### Principle 4 — Compression Must Be Safe

Compression should not be destructive. Before removing a rule, example, or bundle, CARD-STAMP should estimate whether removal causes score degradation on hard examples, validation examples, or the specific cluster the instruction was meant to protect.

### Principle 5 — Reallocation Beats Simple Addition

The most important new mutation type is **token reallocation**:

> Remove low-value generic text and spend the saved budget on high-value cluster-specific guidance.

This is stronger than either pure compression or pure expansion.

---

## 3. Theoretical Framing

CARD-STAMP can be understood through four theoretical lenses:

1. **Information Bottleneck**
2. **Rate-Distortion Theory**
3. **Minimum Description Length / Structural Risk Minimization**
4. **Multi-Objective Pareto Optimization**

The framework should use these as design guidance, not as an excuse to overclaim universal guarantees.

---

### 3.1 Information Bottleneck View

Let:

- `X` = task input,
- `Y` = desired output,
- `π` = prompt,
- `fθ(X, π)` = model output under prompt `π`.

The goal is to find a compressed prompt that preserves task-relevant information:

```text
minimize complexity(π)
while preserving information about Y that improves fθ(X, π)
```

The idealized information-bottleneck objective is:

```text
L_IB(π) = I(Π_source; π) - β I(π; Y | X)
```

For implementation, exact mutual information is not available. CARD-STAMP uses empirical proxies:

| Theoretical Quantity     | Practical Proxy                                    |                                                |
| ------------------------ | -------------------------------------------------- | ---------------------------------------------- |
| `I(Π_source; π)`         | prompt token count, bundle count, example count    |                                                |
| \`I(π; Y                 | X)\`                                               | validation score, cluster-specific improvement |
| compression pressure `β` | adaptive token penalty                             |                                                |
| distortion               | task loss, error rate, 1 - F1, invalid output rate |                                                |

---

### 3.2 Rate-Distortion View

For each token budget `B`, define the best achievable distortion:

```text
D*(B) = min loss(π) subject to tokens(π) <= B
```

CARD-STAMP tries to approximate the distortion-rate frontier by maintaining candidates at different budgets:

```text
budgets = [16, 32, 64, 128, 256, 512, 1024]
```

For constrained tasks, the frontier should flatten early. A 16-token or 32-token prompt may be near-optimal.

For complex tasks, the frontier may improve substantially between 64 and 256 tokens before flattening.

The optimizer should learn this curve empirically instead of assuming it.

---

### 3.3 MDL / Structural Risk View

A prompt is a hypothesis. Longer prompts usually have higher capacity because they can encode more task-specific exceptions, examples, and heuristics.

CARD-STAMP should prefer the shortest prompt that is statistically close to the best validation score:

```text
select_shortest_near_best(frontier, delta=noise_floor)
```

This final selector is important. It prevents the optimizer from picking a long prompt whose apparent gain is smaller than validation noise.

---

### 3.4 Multi-Objective View

CARD-STAMP should not collapse all candidates to a single score during search. It should preserve a Pareto frontier over:

```text
(score, -tokens, -variance, cluster_coverage)
```

A candidate dominates another if it has:

- greater or equal score,
- fewer or equal tokens,
- lower or equal variance,
- greater or equal cluster coverage,
- and is strictly better on at least one dimension.

Because dominance may be too strict in noisy settings, implementation should support epsilon dominance.

---

## 4. Core Objective

CARD-STAMP uses a regularized utility objective for ranking, while preserving a Pareto frontier for diversity.

### 4.1 Regularized Objective

For a prompt candidate `π`:

```text
J(π) = U_hat(π) - β_c,t * T(π) - γ * C(π) - η * Var(π)
```

Where:

| Symbol     | Meaning                                                            |
| ---------- | ------------------------------------------------------------------ |
| `U_hat(π)` | estimated validation utility                                       |
| `T(π)`     | prompt token count                                                 |
| `C(π)`     | structural complexity: bundles, examples, rules                    |
| `Var(π)`   | score variance across batches/seeds/clusters                       |
| `β_c,t`    | adaptive compression pressure for failure cluster `c` at round `t` |
| `γ`        | penalty for structural complexity                                  |
| `η`        | penalty for instability                                            |

### 4.2 Why Cluster-Specific β Matters

A global token penalty is too blunt.

The optimizer should dislike tokens differently depending on why the model failed.

| Cluster Type           | Recommended β Behavior                     |
| ---------------------- | ------------------------------------------ |
| Format error           | High β: fix with short instruction         |
| Label normalization    | High β                                     |
| Multi-hop reasoning    | Lower β: allow reasoning scaffold          |
| Evidence aggregation   | Lower β                                    |
| Hallucination          | Medium-low β for grounding rules           |
| Arithmetic             | Medium β                                   |
| JSON schema invalidity | Medium-high β, concise schema often enough |
| High diagnostic noise  | Freeze β until more evidence               |

This is the core mechanism that lets CARD-STAMP recover RDRPE behavior on constrained tasks and STAMP behavior on complex tasks.

---

## 5. Conditional Dominance Claim

CARD-STAMP should not claim that it is universally better on every dataset. The correct theoretical claim is conditional.

### 5.1 Candidate Space Argument

Let:

- `Π_R` = candidates reachable by RDRPE-style compression and merge moves.
- `Π_S` = candidates reachable by STAMP-style expansion-bundle moves.
- `Π_H` = candidates reachable by CARD-STAMP.

Because CARD-STAMP includes both mutation families:

```text
Π_R ⊆ Π_H
Π_S ⊆ Π_H
```

Therefore, under perfect search and perfect selection:

```text
max_{π in Π_H} J(π) >= max_{π in Π_R} J(π)
max_{π in Π_H} J(π) >= max_{π in Π_S} J(π)
```

This is the cleanest mathematical justification for the hybrid.

### 5.2 Budgeted Selection Caveat

In real optimization, CARD-STAMP has a larger action space. Larger action spaces can waste budget. Therefore the hybrid is only expected to outperform if the router and screening stages avoid spending too much budget on low-value actions.

The practical guarantee should be stated as:

> If the router promotes only actions whose lower-confidence estimated net value is positive, and validation estimates are sufficiently reliable, then accepted mutations improve the regularized objective in expectation up to estimation error.

For mutation action `a`:

```text
net_value(a) = ΔU(a) - β * ΔT(a) - γ * ΔC(a) - η * ΔVar(a)
```

Accept only when:

```text
LCB(net_value(a)) > 0
```

Where `LCB` is a lower confidence bound from diagnostic and validation estimates.

---

## 6. System Architecture

CARD-STAMP has eight major components:

1. `CardStampOptimizer`
2. `Executor`
3. `FailureClusterer`
4. `ComplexitySignalEstimator`
5. `MutationRouter`
6. `Reflector`
7. `TwoTierEvaluator`
8. `ParetoFrontier`

---

### 6.1 `CardStampOptimizer`

The main loop. Responsible for:

- initializing candidates,
- selecting base candidates,
- running diagnostics,
- routing mutation actions,
- screening children,
- validating promoted children,
- updating the Pareto frontier,
- updating adaptive β values,
- checking convergence.

---

### 6.2 `Executor`

Runs a prompt candidate against a batch of examples.

Input:

```python
class ExecutionRequest(BaseModel):
    candidate: PromptCandidate
    examples: list[TaskExample]
    split_name: Literal["diagnostic", "validation", "test"]
    capture_traces: bool = True
```

Output:

```python
class ExecutionResult(BaseModel):
    candidate_id: str
    example_id: str
    prediction: str
    gold: str | None
    score: float
    loss: float
    valid_format: bool
    prompt_tokens: int
    output_tokens: int
    latency_ms: float | None = None
    trace: str | None = None
    error_type: str | None = None
    metadata: dict = Field(default_factory=dict)
```

Implementation requirements:

- Support async parallel evaluation.
- Track input and output tokens separately.
- Store raw traces where possible.
- Support deterministic settings for evaluation.
- Keep model client swappable: OpenAI-compatible, local vLLM/SGLang, or custom client.

---

### 6.3 `FailureClusterer`

Groups failures into interpretable clusters.

Input:

```python
list[ExecutionResult]
```

Output:

```python
class FailureCluster(BaseModel):
    cluster_id: str
    cluster_type: Literal[
        "format",
        "label_normalization",
        "reasoning",
        "evidence",
        "retrieval",
        "arithmetic",
        "schema",
        "hallucination",
        "metric_mismatch",
        "variance",
        "unknown",
    ]
    example_ids: list[str]
    failure_summary: str
    observed_patterns: list[str]
    representative_traces: list[str]
    estimated_severity: float
    recurrence_count: int = 1
```

Clustering can begin with heuristic rules and later be upgraded to LLM-assisted clustering.

Recommended initial heuristics:

| Signal                                                 | Cluster Type          |
| ------------------------------------------------------ | --------------------- |
| invalid JSON / malformed output                        | schema                |
| answer not in allowed labels                           | format                |
| casing or underscore mismatch                          | label\_normalization  |
| correct entity appears in trace but wrong final answer | answer\_normalization |
| answer unsupported by evidence                         | hallucination         |
| missing bridge entity or relation                      | reasoning/evidence    |
| high variance across repeated runs                     | variance              |

---

### 6.4 `ComplexitySignalEstimator`

Computes signals used by the router.

```python
class ComplexitySignals(BaseModel):
    output_entropy: float
    failure_cluster_entropy: float
    diagnostic_score_variance: float
    compression_sensitivity: float
    marginal_token_utility: float | None
    best_short_prompt_score: float | None
    best_long_prompt_score: float | None
    token_utility_curve: list[tuple[int, float]]
    noisy_screening: bool
    recommended_diagnostic_size: int
```

Core signals:

#### A. Output Entropy

Low entropy suggests constrained output space.

#### B. Failure Cluster Entropy

High entropy suggests many different failure types and may justify more detailed prompts.

#### C. Compression Sensitivity

Evaluate compressed variants of a prompt at different budgets.

```text
compression_sensitivity = (score_full - score_compressed) / (tokens_full - tokens_compressed)
```

High sensitivity means detail matters.

#### D. Marginal Token Utility

Use frontier history to estimate score gain per additional token.

#### E. Diagnostic Noise

Estimate whether diagnostic results are reliable enough to promote or reject bundles.

---

### 6.5 `MutationRouter`

Chooses the mutation mode for each failure cluster.

Output schema:

```python
class MutationDecision(BaseModel):
    cluster_id: str
    mode: Literal["compress", "expand", "merge", "reallocate", "preserve"]
    confidence: float
    expected_delta_score: float
    expected_delta_tokens: int
    expected_net_value: float
    beta_used: float
    rationale: str
```

Routing policy:

| Condition                                                              | Mode       |
| ---------------------------------------------------------------------- | ---------- |
| Format failure, low output entropy                                     | compress   |
| Redundant generic prompt text detected                                 | compress   |
| Multi-hop/evidence failures recurring                                  | expand     |
| High-performing long and short candidates have complementary strengths | merge      |
| Prompt has low-density text and cluster needs targeted guidance        | reallocate |
| Signal is noisy or contradictory                                       | preserve   |

---

### 6.6 `Reflector`

Generates candidate mutations.

The Reflector must support four mutation methods.

#### 6.6.1 Compression Mutation

Input:

- base prompt,
- rate gradient,
- protected instructions,
- target budget.

Output:

- shorter prompt,
- list of removed sections,
- rationale for why each removal should be safe.

Reflector instruction:

```text
Rewrite the prompt to reduce token count while preserving behavior on the specified protected failure clusters. Remove generic, duplicated, or low-utility instructions. Do not remove schema constraints, output labels, or high-density rules marked as protected. Return only the new prompt and a compact changelog.
```

#### 6.6.2 Expansion Bundle Mutation

This is the STAMP-style mutation.

Input:

- base prompt,
- failure cluster,
- representative failures,
- current token budget.

Output:

```python
class PatchBundle(BaseModel):
    bundle_id: str
    bundle_name: str
    failure_cluster: str
    patches: list[str]
    rationale: str
    expected_token_cost: int
    expected_failure_fix: str
```

Rules:

- Bundle size: 2–4 patches.
- Bundle must target one failure cluster.
- Bundle must be composable with the base prompt.
- Bundle must not rewrite the entire prompt.

#### 6.6.3 Merge Mutation

Combine complementary candidates.

Input:

- concise candidate,
- detailed candidate,
- cluster performance profiles.

Output:

- merged prompt that preserves the concise candidate's structure while importing only high-density rules from the detailed candidate.

#### 6.6.4 Reallocation Mutation

The most important CARD-STAMP-specific mutation.

Input:

- base prompt,
- low-density sections,
- target failure cluster,
- proposed high-value bundle.

Output:

- prompt with approximately neutral or reduced token count,
- removed text,
- added text,
- net token delta.

Example:

```text
Remove: "Be careful and think thoroughly before answering."
Add: "Resolve bridge entities before answering. Return the shortest answer span."
```

---

### 6.7 `TwoTierEvaluator`

CARD-STAMP inherits STAMP's diagnostic-screening and validation pattern.

#### Diagnostic Screening

Purpose: cheap rejection of bad candidates.

Recommended defaults:

```python
diagnostic_batch_size = 32
min_delta_score = 0.005
min_examples_improved = 1
max_examples_regressed = 4
confidence_level = 0.80
```

Adaptive diagnostic sizing:

- Use 32 examples by default.
- Increase to 48 or 64 when:
  - many candidates are borderline,
  - diagnostic variance is high,
  - one example changes the decision,
  - observed improvement is smaller than the noise floor.

#### Validation

Purpose: reliable frontier update.

Recommended defaults:

```python
validation_batch_size = 64
validation_confidence_level = 0.90
```

Validation should measure:

- score,
- prompt tokens,
- output tokens,
- latency,
- examples improved,
- examples regressed,
- cluster-specific score movement,
- variance if repeated evaluation is enabled.

---

### 6.8 `ParetoFrontier`

Maintains non-dominated candidates.

Candidate objectives:

```python
objectives = {
    "score": "maximize",
    "prompt_tokens": "minimize",
    "score_variance": "minimize",
    "cluster_coverage": "maximize",
}
```

Dominance rule:

```python
def dominates(a, b, eps):
    return (
        a.score >= b.score - eps.score and
        a.prompt_tokens <= b.prompt_tokens + eps.tokens and
        a.score_variance <= b.score_variance + eps.variance and
        a.cluster_coverage >= b.cluster_coverage - eps.coverage and
        at_least_one_strictly_better(a, b, eps)
    )
```

Frontier pruning:

- Keep at most `max_frontier_size` candidates.
- Preserve top candidates per budget tier.
- Preserve shortest-near-best candidate.
- Preserve highest-score candidate.
- Preserve low-variance candidate.

Recommended default:

```python
max_frontier_size = 50
```

---

## 7. Data Models

### 7.1 `PromptCandidate`

```python
class PromptCandidate(BaseModel):
    candidate_id: str
    prompt: str
    parent_ids: list[str] = Field(default_factory=list)
    mutation_type: Literal[
        "seed",
        "compress",
        "expand",
        "merge",
        "reallocate",
    ]
    bundles: list[PatchBundle] = Field(default_factory=list)
    removed_sections: list[str] = Field(default_factory=list)
    token_count: int
    created_round: int
    metadata: dict = Field(default_factory=dict)
```

### 7.2 `CandidateEvaluation`

```python
class CandidateEvaluation(BaseModel):
    candidate_id: str
    split_name: Literal["diagnostic", "validation", "test"]
    score_mean: float
    score_std: float | None = None
    prompt_tokens: int
    output_tokens_mean: float | None = None
    latency_ms_mean: float | None = None
    examples_improved: list[str] = Field(default_factory=list)
    examples_regressed: list[str] = Field(default_factory=list)
    cluster_scores: dict[str, float] = Field(default_factory=dict)
    valid_output_rate: float | None = None
```

### 7.3 `BetaState`

```python
class BetaState(BaseModel):
    global_beta: float
    beta_by_cluster_type: dict[str, float]
    beta_by_cluster_id: dict[str, float]
    history: list[dict] = Field(default_factory=list)
```

### 7.4 `OptimizationConfig`

```python
class CardStampConfig(BaseModel):
    max_rounds: int = 120
    stagnation_patience: int = 10
    diagnostic_batch_size: int = 32
    validation_batch_size: int = 64
    adaptive_diagnostic: bool = True
    diagnostic_batch_max: int = 64

    budget_targets: list[int] = [16, 32, 64, 128, 256, 512, 1024]
    max_frontier_size: int = 50

    ucb_alpha: float = 0.2
    initial_beta: float = 0.0005
    beta_update_rate: float = 0.15
    beta_min: float = 0.0
    beta_max: float = 0.01

    complexity_gamma: float = 0.0001
    variance_eta: float = 0.05

    min_delta_score: float = 0.005
    max_examples_regressed: int = 4
    min_examples_improved: int = 1

    enable_compression_mutations: bool = True
    enable_expansion_mutations: bool = True
    enable_merge_mutations: bool = True
    enable_reallocation_mutations: bool = True

    final_selection: Literal[
        "best_raw",
        "shortest_near_best",
        "best_under_budget",
        "pareto_all",
    ] = "shortest_near_best"

    near_best_delta: float = 0.01
```

---

## 8. Main Algorithm

```python
def optimize(seed_prompts, train_examples, validation_examples, config):
    frontier = ParetoFrontier(config)
    beta_state = BetaState(global_beta=config.initial_beta)

    for seed in seed_prompts:
        candidate = PromptCandidate.from_seed(seed)
        eval_result = evaluate(candidate, validation_examples.sample(config.validation_batch_size))
        frontier.add(candidate, eval_result)

    stagnation_count = 0

    for round_idx in range(config.max_rounds):
        base = select_candidate_budget_aware_ucb(frontier, config)

        diagnostic_batch = sample_diagnostic_batch(train_examples, config)
        diagnostic_results = executor.evaluate(base, diagnostic_batch)

        clusters = failure_clusterer.cluster(diagnostic_results)
        signals = complexity_estimator.estimate(
            base_candidate=base,
            diagnostic_results=diagnostic_results,
            clusters=clusters,
            frontier=frontier,
            beta_state=beta_state,
        )

        child_candidates = []

        for cluster in clusters:
            decision = mutation_router.decide(
                base_candidate=base,
                cluster=cluster,
                signals=signals,
                beta_state=beta_state,
                frontier=frontier,
            )

            if decision.mode == "preserve":
                continue

            children = reflector.mutate(
                mode=decision.mode,
                base_candidate=base,
                cluster=cluster,
                signals=signals,
                frontier=frontier,
            )

            child_candidates.extend(children)

        screened = two_tier_evaluator.screen(
            candidates=child_candidates,
            diagnostic_batch=diagnostic_batch,
            base_candidate=base,
            config=config,
        )

        validated = two_tier_evaluator.validate(
            candidates=screened,
            validation_examples=validation_examples,
            config=config,
        )

        frontier_changed = frontier.update(validated)

        beta_state = update_beta_state(
            beta_state=beta_state,
            validated_results=validated,
            clusters=clusters,
            config=config,
        )

        if frontier_changed:
            stagnation_count = 0
        else:
            stagnation_count += 1

        if stagnation_count >= config.stagnation_patience:
            break

    return select_final_candidate(frontier, config)
```

---

## 9. Candidate Selection

CARD-STAMP should inherit STAMP's budget-aware UCB selection, but extend it to include variance and β state.

```text
UCB(c) = score_c
       + α * sqrt(log(N) / n_c)
       - λ_B * max(0, tokens_c - B_t)
       - η * variance_c
```

Where:

- `B_t` rotates through target budgets,
- `n_c` is the number of times candidate `c` has been evaluated,
- `N` is the total candidate evaluations,
- `α` controls exploration,
- `λ_B` penalizes candidates above the current budget target.

Recommended budget rotation:

```python
budget_targets = [16, 32, 64, 128, 256, 512, 1024]
```

For complex tasks, the frontier should naturally populate the 128–512 region. For constrained tasks, the 16–64 region should dominate.

---

## 10. Adaptive β Update

β controls compression pressure.

### 10.1 Net Value of a Mutation

For candidate child `π_child` and parent `π_parent`:

```text
ΔU = U(child) - U(parent)
ΔT = tokens(child) - tokens(parent)
ΔC = complexity(child) - complexity(parent)
ΔVar = variance(child) - variance(parent)

net_value = ΔU - β * ΔT - γ * ΔC - η * ΔVar
```

### 10.2 Update Rule

If expansions repeatedly produce high positive net value, reduce β for that cluster type.

If expansions fail or compression preserves utility, increase β.

```python
def update_beta(old_beta, observed_marginal_utility, config):
    target_beta = max(config.beta_min, min(config.beta_max, observed_marginal_utility))
    return (1 - config.beta_update_rate) * old_beta + config.beta_update_rate * target_beta
```

### 10.3 Cluster-Specific Update

```python
for cluster_type in cluster_types:
    marginal_values = collect_recent_marginal_token_values(cluster_type)

    if not enough_data(marginal_values):
        continue

    if expansions_help(cluster_type):
        beta[cluster_type] *= 0.85
    elif compressions_safe(cluster_type):
        beta[cluster_type] *= 1.15

    beta[cluster_type] = clamp(beta[cluster_type], beta_min, beta_max)
```

This implementation is intentionally simple. The first version should favor understandable behavior over mathematical sophistication.

---

## 11. Mutation Details

### 11.1 Compression Mutation

Compression should be reflective, not blind.

Steps:

1. Identify repeated, generic, or low-density sections.
2. Mark protected sections:
   - output schema,
   - label set,
   - high-density accepted bundles,
   - examples with proven validation lift.
3. Ask reflector to compress.
4. Evaluate compressed child on diagnostic batch.
5. Promote only if score drop is within allowed threshold or net value is positive.

Diagnostic acceptance:

```text
score_child >= score_parent - compression_tolerance
and tokens_child < tokens_parent
```

Default:

```python
compression_tolerance = 0.005
```

### 11.2 Expansion Mutation

Expansion uses STAMP-style bundles.

Steps:

1. Select recurring failure cluster.
2. Ask reflector for 2–3 bundles.
3. Apply each bundle independently to base prompt.
4. Screen on diagnostic batch.
5. Validate promoted bundles.
6. Keep only if net value is positive.

Expansion acceptance:

```text
ΔU - β * ΔT > 0
```

Prefer lower-confidence-bound version:

```text
LCB(ΔU) - β * ΔT > 0
```

### 11.3 Merge Mutation

Use when two frontier candidates are complementary.

Complementarity can be estimated by:

- different cluster strengths,
- different examples improved,
- one short and one high-scoring,
- low overlap in failures.

Merge prompt should follow this instruction:

```text
Use the concise candidate as the base. Import only the instructions from the detailed candidate that explain its unique validation wins. Do not import generic caveats or duplicate rules.
```

### 11.4 Reallocation Mutation

Reallocation should be the preferred action when the prompt has both:

- removable low-density text,
- a recurring failure cluster needing targeted guidance.

Acceptance should allow neutral token count:

```text
ΔT <= small_positive_budget
and ΔU > 0
```

or:

```text
net_value > 0
```

This mutation is expected to be one of CARD-STAMP's main advantages over both RDRPE and STAMP.

---

## 12. Reflector Prompt Templates

### 12.1 Mutation Router Prompt

```text
You are the mutation router for a prompt optimizer.

Your job is to choose the best mutation mode for one failure cluster.

Allowed modes:
- compress: remove redundant or low-value prompt text
- expand: add a small 2–4 instruction bundle for this failure cluster
- merge: combine complementary candidates from the frontier
- reallocate: remove low-value text and replace it with targeted high-value guidance
- preserve: make no change because evidence is weak or noisy

Inputs:
- Base prompt
- Failure cluster summary
- Representative failures
- Complexity signals
- Current beta/token penalty
- Frontier summary

Choose the mode that maximizes expected validation utility after accounting for token cost.

Return JSON only:
{
  "mode": "compress|expand|merge|reallocate|preserve",
  "confidence": 0.0,
  "expected_delta_score": 0.0,
  "expected_delta_tokens": 0,
  "expected_net_value": 0.0,
  "rationale": "..."
}
```

### 12.2 Bundle Proposal Prompt

```text
You are proposing sparse instruction bundles for prompt optimization.

A bundle is a group of 2–4 related instructions that target exactly one failure cluster.

Do not rewrite the full prompt.
Do not add generic advice.
Do not add examples unless they are likely to fix this specific failure cluster.
Prefer compact, high-density instructions.

Return 2–3 candidate bundles as JSON:
[
  {
    "bundle_name": "...",
    "failure_cluster": "...",
    "patches": ["...", "..."],
    "rationale": "...",
    "expected_token_cost": 0,
    "expected_failure_fix": "..."
  }
]
```

### 12.3 Compression Prompt

```text
You are compressing a prompt while preserving task behavior.

Remove:
- generic encouragement
- duplicated rules
- vague reasoning advice
- instructions not connected to observed failures

Preserve:
- output format constraints
- label definitions
- high-density rules
- instructions tied to recurring failure clusters
- examples that have proven validation lift

Return JSON:
{
  "new_prompt": "...",
  "removed_sections": ["..."],
  "preserved_sections": ["..."],
  "rationale": "..."
}
```

### 12.4 Reallocation Prompt

```text
You are reallocating prompt tokens.

Goal:
Remove low-value text and replace it with targeted instructions that fix the specified failure cluster.

Constraints:
- Keep total token count similar or lower if possible.
- Do not add generic rules.
- Do not remove protected schema or label instructions.
- Make the added instruction more specific than the removed instruction.

Return JSON:
{
  "new_prompt": "...",
  "removed_text": ["..."],
  "added_text": ["..."],
  "net_token_delta_estimate": 0,
  "rationale": "..."
}
```

---

## 13. Implementation File Structure

Recommended package layout:

```text
src/card_stamp/
  __init__.py
  config.py
  optimizer.py

  data/
    schemas.py
    loaders.py
    splits.py

  evaluation/
    executor.py
    metrics.py
    two_tier_evaluator.py
    bootstrap.py

  optimization/
    candidate.py
    pareto.py
    selection.py
    beta.py
    convergence.py

  reflection/
    reflector.py
    prompts.py
    parsers.py

  routing/
    clusterer.py
    signal_estimator.py
    mutation_router.py

  mutations/
    compress.py
    expand.py
    merge.py
    reallocate.py

  models/
    base_client.py
    openai_compatible_client.py
    local_vllm_client.py

  experiments/
    run_card_stamp.py
    compare_optimizers.py
    analyze_frontier.py

  tests/
    test_pareto.py
    test_beta_update.py
    test_router.py
    test_mutations.py
    test_two_tier_evaluator.py
```

---

## 14. Build Plan for Claude Code

### Phase 1 — Core Data Structures

Implement:

- `PromptCandidate`
- `PatchBundle`
- `ExecutionResult`
- `FailureCluster`
- `ComplexitySignals`
- `MutationDecision`
- `CandidateEvaluation`
- `CardStampConfig`

Add unit tests for serialization and validation.

### Phase 2 — Pareto Frontier

Implement:

- dominance check,
- epsilon dominance,
- max frontier pruning,
- best per budget,
- shortest near best,
- highest raw score.

Unit tests:

- candidate dominates another,
- equal score but shorter prompt wins,
- higher score but much longer prompt stays non-dominated,
- epsilon dominance removes near-duplicates.

### Phase 3 — Evaluator

Implement:

- batch execution interface,
- metric adapter,
- token counting,
- diagnostic screening,
- validation promotion.

Use a fake deterministic model for tests before integrating real LLM clients.

### Phase 4 — Failure Clusterer

Start with heuristic clustering.

Implement:

- format error detection,
- schema error detection,
- wrong label detection,
- reasoning/evidence fallback,
- variance cluster if repeated outputs disagree.

Add optional LLM-assisted cluster summaries later.

### Phase 5 — Complexity Signal Estimator

Implement:

- output entropy,
- failure cluster entropy,
- diagnostic variance,
- marginal token utility from frontier,
- compression sensitivity hook.

For V1, compression sensitivity can be optional or run only every `k` rounds to control cost.

### Phase 6 — Mutation Router

Implement rule-based router first.

Then optionally add LLM router.

Rule-based default:

```python
if cluster.type in ["format", "label_normalization"]:
    return "compress"
elif cluster.type in ["reasoning", "evidence", "hallucination"] and cluster.recurrence_count >= 2:
    return "expand"
elif has_low_density_text and cluster.severity > threshold:
    return "reallocate"
elif complementary_candidate_exists:
    return "merge"
else:
    return "preserve"
```

### Phase 7 — Reflector and Mutations

Implement:

- compression mutation,
- expansion bundle mutation,
- merge mutation,
- reallocation mutation.

All reflector outputs must be parsed and validated. Invalid JSON should trigger one repair attempt, then reject.

### Phase 8 — Adaptive β

Implement:

- global β,
- cluster-type β,
- update from observed marginal utility,
- clamp to configured bounds,
- history logging.

### Phase 9 — Main Optimizer Loop

Implement `CardStampOptimizer.optimize()`.

Logging per round:

```json
{
  "round": 12,
  "base_candidate_id": "...",
  "base_score": 0.72,
  "base_tokens": 188,
  "clusters": [...],
  "mutation_decisions": [...],
  "screened_count": 4,
  "validated_count": 2,
  "frontier_size": 13,
  "best_score": 0.75,
  "shortest_near_best_tokens": 142,
  "beta_state": {...}
}
```

### Phase 10 — Comparison Script

Build `compare_optimizers.py` to compare:

- baseline prompt,
- RDRPE,
- STAMP-V3,
- CARD-STAMP,
- CARD-STAMP without compression,
- CARD-STAMP without expansion,
- CARD-STAMP without reallocation,
- CARD-STAMP global β only.

---

## 15. Experimental Protocol

### 15.1 Benchmarks

Use at least four task families:

| Task Family                   | Example Dataset            | Expected Best Behavior  |
| ----------------------------- | -------------------------- | ----------------------- |
| Binary fact verification      | HoVer                      | compression-heavy       |
| Multi-hop QA                  | HotpotQA                   | selective expansion     |
| Math reasoning                | GSM8K/MATH subset          | expansion + compression |
| Format-constrained extraction | synthetic JSON/schema task | concise schema prompts  |

### 15.2 Splits

Use strict splits:

```text
train/diagnostic pool: 100–150 examples
validation pool: 64–200 examples
test pool: 300–500 examples
```

Do not tune on test.

### 15.3 Metrics

Report:

| Metric                           | Description                                            |
| -------------------------------- | ------------------------------------------------------ |
| test score                       | final held-out performance                             |
| final prompt tokens              | prompt length                                          |
| score per 100 tokens             | token efficiency                                       |
| shortest near-best tokens        | MDL-style final selection                              |
| frontier hypervolume             | Pareto quality                                         |
| area under distortion-rate curve | performance across budgets                             |
| optimization cost                | total model tokens used during search                  |
| latency                          | average test-time latency                              |
| seed variance                    | stability                                              |
| accepted bundle density          | utility per added bundle token                         |
| compression safety rate          | percent compressed candidates with no significant loss |
| reallocation success rate        | percent reallocation mutations with positive net value |

### 15.4 Distortion-Rate Curve

For each optimizer, evaluate best candidates at budget tiers:

```text
16, 32, 64, 128, 256, 512, 1024
```

Plot:

```text
x-axis: prompt tokens
y-axis: test score or validation score
```

CARD-STAMP should be judged by the curve, not only by one selected final prompt.

---

## 16. Expected Empirical Behavior

### 16.1 On Constrained Tasks

CARD-STAMP should converge toward RDRPE-like prompts.

Expected signals:

- low output entropy,
- low failure-cluster entropy,
- low compression sensitivity,
- low marginal utility for added tokens,
- high β for format/label clusters.

Expected final prompt:

```text
Output exactly one label: supported or not_supported. No extra text.
```

### 16.2 On Complex Reasoning Tasks

CARD-STAMP should converge toward STAMP-like prompts, but with less bloat.

Expected signals:

- higher failure-cluster entropy,
- high compression sensitivity,
- positive marginal utility for reasoning bundles,
- lower β for reasoning/evidence clusters,
- useful reallocation of generic instructions into task-specific rules.

Expected final prompt:

- medium length,
- compact reasoning scaffold,
- answer-format instruction,
- maybe one short example if it validates.

### 16.3 On Mixed Tasks

CARD-STAMP should produce layered prompts:

- concise output contract,
- compact reasoning procedure,
- task-specific edge-case rule,
- no generic boilerplate.

---

## 17. Failure Modes and Mitigations

### 17.1 Diagnostic Overfitting

Problem: A bundle passes diagnostic screening because it fixes one lucky example.

Mitigation:

- adaptive diagnostic size,
- validation promotion,
- bootstrap confidence intervals,
- minimum improved examples,
- maximum regressed examples.

### 17.2 β Too High

Problem: Optimizer over-compresses and destroys reasoning scaffolds.

Mitigation:

- cluster-specific β,
- compression sensitivity tests,
- protect high-density bundles,
- keep highest-score candidate on frontier even if long.

### 17.3 β Too Low

Problem: Optimizer becomes STAMP/GEPA-like and bloats.

Mitigation:

- shortest-near-best final selector,
- bundle ablation,
- token reallocation,
- marginal utility threshold.

### 17.4 Router Mistakes

Problem: Router chooses expansion when compression was enough, or compression when expansion was needed.

Mitigation:

- generate multiple child types occasionally,
- use UCB-style exploration,
- preserve frontier diversity,
- log router decisions and outcomes for calibration.

### 17.5 Frontier Explosion

Problem: Too many non-dominated candidates.

Mitigation:

- epsilon dominance,
- max candidates per budget tier,
- behavior clustering,
- remove high-variance candidates.

### 17.6 Redundant Bundle Accumulation

Problem: Multiple accepted bundles say similar things.

Mitigation:

- semantic deduplication,
- periodic compression pass,
- bundle ablation,
- merge overlapping rules.

### 17.7 Few-Shot Overfitting

Problem: Examples improve validation but reduce generalization.

Mitigation:

- examples must pass held-out validation,
- prefer abstract rules when they match example performance,
- ablate examples separately,
- limit number of examples by budget tier.

### 17.8 Metric Hacking

Problem: Optimizer learns answer strings that exploit F1 or exact-match behavior without improving true correctness.

Mitigation:

- inspect answer length distribution,
- add semantic judge metric where appropriate,
- track invalid outputs separately,
- manually audit top candidates early in development.

---

## 18. Logging and Observability

CARD-STAMP should produce rich logs. This is not optional. Without logs, it will be difficult to debug router and β behavior.

### 18.1 Required Logs

Per round:

- selected base candidate,
- budget target,
- diagnostic score,
- failure clusters,
- complexity signals,
- mutation decisions,
- generated children,
- screened children,
- validation results,
- frontier changes,
- β updates,
- convergence status.

### 18.2 Required Artifacts

Save:

```text
runs/{run_id}/
  config.json
  round_logs.jsonl
  candidates.jsonl
  frontier.jsonl
  beta_history.jsonl
  cluster_history.jsonl
  final_report.md
  distortion_rate_curve.csv
```

### 18.3 Final Report

`final_report.md` should include:

- final selected prompt,
- frontier table,
- best per budget,
- score/token chart data,
- mutation acceptance rates,
- β trajectory,
- comparison to baselines,
- failure-mode notes.

---

## 19. Testing Strategy

### 19.1 Unit Tests

Required:

- Pareto dominance,
- epsilon dominance,
- candidate serialization,
- β update bounds,
- router rule outputs,
- screening thresholds,
- final selection logic.

### 19.2 Synthetic Tests

Create synthetic benchmarks where the correct behavior is known.

#### Test A — Compression Should Win

Task: Return one of two labels.

Expected: Optimizer selects short prompt.

#### Test B — Expansion Should Win

Task: Requires two-step transformation.

Expected: Optimizer adds reasoning bundle.

#### Test C — Reallocation Should Win

Seed prompt has generic bloat and missing specific in
