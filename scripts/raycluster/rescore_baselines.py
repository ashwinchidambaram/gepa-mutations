"""Re-score baseline test_outputs.json using canonical benchmark adapters.

The baseline runner (scripts/raycluster/run_baseline.py:score_example) implements
its own scoring logic that diverges from the canonical adapter scorers used by
all the optimization runners (gepa, rdrpe, stamp_v2, card_stamp, scalpel, iso).

Specifically:
  - LiveBench: baseline uses substring match after stripping all spaces; adapter
    uses word-boundary match with whitespace preserved. Baseline is much more
    lenient (false positives on short answers like "1" appearing inside "137").
  - AIME: baseline takes the last \\b\\d+\\b regex match; adapter tries explicit
    "Answer: N" / "boxed{N}" patterns first, falls back to last 1-3 digit int.
  - Hover: baseline uses indicator keyword lists; adapter extracts a structured
    verdict via _extract_hover_verdict.
  - PUPA: baseline uses word-overlap quality; adapter uses LLM-as-judge with
    word-overlap fallback.
  - HotpotQA, IFBench: baseline matches the adapter (word-boundary; structured
    instruction_ids respectively).

This script walks runs/<MODEL_TAG>/<benchmark>/baseline/<seed>/test_outputs.json,
re-scores each stored (response, example) pair via the canonical adapter, and
writes:
  - <baseline_dir>/result_canonical.json — re-scored test_score + per-example scores
  - prints a comparison table to stdout
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from collections import defaultdict


def load_examples(benchmark: str, seed: int) -> list:
    """Re-load the test set used at baseline-run time so we have ground-truth examples.

    The test_outputs.json only stores response strings + the input prefix; we need the
    full Example objects (with .answer, .pii_units, .instruction_ids, etc.) for scoring.
    """
    from gepa_mutations.benchmarks.loader import load_benchmark
    data = load_benchmark(benchmark, seed=seed)
    return list(data.test)


def score_with_adapter(benchmark: str, examples: list, responses: list[str]) -> list[float]:
    """Score (example, response) pairs using the canonical adapter for the benchmark."""
    from gepa_mutations.benchmarks.evaluators import (
        QAAdapter, HoVerAdapter, IFBenchAdapter, PUPAAdapter, LiveBenchAdapter, AIMEAdapter
    )
    if benchmark == "hotpotqa":
        adapter = QAAdapter(task_lm_callable=None)
    elif benchmark == "hover":
        adapter = HoVerAdapter(task_lm_callable=None)
    elif benchmark == "ifbench":
        adapter = IFBenchAdapter(task_lm_callable=None)
    elif benchmark == "pupa":
        adapter = PUPAAdapter(task_lm_callable=None, judge_lm=None)
    elif benchmark == "livebench":
        adapter = LiveBenchAdapter(task_lm_callable=None)
    elif benchmark == "aime":
        adapter = AIMEAdapter(task_lm=None)
    else:
        raise ValueError(f"Unknown benchmark: {benchmark}")

    scores = []
    for ex, resp in zip(examples, responses):
        try:
            score, _ = adapter._score(ex, resp)
        except Exception as exc:
            print(f"  WARN: scorer raised on benchmark={benchmark}: {exc}", file=sys.stderr)
            score = 0.0
        scores.append(float(score))
    return scores


def rescore_one(benchmark: str, seed: int, runs_dir: Path) -> dict | None:
    base_dir = runs_dir / benchmark / "baseline" / str(seed)
    outputs_path = base_dir / "test_outputs.json"
    result_path = base_dir / "result.json"
    if not outputs_path.exists() or not result_path.exists():
        return None

    outputs = json.loads(outputs_path.read_text())
    result = json.loads(result_path.read_text())

    # outputs is a list[{"input": ..., "response": ..., "score": ...}]
    responses = [o.get("response", "") for o in outputs]

    examples = load_examples(benchmark, seed)
    if len(examples) != len(responses):
        print(
            f"  WARN: {benchmark}/{seed}: {len(examples)} examples vs {len(responses)} responses; "
            f"truncating to min",
            file=sys.stderr,
        )
        n = min(len(examples), len(responses))
        examples = examples[:n]
        responses = responses[:n]

    new_scores = score_with_adapter(benchmark, examples, responses)
    new_test = sum(new_scores) / len(new_scores) if new_scores else 0.0

    old_test = result.get("test_score")
    out = {
        "benchmark": benchmark,
        "seed": seed,
        "old_test_score": old_test,
        "new_test_score": new_test,
        "delta": new_test - (old_test or 0.0),
        "n": len(new_scores),
        "n_disagree": sum(1 for a, b in zip(result.get("test_example_scores", []), new_scores) if a != b),
    }

    # Write canonical result
    canonical = dict(result)
    canonical["test_score"] = new_test
    canonical["test_example_scores"] = new_scores
    canonical["original_baseline_score"] = old_test
    canonical["scorer"] = "canonical_adapter_v1"
    (base_dir / "result_canonical.json").write_text(json.dumps(canonical, indent=2))
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-dir", type=Path, default=Path("runs/qwen3.5-27b"))
    parser.add_argument(
        "--benchmarks",
        nargs="+",
        default=["hotpotqa", "hover", "ifbench", "pupa", "livebench", "aime"],
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 456, 789, 1024])
    args = parser.parse_args()

    by_benchmark = defaultdict(list)
    for benchmark in args.benchmarks:
        for seed in args.seeds:
            r = rescore_one(benchmark, seed, args.runs_dir)
            if r is None:
                continue
            by_benchmark[benchmark].append(r)

    print()
    print(f"{'benchmark':<10}  {'old':>8}  {'new':>8}  {'delta':>8}  {'n_disagree':>11}  seeds")
    for benchmark in args.benchmarks:
        rows = by_benchmark[benchmark]
        if not rows:
            continue
        old = sum(r["old_test_score"] or 0.0 for r in rows) / len(rows)
        new = sum(r["new_test_score"] for r in rows) / len(rows)
        n_dis = sum(r["n_disagree"] for r in rows)
        n_total = sum(r["n"] for r in rows)
        seeds = ",".join(str(r["seed"]) for r in rows)
        print(f"{benchmark:<10}  {old:>8.4f}  {new:>8.4f}  {new-old:>+8.4f}  {n_dis:>5d}/{n_total:<5d}  {seeds}")
    print()


if __name__ == "__main__":
    main()
