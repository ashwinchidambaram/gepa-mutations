"""Analyze RDRPE optimization trajectories to characterize the LiveBench collapse.

Reads runs/<MODEL_TAG>/<benchmark>/rdrpe_par/<seed>/trajectory.jsonl files (already
emitted by the RDRPE optimizer) and produces per-benchmark summaries of:

  - prompt token count over time (mean / final)
  - accuracy over time (minibatch + final test)
  - mutation mix (seed/compress/merge/etc.)
  - "regression events" — generations where mutation child_accuracy was lower
    than the running best yet still landed on the frontier
  - "compression collapse signature" — gen where token count drops > 50% AND
    accuracy drops > 10pp simultaneously

Hypothesis: on heterogeneous benchmarks (LiveBench math/code/reasoning),
aggressive compression early in the search throws away reasoning scaffolding
that's needed for the test set, but local minibatch accuracy stays okay because
each minibatch hits a narrow subdomain.

Usage:
  python3 scripts/raycluster/analyze_rdrpe_collapse.py --runs-dir runs/qwen3.5-27b
"""
from __future__ import annotations

import argparse
import json
import statistics as st
from collections import Counter, defaultdict
from pathlib import Path


def load_trajectory(path: Path) -> list[dict]:
    out = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return out


def summarize_one(benchmark: str, seed: int, traj: list[dict], result: dict | None) -> dict:
    if not traj:
        return {"benchmark": benchmark, "seed": seed, "empty": True}

    # Some trajectory entries are summary/header records that don't carry per-generation
    # fields. Filter to records that have the per-gen mutation+token+accuracy fields.
    gens = [
        g for g in traj
        if "mutation_kind" in g and "child_token_count" in g and "child_accuracy" in g
    ]
    if not gens:
        return {"benchmark": benchmark, "seed": seed, "empty": True, "raw_lines": len(traj)}

    mutations = Counter(g["mutation_kind"] for g in gens)
    degraded = sum(1 for g in gens if g.get("rd_asi_degraded"))
    fallback = sum(1 for g in gens if g.get("mutation_degraded") == "fallback")

    tok = [g["child_token_count"] for g in gens]
    acc = [g["child_accuracy"] for g in gens]
    traj = gens  # use filtered list for the rest
    seed_tok = tok[0]
    final_tok = tok[-1]

    # Regression events: child_accuracy < running max, but frontier_changed=True
    running_best = -1.0
    regressions = 0
    for g in traj:
        a = g["child_accuracy"]
        if g.get("frontier_changed") and a < running_best - 0.05:
            regressions += 1
        running_best = max(running_best, a)

    # Compression collapse: any gen where tokens drop >50% AND accuracy drops >10pp
    collapse_events = []
    for i in range(1, len(traj)):
        prev_tok = traj[i - 1]["child_token_count"]
        curr_tok = traj[i]["child_token_count"]
        prev_acc = traj[i - 1]["child_accuracy"]
        curr_acc = traj[i]["child_accuracy"]
        if prev_tok > 0 and curr_tok < 0.5 * prev_tok and curr_acc < prev_acc - 0.10:
            collapse_events.append({
                "gen": traj[i]["generation"],
                "mutation": traj[i]["mutation_kind"],
                "tok_drop": prev_tok - curr_tok,
                "acc_drop": prev_acc - curr_acc,
            })

    out = {
        "benchmark": benchmark,
        "seed": seed,
        "n_generations": len(traj),
        "test_score": (result or {}).get("test_score"),
        "seed_prompt_tokens": seed_tok,
        "final_prompt_tokens": final_tok,
        "max_prompt_tokens": max(tok),
        "min_prompt_tokens": min(tok),
        "median_prompt_tokens": int(st.median(tok)),
        "mean_minibatch_acc": round(st.mean(acc), 4),
        "median_minibatch_acc": round(st.median(acc), 4),
        "max_minibatch_acc": round(max(acc), 4),
        "mutations": dict(mutations),
        "rd_asi_degraded_count": degraded,
        "mutation_fallback_count": fallback,
        "regression_events": regressions,
        "collapse_events": collapse_events,
        "stop_reason": (result or {}).get("metadata", {}).get("stop_reason"),
    }
    return out


def aggregate_by_benchmark(rows: list[dict]) -> dict[str, dict]:
    by_b = defaultdict(list)
    for r in rows:
        if not r.get("empty"):
            by_b[r["benchmark"]].append(r)

    agg = {}
    for b, rs in by_b.items():
        finals = [r["final_prompt_tokens"] for r in rs]
        seeds_tok = [r["seed_prompt_tokens"] for r in rs]
        maxes = [r["max_prompt_tokens"] for r in rs]
        test_scores = [r["test_score"] for r in rs if r["test_score"] is not None]
        gens = [r["n_generations"] for r in rs]
        regs = [r["regression_events"] for r in rs]
        collapses = sum(len(r["collapse_events"]) for r in rs)

        all_mut = Counter()
        for r in rs:
            for k, v in r["mutations"].items():
                all_mut[k] += v

        agg[b] = {
            "n_seeds": len(rs),
            "test_score_mean": round(st.mean(test_scores), 4) if test_scores else None,
            "seed_prompt_tokens": int(st.median(seeds_tok)),
            "final_prompt_tokens_median": int(st.median(finals)),
            "final_prompt_tokens_range": [min(finals), max(finals)],
            "peak_prompt_tokens_median": int(st.median(maxes)),
            "compression_ratio": round(st.median(seeds_tok) / max(1, st.median(finals)), 2),
            "n_generations_median": int(st.median(gens)),
            "regression_events_total": sum(regs),
            "collapse_events_total": collapses,
            "mutation_mix": dict(all_mut),
        }
    return agg


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-dir", type=Path, default=Path("runs/qwen3.5-27b"))
    parser.add_argument(
        "--method",
        default="rdrpe_par",
        help="Which RDRPE method dir to analyze (rdrpe_par or rdrpe)",
    )
    parser.add_argument(
        "--benchmarks",
        nargs="+",
        default=["hotpotqa", "hover", "ifbench", "pupa", "livebench"],
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 456, 789, 1024])
    parser.add_argument("--out-json", type=Path, default=None, help="Optional path to write detailed JSON")
    args = parser.parse_args()

    rows = []
    for benchmark in args.benchmarks:
        for seed in args.seeds:
            traj_path = args.runs_dir / benchmark / args.method / str(seed) / "trajectory.jsonl"
            result_path = args.runs_dir / benchmark / args.method / str(seed) / "result.json"
            if not traj_path.exists():
                continue
            traj = load_trajectory(traj_path)
            result = json.loads(result_path.read_text()) if result_path.exists() else None
            rows.append(summarize_one(benchmark, seed, traj, result))

    agg = aggregate_by_benchmark(rows)

    print(f"\nRDRPE collapse analysis ({args.method})\n" + "=" * 60)
    header = f"{'bench':<10} {'test':>6} {'seed-tok':>9} {'peak-tok':>9} {'final-tok':>10} {'comp-x':>7} {'regs':>5} {'coll':>5} {'mutations':<40}"
    print(header)
    for benchmark in args.benchmarks:
        if benchmark not in agg:
            continue
        a = agg[benchmark]
        ts = f"{a['test_score_mean']:.3f}" if a['test_score_mean'] is not None else "  -  "
        muts = ", ".join(f"{k}={v}" for k, v in sorted(a["mutation_mix"].items(), key=lambda x: -x[1]))
        print(
            f"{benchmark:<10} {ts:>6} {a['seed_prompt_tokens']:>9} "
            f"{a['peak_prompt_tokens_median']:>9} {a['final_prompt_tokens_median']:>10} "
            f"{a['compression_ratio']:>7.2f} {a['regression_events_total']:>5} "
            f"{a['collapse_events_total']:>5} {muts}"
        )

    if args.out_json:
        args.out_json.write_text(json.dumps({"per_run": rows, "aggregate": agg}, indent=2))
        print(f"\nDetailed JSON written to {args.out_json}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
