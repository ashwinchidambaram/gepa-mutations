"""RDRPE v0 — compare_optimizers report (D14).

Walks a runs directory laid out as:
    <runs_dir>/<method>/<benchmark>/seed-<n>/result.json

Where <method> is "gepa" or "rdrpe", and <benchmark> is one of the configured
benchmarks (default: hotpotqa, ifbench).

Emits a markdown table with one row per (method, benchmark) aggregating across
seeds (mean +/- std when >= 2 seeds present; just the value when only 1 seed).

Per D14 (no scalar verdict): emits the table only — no winner declaration.
The table is the source of truth for human inspection.
"""

from __future__ import annotations

import argparse
import json
import logging
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RunResult:
    method: str
    benchmark: str
    seed: int
    test_accuracy: float
    total_tokens: int
    final_prompt_token_count: int
    seed_prompt_token_count: int  # taken from RDRPEConfig.seed_prompt
    wall_clock_seconds: float


def _load_one(path: Path, method: str, benchmark: str, seed: int) -> RunResult | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("could not read %s: %s", path, exc)
        return None

    metadata = data.get("metadata", {})
    return RunResult(
        method=method,
        benchmark=benchmark,
        seed=seed,
        test_accuracy=float(data.get("final_test_accuracy", 0.0)),
        total_tokens=int(data.get("total_tokens_used", 0)),
        final_prompt_token_count=int(data.get("final_prompt_token_count", 0)),
        seed_prompt_token_count=int(metadata.get("seed_prompt_token_count", 0)),
        wall_clock_seconds=float(metadata.get("wall_clock_seconds", 0.0)),
    )


def collect_results(runs_dir: Path, methods: list[str], benchmarks: list[str]) -> list[RunResult]:
    runs: list[RunResult] = []
    for method in methods:
        for benchmark in benchmarks:
            method_bench_dir = runs_dir / method / benchmark
            if not method_bench_dir.is_dir():
                continue
            for seed_dir in sorted(method_bench_dir.glob("seed-*")):
                try:
                    seed = int(seed_dir.name.removeprefix("seed-"))
                except ValueError:
                    continue
                result_path = seed_dir / "result.json"
                if not result_path.exists():
                    continue
                run = _load_one(result_path, method, benchmark, seed)
                if run is not None:
                    runs.append(run)
    return runs


@dataclass(frozen=True)
class AggregatedRow:
    method: str
    benchmark: str
    n_seeds: int
    test_acc_mean: float
    test_acc_std: float
    total_tokens_mean: float
    total_tokens_std: float
    final_prompt_tokens_mean: float
    final_prompt_tokens_std: float
    compression_ratio_mean: float           # 1 - final_tokens/seed_tokens; +ve = shorter
    compression_ratio_std: float
    wall_clock_seconds_mean: float
    wall_clock_seconds_std: float


def _agg(values: list[float]) -> tuple[float, float]:
    if not values:
        return 0.0, 0.0
    if len(values) == 1:
        return values[0], 0.0
    return statistics.fmean(values), statistics.stdev(values)


def aggregate(runs: list[RunResult]) -> list[AggregatedRow]:
    by_key: dict[tuple[str, str], list[RunResult]] = {}
    for r in runs:
        by_key.setdefault((r.method, r.benchmark), []).append(r)
    out: list[AggregatedRow] = []
    for (method, benchmark), rs in sorted(by_key.items()):
        accs = [r.test_accuracy for r in rs]
        toks = [float(r.total_tokens) for r in rs]
        prompt_toks = [float(r.final_prompt_token_count) for r in rs]
        seed_toks = [float(r.seed_prompt_token_count) for r in rs]
        # Compression ratio: 1 - final/seed; if seed_tokens==0 (missing metadata), report 0.
        ratios: list[float] = []
        for f, s in zip(prompt_toks, seed_toks):
            if s > 0:
                ratios.append(1.0 - (f / s))
        wall = [r.wall_clock_seconds for r in rs]
        a_mean, a_std = _agg(accs)
        t_mean, t_std = _agg(toks)
        p_mean, p_std = _agg(prompt_toks)
        c_mean, c_std = _agg(ratios)
        w_mean, w_std = _agg(wall)
        out.append(AggregatedRow(
            method=method, benchmark=benchmark, n_seeds=len(rs),
            test_acc_mean=a_mean, test_acc_std=a_std,
            total_tokens_mean=t_mean, total_tokens_std=t_std,
            final_prompt_tokens_mean=p_mean, final_prompt_tokens_std=p_std,
            compression_ratio_mean=c_mean, compression_ratio_std=c_std,
            wall_clock_seconds_mean=w_mean, wall_clock_seconds_std=w_std,
        ))
    return out


def _fmt_pm(mean: float, std: float, n: int, fmt: str = ".4f") -> str:
    if n <= 1:
        return f"{mean:{fmt}}"
    return f"{mean:{fmt}} ± {std:{fmt}}"


def render_markdown(rows: list[AggregatedRow]) -> str:
    header = (
        "| Method | Benchmark | Seeds | Test Acc | Total LM Tokens | "
        "Final Prompt Tokens | Compression Ratio | Wall Clock (s) |"
    )
    lines = [
        header,
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        n = r.n_seeds
        acc = _fmt_pm(r.test_acc_mean, r.test_acc_std, n)
        toks = _fmt_pm(r.total_tokens_mean, r.total_tokens_std, n, fmt=",.0f")
        ptoks = _fmt_pm(
            r.final_prompt_tokens_mean, r.final_prompt_tokens_std, n, fmt=".1f"
        )
        comp = _fmt_pm(r.compression_ratio_mean, r.compression_ratio_std, n)
        wall = _fmt_pm(
            r.wall_clock_seconds_mean, r.wall_clock_seconds_std, n, fmt=".1f"
        )
        lines.append(
            f"| {r.method} | {r.benchmark} | {n} | {acc} | {toks} | "
            f"{ptoks} | {comp} | {wall} |"
        )
    return "\n".join(lines)


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="compare_optimizers")
    p.add_argument(
        "--runs-dir", type=Path, required=True,
        help=(
            "Path to runs/ directory containing "
            "<method>/<benchmark>/seed-N/result.json files."
        ),
    )
    p.add_argument("--benchmarks", default="hotpotqa,ifbench",
                   help="Comma-separated benchmarks to aggregate.")
    p.add_argument("--methods", default="gepa,rdrpe",
                   help="Comma-separated methods to aggregate.")
    p.add_argument("--output", type=Path, default=None,
                   help="Optional output file (default: stdout).")
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    benchmarks = [b.strip() for b in args.benchmarks.split(",") if b.strip()]
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    runs = collect_results(args.runs_dir, methods, benchmarks)
    rows = aggregate(runs)
    md = render_markdown(rows)
    if args.output:
        args.output.write_text(md + "\n", encoding="utf-8")
    else:
        print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
