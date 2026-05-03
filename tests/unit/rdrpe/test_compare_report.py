"""Unit tests for ``rdrpe.reports.compare_optimizers``.

Golden-file style: build a tmp_path tree with canonical-shape ``result.json``
files and verify collection, aggregation, and rendering behavior.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pytest

from rdrpe.reports.compare_optimizers import (
    aggregate,
    collect_results,
    main,
    render_markdown,
)

# ---------------------------------------------------------------------------
# Fixture: a 6-result tmp_path tree (gepa+rdrpe x hotpotqa{2 seeds}+ifbench{1})
# ---------------------------------------------------------------------------


def _write_result(
    runs_dir: Path,
    method: str,
    benchmark: str,
    seed: int,
    *,
    final_test_accuracy: float = 0.65,
    total_tokens_used: int = 120000,
    final_prompt_token_count: int = 12,
    seed_prompt_token_count: int | None = 5,
    wall_clock_seconds: float = 300.5,
    raw_text: str | None = None,
) -> Path:
    seed_dir = runs_dir / method / benchmark / f"seed-{seed}"
    seed_dir.mkdir(parents=True, exist_ok=True)
    out = seed_dir / "result.json"
    if raw_text is not None:
        out.write_text(raw_text, encoding="utf-8")
        return out
    metadata: dict = {
        "method": method,
        "benchmark": benchmark,
        "seed": seed,
        "wall_clock_seconds": wall_clock_seconds,
    }
    if seed_prompt_token_count is not None:
        metadata["seed_prompt_token_count"] = seed_prompt_token_count
    data = {
        "metadata": metadata,
        "final_test_accuracy": final_test_accuracy,
        "final_prompt": "x" * 10,
        "final_prompt_token_count": final_prompt_token_count,
        "total_tokens_used": total_tokens_used,
        "val_score": final_test_accuracy,
    }
    out.write_text(json.dumps(data), encoding="utf-8")
    return out


@pytest.fixture()
def six_result_tree(tmp_path: Path) -> Path:
    # gepa: hotpotqa seeds 42, 123; ifbench seed 42
    _write_result(tmp_path, "gepa", "hotpotqa", 42, final_test_accuracy=0.60)
    _write_result(tmp_path, "gepa", "hotpotqa", 123, final_test_accuracy=0.70)
    _write_result(tmp_path, "gepa", "ifbench", 42, final_test_accuracy=0.50)
    # rdrpe: hotpotqa seeds 42, 123; ifbench seed 42
    _write_result(tmp_path, "rdrpe", "hotpotqa", 42, final_test_accuracy=0.65)
    _write_result(tmp_path, "rdrpe", "hotpotqa", 123, final_test_accuracy=0.75)
    _write_result(tmp_path, "rdrpe", "ifbench", 42, final_test_accuracy=0.55)
    return tmp_path


# ---------------------------------------------------------------------------
# Collection + aggregation
# ---------------------------------------------------------------------------


def test_collect_results_finds_all_six(six_result_tree: Path):
    runs = collect_results(six_result_tree, ["gepa", "rdrpe"], ["hotpotqa", "ifbench"])
    assert len(runs) == 6
    methods = {r.method for r in runs}
    assert methods == {"gepa", "rdrpe"}
    benchmarks = {r.benchmark for r in runs}
    assert benchmarks == {"hotpotqa", "ifbench"}


def test_aggregate_groups_by_method_benchmark(six_result_tree: Path):
    runs = collect_results(six_result_tree, ["gepa", "rdrpe"], ["hotpotqa", "ifbench"])
    rows = aggregate(runs)
    assert len(rows) == 4
    by_key = {(r.method, r.benchmark): r for r in rows}
    assert by_key[("gepa", "hotpotqa")].n_seeds == 2
    assert by_key[("gepa", "ifbench")].n_seeds == 1
    assert by_key[("rdrpe", "hotpotqa")].n_seeds == 2
    assert by_key[("rdrpe", "ifbench")].n_seeds == 1


# ---------------------------------------------------------------------------
# Markdown rendering
# ---------------------------------------------------------------------------


def test_render_markdown_two_seed_row_has_pm_notation(six_result_tree: Path):
    runs = collect_results(six_result_tree, ["gepa", "rdrpe"], ["hotpotqa", "ifbench"])
    rows = aggregate(runs)
    md = render_markdown(rows)
    # Find the gepa/hotpotqa row (n=2) and verify it has ' ± '.
    gepa_hotpot_lines = [
        line for line in md.splitlines()
        if line.startswith("| gepa | hotpotqa |")
    ]
    assert len(gepa_hotpot_lines) == 1
    assert " ± " in gepa_hotpot_lines[0]


def test_render_markdown_single_seed_row_no_pm(six_result_tree: Path):
    runs = collect_results(six_result_tree, ["gepa", "rdrpe"], ["hotpotqa", "ifbench"])
    rows = aggregate(runs)
    md = render_markdown(rows)
    gepa_ifbench_lines = [
        line for line in md.splitlines()
        if line.startswith("| gepa | ifbench |")
    ]
    assert len(gepa_ifbench_lines) == 1
    assert " ± " not in gepa_ifbench_lines[0]


# ---------------------------------------------------------------------------
# Compression ratio convention
# ---------------------------------------------------------------------------


def test_compression_ratio_positive_when_final_shorter_than_seed(tmp_path: Path):
    # seed=5 tokens, final=2 tokens → ratio = 1 - 2/5 = 0.6
    _write_result(
        tmp_path, "gepa", "hotpotqa", 42,
        seed_prompt_token_count=5,
        final_prompt_token_count=2,
    )
    runs = collect_results(tmp_path, ["gepa"], ["hotpotqa"])
    rows = aggregate(runs)
    assert len(rows) == 1
    assert rows[0].compression_ratio_mean == pytest.approx(0.6, rel=1e-6)


def test_compression_ratio_zero_when_seed_unknown(tmp_path: Path):
    # No seed_prompt_token_count in metadata → ratio defaults to 0.0 (silent).
    _write_result(
        tmp_path, "gepa", "hotpotqa", 42,
        seed_prompt_token_count=None,  # omit the field
        final_prompt_token_count=2,
    )
    runs = collect_results(tmp_path, ["gepa"], ["hotpotqa"])
    rows = aggregate(runs)
    assert len(rows) == 1
    assert rows[0].compression_ratio_mean == 0.0
    assert rows[0].compression_ratio_std == 0.0


# ---------------------------------------------------------------------------
# Robustness: missing / malformed result.json
# ---------------------------------------------------------------------------


def test_missing_result_json_skipped_silently(tmp_path: Path):
    # Two seed dirs for gepa/hotpotqa; one without result.json.
    _write_result(tmp_path, "gepa", "hotpotqa", 42)
    empty_seed_dir = tmp_path / "gepa" / "hotpotqa" / "seed-123"
    empty_seed_dir.mkdir(parents=True, exist_ok=True)
    # Plus an unrelated rdrpe row to confirm aggregation continues.
    _write_result(tmp_path, "rdrpe", "ifbench", 42)
    runs = collect_results(tmp_path, ["gepa", "rdrpe"], ["hotpotqa", "ifbench"])
    assert len(runs) == 2
    rows = aggregate(runs)
    by_key = {(r.method, r.benchmark): r for r in rows}
    assert by_key[("gepa", "hotpotqa")].n_seeds == 1
    assert by_key[("rdrpe", "ifbench")].n_seeds == 1


def test_malformed_json_logged_and_skipped(tmp_path: Path, caplog):
    # One valid, one garbage.
    _write_result(tmp_path, "gepa", "hotpotqa", 42)
    _write_result(
        tmp_path, "gepa", "hotpotqa", 123,
        raw_text="this is not json {{{",
    )
    with caplog.at_level(logging.WARNING, logger="rdrpe.reports.compare_optimizers"):
        runs = collect_results(tmp_path, ["gepa"], ["hotpotqa"])
    assert len(runs) == 1
    assert runs[0].seed == 42
    assert any("could not read" in rec.message for rec in caplog.records)


# ---------------------------------------------------------------------------
# CLI plumbing
# ---------------------------------------------------------------------------


def test_main_writes_to_output_path(six_result_tree: Path, tmp_path: Path):
    out_path = tmp_path / "REPORT.md"
    rc = main(["--runs-dir", str(six_result_tree), "--output", str(out_path)])
    assert rc == 0
    assert out_path.exists()
    text = out_path.read_text(encoding="utf-8")
    assert "| Method | Benchmark | Seeds |" in text
    assert "| gepa | hotpotqa |" in text
    assert "| rdrpe | ifbench |" in text


def test_main_prints_to_stdout_when_no_output(six_result_tree: Path, capsys):
    rc = main(["--runs-dir", str(six_result_tree)])
    assert rc == 0
    out = capsys.readouterr().out
    assert "| Method | Benchmark | Seeds |" in out
    assert "| gepa | hotpotqa |" in out
