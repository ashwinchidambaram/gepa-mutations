"""Unit tests for ``rdrpe.experiments.run_rdrpe`` — no LM/cluster calls.

These tests exercise the pure-Python helpers (budget resolution, best-
candidate tiebreaker, run-dir pattern, argparse) so the cluster smoke can
focus on end-to-end I/O.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from rdrpe.experiments.run_rdrpe import (
    _build_parser,
    _make_run_dir,
    _pick_best_candidate,
    _resolve_token_budget,
)
from rdrpe.optimization.candidate import PromptCandidate

# ---------------------------------------------------------------------------
# Budget resolution
# ---------------------------------------------------------------------------


def test_resolve_budget_from_int():
    assert _resolve_token_budget(5000, None) == 5000


def test_resolve_budget_from_file(tmp_path):
    fake_result = tmp_path / "gepa_result.json"
    fake_result.write_text(
        json.dumps({"total_tokens_used": 1234, "other": "ignored"})
    )
    assert _resolve_token_budget(None, fake_result) == 1234


def test_resolve_budget_from_file_str_path(tmp_path):
    fake_result = tmp_path / "gepa_result.json"
    fake_result.write_text(json.dumps({"total_tokens_used": 99}))
    # Passing a str path also works.
    assert _resolve_token_budget(None, str(fake_result)) == 99


def test_resolve_budget_requires_exactly_one_source():
    # Both provided → error.
    with pytest.raises(SystemExit):
        _resolve_token_budget(5000, "/tmp/whatever.json")
    # Neither provided → error.
    with pytest.raises(SystemExit):
        _resolve_token_budget(None, None)


def test_resolve_budget_rejects_non_positive_int():
    with pytest.raises(SystemExit):
        _resolve_token_budget(0, None)
    with pytest.raises(SystemExit):
        _resolve_token_budget(-1, None)


def test_resolve_budget_from_file_missing_key(tmp_path):
    fake_result = tmp_path / "gepa_result.json"
    fake_result.write_text(json.dumps({"some_other_field": 1}))
    with pytest.raises(SystemExit):
        _resolve_token_budget(None, fake_result)


# ---------------------------------------------------------------------------
# Best-candidate tiebreaker
# ---------------------------------------------------------------------------


def _candidate(text: str, accuracy: float, token_count: int, consistency: float):
    return PromptCandidate.from_text(
        text=text,
        parent_ids=(),
        mutation_kind="seed",
        accuracy=accuracy,
        token_count=token_count,
        consistency=consistency,
        generation=0,
        scores_per_example={},
        strata_per_example={},
    )


def test_pick_best_candidate_breaks_ties_correctly():
    # c_high_acc has the strict accuracy lead → must win even with worst tokens / consistency.
    c_high_acc = _candidate("c_high_acc", accuracy=0.9, token_count=100, consistency=0.1)
    # c_med_a and c_med_b tie on accuracy; c_med_b has lower tokens → must beat c_med_a.
    c_med_a = _candidate("c_med_a", accuracy=0.7, token_count=80, consistency=0.9)
    c_med_b = _candidate("c_med_b", accuracy=0.7, token_count=50, consistency=0.5)

    # Among accuracy-tied, lower tokens wins regardless of consistency.
    assert _pick_best_candidate([c_med_a, c_med_b]) is c_med_b
    # Strict-accuracy lead wins over everything else.
    assert _pick_best_candidate([c_high_acc, c_med_a, c_med_b]) is c_high_acc


def test_pick_best_candidate_breaks_token_ties_by_consistency():
    # All three tie on accuracy. Two tie on token_count too.
    a = _candidate("a", accuracy=0.5, token_count=10, consistency=0.3)
    b = _candidate("b", accuracy=0.5, token_count=10, consistency=0.7)  # winner
    c = _candidate("c", accuracy=0.5, token_count=12, consistency=0.99)
    assert _pick_best_candidate([a, b, c]) is b


def test_pick_best_candidate_empty_pool_raises():
    with pytest.raises(ValueError):
        _pick_best_candidate([])


# ---------------------------------------------------------------------------
# Run-dir pattern
# ---------------------------------------------------------------------------


def test_make_run_dir_pattern():
    d = _make_run_dir("hotpotqa", 42)
    assert d == Path("experiments/04-rdrpe-v0-2026-05/runs/rdrpe/hotpotqa/seed-42")


def test_make_run_dir_pattern_ifbench():
    d = _make_run_dir("ifbench", 1024)
    assert d == Path("experiments/04-rdrpe-v0-2026-05/runs/rdrpe/ifbench/seed-1024")


# ---------------------------------------------------------------------------
# Argparse
# ---------------------------------------------------------------------------


def test_argparse_required_args():
    parser = _build_parser()
    args = parser.parse_args(
        ["--benchmark", "hotpotqa", "--seed", "42", "--token-budget", "10000"]
    )
    assert args.benchmark == "hotpotqa"
    assert args.seed == 42
    assert args.token_budget == 10000
    assert args.budget_from is None
    assert args.run_dir is None
    assert args.config_yaml is None


def test_argparse_budget_from_path():
    parser = _build_parser()
    args = parser.parse_args(
        ["--benchmark", "ifbench", "--seed", "0", "--budget-from", "some/path.json"]
    )
    assert args.token_budget is None
    assert args.budget_from == "some/path.json"


def test_argparse_rejects_both_budget_sources():
    parser = _build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(
            [
                "--benchmark", "hotpotqa",
                "--seed", "42",
                "--token-budget", "10000",
                "--budget-from", "x.json",
            ]
        )


def test_argparse_requires_some_budget_source():
    parser = _build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["--benchmark", "hotpotqa", "--seed", "42"])


def test_argparse_rejects_invalid_benchmark():
    parser = _build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(
            ["--benchmark", "math", "--seed", "0", "--token-budget", "10"]
        )
