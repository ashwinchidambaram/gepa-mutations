"""Unit tests for ``rdrpe.experiments.run_gepa_baseline`` — no LM/gepa calls."""

from __future__ import annotations

from pathlib import Path

import pytest

from gepa_mutations.runner.experiment import SEED_PROMPT
from rdrpe.experiments.run_gepa_baseline import (
    _build_parser,
    _count_tokens,
    _make_run_dir,
    _seed_prompt_for,
)


def test_count_tokens_matches_split():
    assert _count_tokens("foo bar baz") == 3
    assert _count_tokens("") == 0
    assert _count_tokens("   leading and trailing   spaces   ") == 4


def test_seed_prompt_for_unknown_benchmark_falls_back():
    assert _seed_prompt_for("totally-not-a-benchmark") == SEED_PROMPT


def test_make_run_dir_pattern():
    d = _make_run_dir("hotpotqa", 42)
    assert d == Path("experiments/04-rdrpe-v0-2026-05/runs/gepa/hotpotqa/seed-42")


def test_argparse_required_args():
    parser = _build_parser()
    args = parser.parse_args(["--benchmark", "hotpotqa", "--seed", "42"])
    assert args.benchmark == "hotpotqa"
    assert args.seed == 42
    assert args.max_metric_calls == 150
    assert args.run_dir is None


def test_argparse_rejects_invalid_benchmark():
    parser = _build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["--benchmark", "math", "--seed", "0"])
