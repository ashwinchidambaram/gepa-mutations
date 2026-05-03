"""RDRPE v0 runner — Phase 0 stub.

Phase 0 only supports ``--dry-run`` (load + print resolved config).
The full optimization loop lands in Phase 8 of the v0 plan.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from rdrpe.config import RDRPEConfig

_DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="run_rdrpe",
        description="RDRPE v0 runner (Phase 0 stub).",
    )
    parser.add_argument(
        "--benchmark",
        required=True,
        choices=["hotpotqa", "ifbench"],
        help="Benchmark to run RDRPE on.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        required=True,
        help="Random seed for sampling and reflector calls.",
    )
    parser.add_argument(
        "--token-budget",
        type=int,
        default=None,
        help="Total LM-token budget (D5). Defaults to GEPA-measured cap when omitted.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Load config, print as JSON, and exit without launching the optimizer.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)

    if args.dry_run:
        config = RDRPEConfig.load_from_yaml(_DEFAULT_CONFIG_PATH)
        print(json.dumps(config.model_dump(), indent=2, sort_keys=True))
        return 0

    print("Phase 0 stub — full runner lands in Phase 8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
