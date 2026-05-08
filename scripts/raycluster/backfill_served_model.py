"""Backfill served_model_id into existing result.json files.

Existing result.json files predate the served-model verification work
(option C). They have no served_model_id field — we don't know what was
actually loaded on the cluster when they were produced.

This script walks runs/<MODEL_TAG>/ and adds:
    served_model_id: "unknown_pre_2026-05-08"
    served_model_backfilled: true
    served_model_note: "Predates served-model verification; truth not recorded at run time."

so future analysis code can distinguish "we didn't track this" from "this was
known to be gpt-oss-120b".

Run from the cluster (or anywhere with read+write access to runs/):
    python3 scripts/raycluster/backfill_served_model.py [--runs-dir runs/qwen3.5-27b] [--dry-run]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

UNKNOWN_TAG = "unknown_pre_2026-05-08"
NOTE = "Predates served-model verification; truth not recorded at run time."


def backfill_one(path: Path, dry_run: bool = False) -> str:
    """Backfill a single result.json. Returns one of: skipped/added/already-stamped/error."""
    try:
        data = json.loads(path.read_text())
    except Exception as exc:
        return f"error: {exc}"

    if not isinstance(data, dict):
        return "skipped: not a dict"

    if "served_model_id" in data:
        return "already-stamped"

    data["served_model_id"] = UNKNOWN_TAG
    data["served_model_backfilled"] = True
    data["served_model_note"] = NOTE

    if dry_run:
        return "would-add"

    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2))
    tmp.replace(path)
    return "added"


def main() -> int:
    parser = argparse.ArgumentParser(description="Backfill served_model_id into existing result.json files")
    parser.add_argument(
        "--runs-dir",
        type=Path,
        default=Path("runs"),
        help="Root of the runs/ tree to walk (default: ./runs)",
    )
    parser.add_argument("--dry-run", action="store_true", help="Don't write, just report")
    args = parser.parse_args()

    if not args.runs_dir.exists():
        print(f"runs dir not found: {args.runs_dir}", file=sys.stderr)
        return 2

    counts: dict[str, int] = {}
    for path in args.runs_dir.rglob("result.json"):
        outcome = backfill_one(path, dry_run=args.dry_run)
        key = outcome.split(":", 1)[0]
        counts[key] = counts.get(key, 0) + 1
        if outcome.startswith(("error", "skipped")):
            print(f"  {outcome}: {path}")

    print()
    for k in sorted(counts):
        print(f"  {k:18s} {counts[k]}")
    print(f"\nTotal result.json processed: {sum(counts.values())}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
