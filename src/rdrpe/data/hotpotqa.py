from __future__ import annotations

from gepa_mutations.benchmarks.hotpotqa import load_hotpotqa as _load


def load(seed: int = 0):
    """Load HotpotQA (train/val/test). Examples carry .type ('bridge' | 'comparison')."""
    return _load(seed)


def stratify_key(example) -> str:
    """Return the stratum for a HotpotQA example (D10)."""
    return getattr(example, "type", "unknown")
