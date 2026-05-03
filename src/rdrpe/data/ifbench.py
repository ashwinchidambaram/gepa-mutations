from __future__ import annotations

from gepa_mutations.benchmarks.ifbench import load_ifbench as _load


def load(seed: int = 0):
    """Load IFBench (train/val/test). Examples carry .instruction_ids (list[str])."""
    return _load(seed)


def stratify_key(example) -> str:
    """Return the stratum for an IFBench example (D10).

    Uses the first instruction_id as the stratum; "misc" if empty.
    Per D18, IFBench instruction families are too numerous to guarantee
    coverage at minibatch=8 -- sampler will fall back to random often.
    """
    ids = getattr(example, "instruction_ids", None) or []
    return ids[0] if ids else "misc"
