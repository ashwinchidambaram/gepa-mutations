"""Per-example execution trace produced by :class:`EvaluatorRunner`.

Shape per D12 plus two fields added in this phase:

- ``example_id`` and ``prompt_id`` for join keys across generations
- ``stratum`` for D10 task-subset variance (``bridge``/``comparison`` for
  HotpotQA, ``instruction_id`` family for IFBench, ``unknown`` otherwise).

Frozen + slotted: traces are immutable value objects keyed on the
(prompt, example) pair and may sit in sets / hashmaps in later phases.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass


@dataclass(frozen=True, slots=True)
class ExecutionTrace:
    """Immutable record of evaluating one candidate prompt on one example."""

    example_id: str
    prompt_id: str
    input: str
    raw_output: str
    parsed_answer: str
    score: float
    input_tokens: int
    output_tokens: int
    stratum: str
    feedback: str = ""

    def to_jsonl_row(self) -> str:
        """Serialize as a single JSONL line (no trailing newline)."""
        return json.dumps(asdict(self), ensure_ascii=False)

    @classmethod
    def from_jsonl_row(cls, line: str) -> "ExecutionTrace":
        """Inverse of :meth:`to_jsonl_row` — round-trips losslessly."""
        data = json.loads(line)
        return cls(**data)
