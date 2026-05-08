"""JSON parsing with fallbacks (6-strategy approach like RDRPE)."""

from __future__ import annotations

import json
import logging
import re
from typing import Any

logger = logging.getLogger(__name__)


def parse_json_response(text: str) -> dict[str, Any] | list[dict[str, Any]] | None:
    """Parse JSON from LLM response using multiple fallback strategies.

    Strategies (in order):
    1. Direct JSON parse
    2. Extract from ```json ... ``` code block
    3. Extract from first { to last }
    4. Extract from first [ to last ]
    5. Strip trailing text after closing brace/bracket
    6. Attempt repair of common issues (trailing commas, single quotes)
    """
    if not text or not text.strip():
        return None

    text = text.strip()

    # Strategy 1: Direct parse
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Strategy 2: Code block extraction
    code_block = re.search(r"```(?:json)?\s*\n?(.*?)\n?```", text, re.DOTALL)
    if code_block:
        try:
            return json.loads(code_block.group(1).strip())
        except json.JSONDecodeError:
            pass

    # Strategy 3: First { to last }
    first_brace = text.find("{")
    last_brace = text.rfind("}")
    if first_brace != -1 and last_brace != -1 and last_brace > first_brace:
        try:
            return json.loads(text[first_brace : last_brace + 1])
        except json.JSONDecodeError:
            pass

    # Strategy 4: First [ to last ]
    first_bracket = text.find("[")
    last_bracket = text.rfind("]")
    if first_bracket != -1 and last_bracket != -1 and last_bracket > first_bracket:
        try:
            return json.loads(text[first_bracket : last_bracket + 1])
        except json.JSONDecodeError:
            pass

    # Strategy 5: Strip trailing text
    for end_char in ["}", "]"]:
        idx = text.rfind(end_char)
        if idx != -1:
            # Find matching start
            start_char = "{" if end_char == "}" else "["
            start_idx = text.find(start_char)
            if start_idx != -1:
                candidate = text[start_idx : idx + 1]
                try:
                    return json.loads(candidate)
                except json.JSONDecodeError:
                    pass

    # Strategy 6: Repair common issues
    repaired = _repair_json(text)
    if repaired:
        try:
            return json.loads(repaired)
        except json.JSONDecodeError:
            pass

    logger.warning("Failed to parse JSON from response (len=%d)", len(text))
    return None


def _repair_json(text: str) -> str | None:
    """Attempt to repair common JSON issues."""
    # Find the JSON-like substring
    first_brace = text.find("{")
    last_brace = text.rfind("}")
    first_bracket = text.find("[")
    last_bracket = text.rfind("]")

    # Choose the best candidate
    candidates = []
    if first_brace != -1 and last_brace > first_brace:
        candidates.append(text[first_brace : last_brace + 1])
    if first_bracket != -1 and last_bracket > first_bracket:
        candidates.append(text[first_bracket : last_bracket + 1])

    for candidate in candidates:
        # Fix trailing commas before } or ]
        fixed = re.sub(r",\s*([}\]])", r"\1", candidate)
        # Fix single quotes to double quotes (naive)
        fixed = fixed.replace("'", '"')
        try:
            json.loads(fixed)
            return fixed
        except json.JSONDecodeError:
            continue

    return None
