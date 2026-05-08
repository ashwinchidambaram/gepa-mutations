"""Tests for JSON parsing with fallback strategies."""

from __future__ import annotations

import pytest

from card_stamp.reflection.parsers import parse_json_response


class TestJsonParsing:
    def test_direct_json(self):
        """Direct JSON string."""
        result = parse_json_response('{"key": "value"}')
        assert result == {"key": "value"}

    def test_json_array(self):
        """Direct JSON array."""
        result = parse_json_response('[{"a": 1}, {"b": 2}]')
        assert result == [{"a": 1}, {"b": 2}]

    def test_code_block_extraction(self):
        """JSON in ```json``` code block."""
        text = 'Here is the result:\n```json\n{"new_prompt": "Hello"}\n```\nDone.'
        result = parse_json_response(text)
        assert result == {"new_prompt": "Hello"}

    def test_leading_text_extraction(self):
        """JSON with leading text."""
        text = 'Sure, here is the JSON:\n{"mode": "compress", "confidence": 0.8}'
        result = parse_json_response(text)
        assert result == {"mode": "compress", "confidence": 0.8}

    def test_trailing_text(self):
        """JSON with trailing text."""
        text = '{"result": true}\n\nLet me know if you need more.'
        result = parse_json_response(text)
        assert result == {"result": True}

    def test_trailing_comma_repair(self):
        """JSON with trailing comma (common LLM issue)."""
        text = '{"a": 1, "b": 2,}'
        result = parse_json_response(text)
        assert result == {"a": 1, "b": 2}

    def test_empty_string(self):
        """Empty string returns None."""
        assert parse_json_response("") is None
        assert parse_json_response("   ") is None

    def test_no_json(self):
        """Non-JSON text returns None."""
        assert parse_json_response("This is just plain text.") is None

    def test_nested_json(self):
        """Nested JSON object."""
        text = '{"outer": {"inner": [1, 2, 3]}}'
        result = parse_json_response(text)
        assert result == {"outer": {"inner": [1, 2, 3]}}

    def test_array_in_code_block(self):
        """Array in code block."""
        text = '```json\n[{"name": "bundle1"}, {"name": "bundle2"}]\n```'
        result = parse_json_response(text)
        assert result == [{"name": "bundle1"}, {"name": "bundle2"}]

    def test_json_with_newlines_in_strings(self):
        """JSON with escaped newlines in string values."""
        text = '{"prompt": "Line 1\\nLine 2"}'
        result = parse_json_response(text)
        assert result == {"prompt": "Line 1\nLine 2"}
