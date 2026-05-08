"""Tests for reflector JSON parsing."""

import json

from stamp_v2.optimization.reflector import _extract_json_array, _parse_bundle, _validate_bundle_dict


class TestExtractJsonArray:
    def test_valid_json(self):
        text = json.dumps([{"bundle_name": "test", "patches": []}])
        result = _extract_json_array(text)
        assert isinstance(result, list)
        assert len(result) == 1

    def test_json_with_surrounding_text(self):
        text = 'Here are the bundles:\n[{"bundle_name": "test", "patches": []}]\nDone.'
        result = _extract_json_array(text)
        assert len(result) == 1

    def test_json_in_code_block(self):
        text = '```json\n[{"bundle_name": "test", "patches": []}]\n```'
        result = _extract_json_array(text)
        assert len(result) == 1

    def test_invalid_json_raises(self):
        import pytest
        with pytest.raises(ValueError):
            _extract_json_array("no json here at all")


class TestValidateBundleDict:
    def test_valid_bundle(self):
        d = {
            "bundle_name": "test",
            "failure_cluster": "constraint_following",
            "style": "natural",
            "rationale": "helps",
            "patches": [{"patch": "do this"}],
        }
        assert _validate_bundle_dict(d)

    def test_missing_field(self):
        d = {
            "bundle_name": "test",
            "patches": [{"patch": "do this"}],
        }
        assert not _validate_bundle_dict(d)

    def test_empty_patches(self):
        d = {
            "bundle_name": "test",
            "failure_cluster": "formatting",
            "style": "terse",
            "rationale": "helps",
            "patches": [],
        }
        assert not _validate_bundle_dict(d)

    def test_too_many_patches(self):
        d = {
            "bundle_name": "test",
            "failure_cluster": "formatting",
            "style": "terse",
            "rationale": "helps",
            "patches": [{"patch": f"p{i}"} for i in range(5)],
        }
        assert not _validate_bundle_dict(d)


class TestParseBundle:
    def test_valid_bundle(self):
        raw = {
            "bundle_name": "constraint_bundle",
            "failure_cluster": "constraint_following",
            "style": "natural",
            "rationale": "Model misses constraints.",
            "patches": [
                {
                    "patch": "Check all constraints before finalizing.",
                    "failure_mode": "missing_required_word",
                    "scope": "general",
                    "style": "natural",
                    "estimated_token_cost": 7,
                    "risk": "low",
                }
            ],
        }
        bundle = _parse_bundle(raw, 0)
        assert bundle is not None
        assert bundle.name == "constraint_bundle"
        assert len(bundle.patches) == 1
        assert bundle.patches[0].text == "Check all constraints before finalizing."

    def test_invalid_bundle_returns_none(self):
        raw = {"patches": "not a list"}
        assert _parse_bundle(raw, 0) is None

    def test_patches_without_text_skipped(self):
        raw = {
            "bundle_name": "test",
            "failure_cluster": "formatting",
            "style": "terse",
            "rationale": "test",
            "patches": [
                {"not_patch": "missing key"},
                {"patch": "valid instruction."},
            ],
        }
        bundle = _parse_bundle(raw, 0)
        assert bundle is not None
        assert len(bundle.patches) == 1
