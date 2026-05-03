"""Tests for RDRPEConfig loading and validation."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from rdrpe.config import RDRPEConfig

DEFAULT_YAML = Path(__file__).resolve().parents[3] / "src/rdrpe/configs/default.yaml"


def test_default_yaml_round_trips():
    config = RDRPEConfig.load_from_yaml(DEFAULT_YAML)
    assert config.minibatch_size == 8
    assert config.mutation_compression_prob == 0.7
    assert config.reflector_max_tokens == 1024


def test_invalid_compression_prob_rejected():
    with pytest.raises(ValidationError):
        RDRPEConfig(mutation_compression_prob=1.5)


def test_invalid_minibatch_size_rejected():
    with pytest.raises(ValidationError):
        RDRPEConfig(minibatch_size=1)


def test_invalid_top_p_rejected():
    with pytest.raises(ValidationError):
        RDRPEConfig(reflector_top_p=0.0)
