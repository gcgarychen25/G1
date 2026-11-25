"""Unit tests for configurable attn_implementation and kernel detection."""
from pathlib import Path
import copy

import pytest

from g1.contracts import ContractError, load_config
from g1.training.config import resume_identity, validate_config
from g1.training.runner import detect_fast_kernels


@pytest.fixture
def base_config():
    return load_config(Path(__file__).resolve().parents[2] / "configs/sft/real_cua_smoke.json")


def test_attn_implementation_validation_and_resume_compat(base_config):
    baseline_id = resume_identity(base_config, "e" * 64)
    validate_config(base_config)
    for impl in ("sdpa", "flash_attention_2", "eager"):
        cfg = copy.deepcopy(base_config)
        cfg["attn_implementation"] = impl
        validate_config(cfg)
        assert resume_identity(cfg, "e" * 64) != baseline_id
    bad = copy.deepcopy(base_config)
    bad["attn_implementation"] = "invalid_backend"
    with pytest.raises(ContractError, match="attn_implementation"):
        validate_config(bad)


def test_detect_fast_kernels_shape():
    info = detect_fast_kernels("sdpa")
    assert info["attn_implementation"] == "sdpa"
    assert isinstance(info["flash_linear_attention"], bool)
    assert isinstance(info["causal_conv1d"], bool)
