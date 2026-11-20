import pytest

from g1.contracts import ContractError
from g1.data.native import validate_render_config


@pytest.mark.parametrize("config", [
    {"teacher_reasoning": "include", "student_thinking": False},
    {"teacher_reasoning": "omit", "student_thinking": True},
    {"teacher_reasoning": "include"},
    {"teacher_reasoning": "automatic", "student_thinking": True},
    {"student_thinking": "false"},
    {"expected_image_size": [1920, False]},
])
def test_unsupported_reasoning_or_resolution_contract_fails(config):
    with pytest.raises(ContractError):
        validate_render_config(config)


def test_legacy_and_explicit_native_modes_supported():
    for config in ({}, {"teacher_reasoning": "include", "student_thinking": True},
                   {"teacher_reasoning": "omit", "student_thinking": False}):
        validate_render_config(config)
