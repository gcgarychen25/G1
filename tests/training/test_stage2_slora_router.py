"""Unit tests for Stage 2 live Step-0 S-LoRA Semantic Router in dp_router.py."""
import importlib.util
from pathlib import Path

_MOD_PATH = Path(__file__).resolve().parents[2] / "scripts/eval/stage2_slora/dp_router.py"
_SPEC = importlib.util.spec_from_file_location("stage2_dp_router", _MOD_PATH)
_MOD = importlib.util.module_from_spec(_SPEC)
assert _SPEC and _SPEC.loader
_SPEC.loader.exec_module(_MOD)

build_router_prompt = _MOD.build_router_prompt
extract_task_instruction = _MOD.extract_task_instruction
parse_router_label = _MOD.parse_router_label


def test_extract_task_instruction_turn0_vs_turn_n_invariant():
    instr = 'Merge all .txt files from vscode into "concat.docx" with libreoffice writer.'
    turn0 = (
        "<|im_start|>system\nTools...<|im_end|>\n"
        "<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>"
        f"Please generate the next move according to the UI screenshot, instruction and previous actions.\n\n"
        f"Instruction: {instr}\n\nPrevious actions:\nNone<|im_end|>\n"
        "<|im_start|>assistant\n"
    )
    turn3 = (
        "<|im_start|>system\nTools...<|im_end|>\n"
        "<|im_start|>user\n"
        f"Please generate the next move according to the UI screenshot, instruction and previous actions.\n\n"
        f"Instruction: {instr}\n\nPrevious actions:\nNone<|im_end|>\n"
        "<|im_start|>assistant\n<think>ok</think><tool_call>...</tool_call><|im_end|>\n"
        "<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>Next screenshot<|im_end|>\n"
        "<|im_start|>assistant\n"
    )
    assert extract_task_instruction(turn0) == instr
    assert extract_task_instruction(turn3) == instr


def test_parse_router_label_and_prompt_format():
    assert parse_router_label("office") == "office"
    assert parse_router_label("multi_apps\n") == "multi_apps"
    assert parse_router_label("general.") == "general"
    assert parse_router_label("<think>thinking</think>\nmulti_apps") == "multi_apps"
    assert parse_router_label("This is a LibreOffice task -> office") == "office"
    assert parse_router_label("multi-app workflow") == "multi_apps"
    assert parse_router_label("Chrome only") == "general"

    prompt = build_router_prompt("Format column B in Calc.", has_image=True)
    assert "<|vision_start|><|image_pad|><|vision_end|>" in prompt
    assert "<|im_start|>assistant\n<think>\n\n</think>\n\n" in prompt
    assert "Format column B in Calc." in prompt
