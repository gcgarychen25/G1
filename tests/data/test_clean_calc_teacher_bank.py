"""Unit tests for Stage 5 `ep2`-surface teacher trace cleaner (`clean_calc_teacher_bank_ep2.py`)."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts/eval/stage5_calc"))

from clean_calc_teacher_bank_ep2 import (  # noqa: E402
    EP2_SYSTEM_BLOCK,
    build_ep2_clean_teacher_bank,
    clean_action_imperative,
    clean_teacher_episode_ep2,
    parse_and_clean_tool_call,
)


class _DummyTokenizer:
    eos_token_id = 248046

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        assert add_special_tokens is False
        return [100 + (ord(ch) % 50) for ch in text[:40]]


def test_parse_and_clean_tool_call_canonicalizes_keys_and_screenshot():
    raw_key_tc = (
        "<tool_call>\n<function=computer_use>\n<parameter=action>\nkey\n</parameter>\n"
        '<parameter=keys>\n["ctrl", "shift", "Down", "Return", "Escape"]\n</parameter>\n'
        "</function>\n</tool_call>"
    )
    clean_tc, meta = parse_and_clean_tool_call(raw_key_tc)
    assert meta["keys"] == ["ctrl", "shift", "down", "enter", "esc"]
    assert '["ctrl", "shift", "down", "enter", "esc"]' in clean_tc

    # Out-of-enum screenshot -> official ep2 wait (1s)
    raw_sc = "<tool_call>\n<function=computer_use>\n<parameter=action>\nscreenshot\n</parameter>\n</function>\n</tool_call>"
    clean_sc, meta_sc = parse_and_clean_tool_call(raw_sc)
    assert meta_sc["action"] == "wait" and meta_sc["time"] == 1
    assert "<parameter=action>\nwait\n</parameter>\n<parameter=time>\n1\n</parameter>" in clean_sc

    # Invalid mouse token in keys is rejected
    bad_tc = (
        "<tool_call>\n<function=computer_use>\n<parameter=action>\nkey\n</parameter>\n"
        '<parameter=keys>\n["shift", "click"]\n</parameter>\n</function>\n</tool_call>'
    )
    with pytest.raises(ValueError):
        parse_and_clean_tool_call(bad_tc)


def test_clean_action_imperative_strips_conversational_leadin():
    imp = clean_action_imperative(
        "ZoneChart has ZoneCode in A and SurchargeUSD in B. Now I'll go to the Parcels sheet and click D2.",
        [{"action": "left_click", "coordinate": [280, 220]}],
    )
    assert imp == "Go to the Parcels sheet and click D2."

    # Empty prose synthesizes deterministic imperative (including Name Box recognition)
    imp_nb = clean_action_imperative("", [{"action": "left_click", "coordinate": [75, 170]}])
    assert imp_nb == "Click the Name Box at (75, 170)."


def test_clean_teacher_episode_synchronizes_history_done_and_retokenizes(tmp_path: Path):
    augmented_sys = (
        EP2_SYSTEM_BLOCK
        + "\n- Strict tool-call contract: EVERY turn MUST contain ONE block."
        + "\n- LibreOffice Calc range selection: click Name Box."
    )
    r0 = (
        "Check cell B2 and confirm with Return.\n</think>\n\n"
        "Now I'll press Return to commit the formula.\n\n"
        "<tool_call>\n<function=computer_use>\n<parameter=action>\nkey\n</parameter>\n"
        '<parameter=keys>\n["Return"]\n</parameter>\n</function>\n</tool_call>'
    )
    r1 = (
        "Save and finish.\n</think>\n\n"
        "The task is complete, so I will terminate now.\n\n"
        "<tool_call>\n<function=computer_use>\n<parameter=action>\nterminate\n</parameter>\n"
        "<parameter=status>\nsuccess\n</parameter>\n</function>\n</tool_call>"
    )
    p0 = f"{augmented_sys}<|im_end|>\n<|im_start|>user\nInstruction: Test<|im_end|>\n<|im_start|>assistant\n<think>\n"
    p1 = (
        f"{augmented_sys}<|im_end|>\n<|im_start|>user\nInstruction: Test<|im_end|>\n"
        f"<|im_start|>assistant\n<think>\n{r0}<|im_end|>\n"
        "<|im_start|>user\n<tool_response>\n<|vision_start|><|image_pad|><|vision_end|>\n</tool_response><|im_end|>\n"
        "<|im_start|>assistant\n<think>\n"
    )
    ep = {
        "task_id": "g1_calc_bridge_01_test",
        "valid": True,
        "all_turns_matched": True,
        "episode_return": 1.0,
        "turns": [
            {"turn_idx": 0, "prompt_text": p0, "response_text": r0, "image_sha256s": ["sha0"], "output_token_ids": [1, 2], "parse_error": False},
            {"turn_idx": 1, "prompt_text": p1, "response_text": r1, "image_sha256s": ["sha1"], "output_token_ids": [3, 4], "parse_error": False},
        ],
    }

    tok = _DummyTokenizer()
    clean_ep, reason, ctrs = clean_teacher_episode_ep2(ep, tokenizer=tok)
    assert reason == "ok" and clean_ep is not None
    assert ctrs["keys_canonicalized"] == 1
    assert ctrs["terminates_to_done"] == 1
    assert ctrs["history_replacements"] == 1

    t0, t1 = clean_ep["turns"]
    assert t0["prompt_text"].split("<|im_end|>", 1)[0] == EP2_SYSTEM_BLOCK
    assert t1["prompt_text"].split("<|im_end|>", 1)[0] == EP2_SYSTEM_BLOCK
    assert t0["response_text"].endswith(
        '</think>\n\nAction: Press Enter to commit the formula.\n'
        '<tool_call>\n<function=computer_use>\n<parameter=action>\nkey\n</parameter>\n'
        '<parameter=keys>\n["enter"]\n</parameter>\n</function>\n</tool_call>'
    )
    # Turn 1's prompt history MUST contain the cleaned Turn 0 response (no ["Return"] left behind!)
    assert '["Return"]' not in t1["prompt_text"]
    assert 'Action: Press Enter to commit the formula.\n<tool_call>' in t1["prompt_text"]
    # Turn 1's terminal response MUST be exact `\n\nDone.` and end with EOS 248046!
    assert t1["response_text"] == "Save and finish.\n</think>\n\nDone."
    assert t1["is_done_call"] is True
    assert t1["output_token_ids"][-1] == 248046

    # Also test bank builder image verification + contamination abort
    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    (img_dir / "sha0.png").write_bytes(b"png")
    (img_dir / "sha1.png").write_bytes(b"png")
    j_path = tmp_path / "joined.jsonl"
    j_path.write_text(json.dumps(ep) + "\n", encoding="utf-8")
    out_path = tmp_path / "bank.jsonl"
    summary = build_ep2_clean_teacher_bank([j_path], None, out_path, images_dir=img_dir)
    assert summary["kept_unique_tasks"] == 1
    assert summary["ended_with_done_episodes"] == 1
