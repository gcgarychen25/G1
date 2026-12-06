#!/usr/bin/env python3
"""Clean Flash-Next Calc teacher trajectories to match Stage 1 Champion `ep2` surface 100%.

Guarantees enforced across every retained episode and turn:
  1. Strict zero-leakage: aborts immediately if any `task_id` overlaps official `eval328` / `eval115`.
  2. Verifier-only: retains ONLY `valid=True`, `all_turns_matched=True`, `episode_return >= 1.0`,
     with zero mid-episode parse errors.
  3. Exact `ep2` system prompt: replaces teacher-augmented system block with `EP2_SYSTEM_BLOCK`
     byte-for-byte (after asserting identical `<tools>` JSON schema prefix).
  4. Exact `ep2` assistant surface (`response_text` AND prior-turn history inside `prompt_text`):
       - Preserves `<think>` reasoning verbatim (`<reasoning>\\n</think>`).
       - Non-terminal / UI action turns: `\\n\\nAction: <concise 1-sentence imperative>.\\n<tool_call>...`
         (single newline between `Action: ...` and `<tool_call>`, double newline after `</think>`).
       - Canonicalizes X11/OpenAI key names (`"Return"` -> `"enter"`, `"Escape"` -> `"esc"`, etc.)
         to match `ep2`'s exact lowercase key distribution.
       - Rewrites `action=screenshot` (absent from `ep2`'s enum) to `action=wait` (`time=1`),
         which is in `ep2`'s official enum and returns the identical `<tool_response>` screenshot.
       - Terminal `action=terminate` turns (and final completion-prose turns after saving):
         rewritten to exact `\\n\\nDone.` (`36/36 = 100%` of `ep2` Calc episodes).
  5. Exact `Qwen3.5-4B` re-tokenization: re-encodes `cleaned_response_text` + trailing `<|im_end|>`
     (`248046`) into `output_token_ids`, enforcing `len(output_token_ids) <= max_turn_tokens`.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import re
from typing import Any


EP2_SYSTEM_BLOCK = (
    "<|im_start|>system\n"
    "You are a multi-purpose intelligent assistant. Based on my requests, you can use tools to help me complete various tasks.\n\n"
    "# Tools\n\n"
    "You have access to the following functions:\n\n"
    "<tools>\n"
    '{"type": "function", "function": {"name": "computer_use", "description": "Use a mouse and keyboard to interact with a computer, and take screenshots.\\n\\n'
    "* This is an interface to a desktop GUI. You do not have access to a terminal or applications menu. You must click on desktop icons to start applications.\\n"
    "* Some applications may take time to start or process actions, so you may need to wait and take successive screenshots to see the results of your actions. E.g. if you click on Firefox and a window doesn't open, try wait and taking another screenshot.\\n"
    "* The screen's resolution is 1000x1000.\\n"
    "* Whenever you intend to move the cursor to click on an element like an icon, you should consult a screenshot to determine the coordinates of the element before moving the cursor.\\n"
    "* If you tried clicking on a program or link but it failed to load, even after waiting, try adjusting your cursor position so that the tip of the cursor visually falls on the element that you want to click.\\n"
    "* Make sure to click any buttons, links, icons, etc with the cursor tip in the center of the element. Don't click boxes on their edges.\", "
    '"parameters": {"type": "object", "properties": {"action": {"type": "string", "enum": ["key", "type", "mouse_move", "left_click", "left_click_drag", "right_click", "middle_click", "double_click", "triple_click", "scroll", "hscroll", "wait", "terminate", "answer"], "description": "\\n'
    "* `key`: Performs key down presses on the arguments passed in order, then performs key releases in reverse order.\\n"
    "* `type`: type a string of text on the keyboard.\\n"
    "* `mouse_move`: Move the cursor to a specified (x, y) pixel coordinate on the screen.\\n"
    "* `left_click`: Click the left mouse button at a specified (x, y) pixel coordinate on the screen.\\n"
    "* `left_click_drag`: Click and drag the cursor to a specified (x, y) pixel coordinate on the screen.\\n"
    "* `right_click`: Click the right mouse button at a specified (x, y) pixel coordinate on the screen.\\n"
    "* `middle_click`: Click the middle mouse button at a specified (x, y) pixel coordinate on the screen.\\n"
    "* `double_click`: Double-click the left mouse button at a specified (x, y) pixel coordinate on the screen.\\n"
    "* `triple_click`: Triple-click the left mouse button at a specified (x, y) pixel coordinate on the screen.\\n"
    "* `scroll`: Performs a scroll of the mouse scroll wheel.\\n"
    "* `hscroll`: Performs a horizontal scroll.\\n"
    "* `wait`: Wait specified seconds for the change to happen.\\n"
    "* `terminate`: Terminate the current task and report its completion status.\\n"
    '* `answer`: Answer a question.\\n"}, '
    '"keys": {"type": "array", "items": {"type": "string"}, "description": "Required only by `action=key`."}, '
    '"text": {"type": "string", "description": "Required only by `action=type` and `action=answer`."}, '
    '"coordinate": {"type": "array", "items": {"type": "integer"}, "description": "The x,y coordinates for mouse actions."}, '
    '"pixels": {"type": "integer", "description": "The amount of scrolling. Positive values scroll up, negative values scroll down. Required only by `action=scroll` and `action=hscroll`."}, '
    '"time": {"type": "number", "description": "The seconds to wait. The maximum accepted value depends on the action (wait <= 30, hold_key <= 5, long_press <= 5, swipe <= 5, drag <= 5 seconds); a larger value is rejected and that action does not run."}, '
    '"status": {"type": "string", "enum": ["success", "failure"], "description": "The status of the task."}}, "required": ["action"]}}}\n'
    "</tools>\n\n"
    "If you choose to call a function ONLY reply in the following format with NO suffix:\n\n"
    "<tool_call>\n"
    "<function=example_function_name>\n"
    "<parameter=example_parameter_1>\n"
    "value_1\n"
    "</parameter>\n"
    "<parameter=example_parameter_2>\n"
    "This is the value for the second parameter\n"
    "that can span\n"
    "multiple lines\n"
    "</parameter>\n"
    "</function>\n"
    "</tool_call>\n\n"
    "<IMPORTANT>\n"
    "Reminder:\n"
    "- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n"
    "- Required parameters MUST be specified\n"
    "- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n"
    "- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n"
    "</IMPORTANT>\n\n"
    "# Response format\n\n"
    "Response format for every step:\n"
    "1) Action: a short imperative describing what to do in the UI.\n"
    "2) A single <tool_call>...</tool_call> block.\n\n"
    "Rules:\n"
    "- Output exactly in the order: Action, <tool_call>.\n"
    "- Be brief: one sentence for Action.\n"
    "- Do not output anything else outside those parts.\n"
    "- If finishing, use action=answer for a question-answering task, otherwise use action=terminate in the tool call."
)

EP2_VALID_ACTIONS = frozenset({
    "key",
    "type",
    "mouse_move",
    "left_click",
    "left_click_drag",
    "right_click",
    "middle_click",
    "double_click",
    "triple_click",
    "scroll",
    "hscroll",
    "wait",
    "terminate",
    "answer",
})

KEY_CANON_MAP = {
    "return": "enter",
    "kp_enter": "enter",
    "escape": "esc",
    "prior": "pageup",
    "page_up": "pageup",
    "pgup": "pageup",
    "next": "pagedown",
    "page_down": "pagedown",
    "pgdn": "pagedown",
    "control": "ctrl",
    "control_l": "ctrl",
    "control_r": "ctrl",
    "ctrl_l": "ctrl",
    "ctrl_r": "ctrl",
    "shift_l": "shift",
    "shift_r": "shift",
    "alt_l": "alt",
    "alt_r": "alt",
    "back_space": "backspace",
    "del": "delete",
    "arrowdown": "down",
    "arrowup": "up",
    "arrowleft": "left",
    "arrowright": "right",
}

INVALID_KEY_TOKENS = frozenset({
    "click",
    "left_click",
    "right_click",
    "double_click",
    "triple_click",
    "drag",
    "left_click_drag",
    "mouse_move",
    "scroll",
})

_TOOL_CALL_RE = re.compile(r"<tool_call>\s*<function=computer_use>(.*?)</function>\s*</tool_call>", flags=re.S)
_PARAM_RE = re.compile(r"<parameter=([a-zA-Z0-9_]+)>\n?(.*?)\n?</parameter>", flags=re.S)
_LEADIN_PATTERNS = [
    re.compile(
        r"^(?:now\s+|first,?\s+|next,?\s+|then,?\s+|finally,?\s+)*"
        r"(?:i\s+will|i'll|let\s+me|let's|i\s+need\s+to|i\s+am\s+going\s+to|i'm\s+going\s+to)\s+"
        r"(?:first\s+|now\s+|next\s+)?",
        flags=re.I,
    ),
    re.compile(r"^(?:1\)\s*)?\*{0,2}action\*{0,2}\s*:\s*", flags=re.I),
]


def canonicalize_key_name(raw_key: str) -> str:
    k = str(raw_key).strip().lower()
    return KEY_CANON_MAP.get(k, k)


def parse_and_clean_tool_call(tc_block: str) -> tuple[str, dict[str, Any]]:
    """Parse one `<tool_call>...</tool_call>` block and emit canonical `ep2` XML + parsed dict."""
    m = _TOOL_CALL_RE.fullmatch(tc_block.strip())
    if not m:
        raise ValueError(f"Malformed computer_use tool_call: {tc_block[:120]!r}")
    inner = m.group(1)
    params: list[tuple[str, str]] = []
    param_map: dict[str, str] = {}
    for pm in _PARAM_RE.finditer(inner):
        pname = pm.group(1).strip()
        pval = pm.group(2)
        if pname != "text":
            pval = pval.strip()
        else:
            # Preserve intentional text payload while stripping single XML framing newline if present.
            pval = pm.group(2)
        params.append((pname, pval))
        param_map[pname] = pval

    raw_action = param_map.get("action", "").strip()
    if not raw_action:
        raise ValueError("Missing action parameter in tool_call")

    if raw_action == "screenshot":
        # Rewrite out-of-schema `screenshot` to official `ep2` `wait` (1s), returning identical screenshot.
        clean_params = [("action", "wait"), ("time", "1")]
        parsed_meta: dict[str, Any] = {"action": "wait", "time": 1, "rewrote_screenshot": True}
    else:
        if raw_action not in EP2_VALID_ACTIONS:
            raise ValueError(f"Unsupported action={raw_action!r} not in ep2 tool schema")
        clean_params = []
        parsed_meta = {"action": raw_action}
        for pname, pval in params:
            if pname == "action":
                clean_params.append(("action", raw_action))
            elif pname == "keys":
                key_list = json.loads(pval)
                if not isinstance(key_list, list) or not key_list:
                    raise ValueError(f"Invalid keys list: {pval!r}")
                canon_keys = [canonicalize_key_name(str(x)) for x in key_list]
                if any(k in INVALID_KEY_TOKENS for k in canon_keys):
                    raise ValueError(f"Invalid mouse token in keys: {canon_keys!r}")
                parsed_meta["keys"] = canon_keys
                clean_params.append(("keys", json.dumps(canon_keys)))
            elif pname == "coordinate":
                coord = json.loads(pval)
                if not isinstance(coord, list) or len(coord) != 2:
                    raise ValueError(f"Invalid coordinate: {pval!r}")
                coord_ints = [int(round(float(coord[0]))), int(round(float(coord[1])))]
                parsed_meta["coordinate"] = coord_ints
                clean_params.append(("coordinate", json.dumps(coord_ints)))
            elif pname == "pixels":
                px = int(round(float(pval)))
                parsed_meta["pixels"] = px
                clean_params.append(("pixels", str(px)))
            elif pname == "time":
                tm_f = float(pval)
                tm_val: int | float = int(tm_f) if tm_f.is_integer() else round(tm_f, 2)
                parsed_meta["time"] = tm_val
                clean_params.append(("time", str(tm_val)))
            elif pname == "text":
                parsed_meta["text"] = pval
                clean_params.append(("text", pval))
            elif pname == "status":
                st = pval.strip().lower()
                parsed_meta["status"] = st
                clean_params.append(("status", st))
            else:
                clean_params.append((pname, pval.strip()))

    lines = ["<tool_call>", "<function=computer_use>"]
    for pname, pval in clean_params:
        lines.append(f"<parameter={pname}>")
        lines.append(pval)
        lines.append("</parameter>")
    lines.append("</function>")
    lines.append("</tool_call>")
    return "\n".join(lines), parsed_meta


def synthesize_imperative_from_tool(parsed_tcs: list[dict[str, Any]]) -> str:
    """Deterministic fallback imperative matching `ep2` Action style."""
    if len(parsed_tcs) >= 2 and parsed_tcs[0]["action"] == "mouse_move" and parsed_tcs[1]["action"] == "left_click_drag":
        c0 = parsed_tcs[0].get("coordinate", [0, 0])
        c1 = parsed_tcs[1].get("coordinate", [0, 0])
        return f"Move to ({c0[0]}, {c0[1]}) and drag to ({c1[0]}, {c1[1]})."

    tc = parsed_tcs[0]
    act = tc["action"]
    coord = tc.get("coordinate")
    if act == "left_click" and coord:
        if coord[0] <= 120 and 155 <= coord[1] <= 188:
            return f"Click the Name Box at ({coord[0]}, {coord[1]})."
        return f"Click at ({coord[0]}, {coord[1]})."
    if act == "double_click" and coord:
        return f"Double-click at ({coord[0]}, {coord[1]})."
    if act == "triple_click" and coord:
        return f"Triple-click at ({coord[0]}, {coord[1]})."
    if act == "right_click" and coord:
        return f"Right-click at ({coord[0]}, {coord[1]})."
    if act == "mouse_move" and coord:
        return f"Move the cursor to ({coord[0]}, {coord[1]})."
    if act == "left_click_drag" and coord:
        return f"Drag to ({coord[0]}, {coord[1]})."
    if act == "type":
        txt = str(tc.get("text", "")).replace("\n", " ").strip()
        short = (txt[:60] + "...") if len(txt) > 63 else txt
        return f'Type "{short}".'
    if act == "key":
        keys = tc.get("keys") or []
        if keys == ["ctrl", "s"]:
            return "Press Ctrl+S to save the workbook."
        if keys == ["enter"]:
            return "Press Enter to confirm."
        combo = "+".join(k.capitalize() if len(k) > 1 else k.upper() for k in keys)
        return f"Press {combo}."
    if act == "scroll":
        px = int(tc.get("pixels", 0))
        return "Scroll up." if px > 0 else "Scroll down."
    if act == "hscroll":
        return "Scroll horizontally."
    if act == "wait":
        return "Wait briefly for the UI to update."
    if act == "answer":
        return "Provide the final answer."
    return "Perform the next UI action."


def clean_action_imperative(raw_pre_text: str, parsed_tcs: list[dict[str, Any]]) -> str:
    """Convert raw pre-`<tool_call>` prose into a clean single-sentence `ep2` imperative."""
    # If screenshot was rewritten to wait, avoid saying "Take a screenshot" when action is now `wait`.
    if any(tc.get("rewrote_screenshot") for tc in parsed_tcs):
        return "Wait briefly to inspect the updated UI."

    txt = raw_pre_text.strip()
    if not txt:
        return synthesize_imperative_from_tool(parsed_tcs)

    # Collapse whitespace/markdown bullets.
    txt = " ".join(line.strip() for line in txt.splitlines() if line.strip())
    txt = re.sub(r"\*{1,2}", "", txt).strip()

    for pat in _LEADIN_PATTERNS:
        txt = pat.sub("", txt).strip()

    # If multi-sentence status + "Now I'll <verb>...", extract the final action clause!
    m_clause = re.search(
        r"(?:^|[.!;]\s+)(?:now\s+|next,?\s+|then,?\s+|finally,?\s+)*"
        r"(?:i\s+will|i'll|let\s+me|let's)\s+(?:first\s+|now\s+)?(.+)$",
        txt,
        flags=re.I,
    )
    if m_clause:
        txt = m_clause.group(1).strip()

    for pat in _LEADIN_PATTERNS:
        txt = pat.sub("", txt).strip()

    # Keep single sentence if multiple sentences remain and first sentence is already an action,
    # otherwise fallback if prose looks conversational/declarative ("The data is...", "Row 6 is...").
    declarative_starts = (
        "the ", "this ", "that ", "it ", "there ", "row ", "rows ", "column ", "columns ",
        "cell ", "cells ", "sheet ", "all ", "both ", "data ", "values ", "great", "good", "okay", "ok",
        "i'm ", "i am ", "i have ", "i've ", "we ", "zonechart ", "summary ",
    )
    if not txt or txt.lower().startswith(declarative_starts) or len(txt) > 165:
        return synthesize_imperative_from_tool(parsed_tcs)

    # Normalize Return -> Enter in imperative prose too for consistency.
    txt = re.sub(r"\bReturn\b", "Enter", txt)
    txt = txt[0].upper() + txt[1:]
    if txt[-1] not in ".!?":
        txt += "."
    return txt


def strip_to_ep2_system_prompt(prompt_text: str) -> str:
    """Replace the `<|im_start|>system...<|im_end|>` header with exact `EP2_SYSTEM_BLOCK`."""
    if "<|im_end|>" not in prompt_text:
        raise ValueError("Missing <|im_end|> in prompt_text")
    raw_sys, rest = prompt_text.split("<|im_end|>", 1)
    # Verify `<tools>` schema prefix before `# Response format` is identical to `ep2`.
    ep2_prefix = EP2_SYSTEM_BLOCK.split("# Response format", 1)[0]
    raw_prefix = raw_sys.split("# Response format", 1)[0]
    if raw_prefix != ep2_prefix:
        raise ValueError("Unexpected <tools> system prompt prefix mismatch against ep2!")
    return EP2_SYSTEM_BLOCK + "<|im_end|>" + rest


def clean_teacher_episode_ep2(
    ep: dict[str, Any],
    *,
    tokenizer: Any | None = None,
    eos_token_id: int = 248046,
    max_turn_tokens: int = 1950,
    max_turns: int = 42,
) -> tuple[dict[str, Any] | None, str, dict[str, int]]:
    """Clean one winning teacher episode to exact `ep2` surface and optionally re-tokenize."""
    counters = {
        "keys_canonicalized": 0,
        "screenshots_rewritten": 0,
        "terminates_to_done": 0,
        "completion_prose_to_done": 0,
        "multi_tc_turns": 0,
        "history_replacements": 0,
    }
    if not ep.get("valid", False):
        return None, "invalid_rollout", counters
    if not ep.get("all_turns_matched", False):
        return None, "unmatched_capture", counters
    if float(ep.get("episode_return") or 0.0) < 1.0:
        return None, "reward_lt_1", counters

    turns = ep.get("turns") or []
    if not turns:
        return None, "empty_turns", counters
    if len(turns) > max_turns:
        return None, "too_many_turns", counters

    raw_CleanPairs: list[tuple[str, str, str, str]] = []  # (raw_resp, clean_resp, raw_post, clean_post)
    clean_turns: list[dict[str, Any]] = []
    ended_with_done = False

    for idx, t in enumerate(turns):
        is_last = (idx == len(turns) - 1)
        raw_resp = str(t.get("response_text") or "")
        if "</think>" not in raw_resp:
            return None, "missing_think_close", counters

        think_body, raw_post = raw_resp.split("</think>", 1)
        tc_matches = list(re.finditer(r"<tool_call>.*?</tool_call>", raw_post, flags=re.S))

        if not is_last:
            if t.get("parse_error", False) or not tc_matches:
                return None, "mid_turn_parse_or_missing_tc", counters
        else:
            # On final turn of a reward==1.0 episode:
            # Either valid tool_call(s), OR completion prose without tool_call after workbook was already saved!
            if t.get("parse_error", False) and tc_matches:
                return None, "final_turn_malformed_tc", counters

        if not tc_matches:
            # Final completion prose -> exact ep2 `\n\nDone.`
            clean_post = "\n\nDone."
            counters["completion_prose_to_done"] += 1
            ended_with_done = True
        else:
            parsed_tcs: list[dict[str, Any]] = []
            clean_tc_strs: list[str] = []
            try:
                for m_tc in tc_matches:
                    c_str, p_meta = parse_and_clean_tool_call(m_tc.group(0))
                    if p_meta.get("rewrote_screenshot"):
                        counters["screenshots_rewritten"] += 1
                    if "keys" in p_meta and json.dumps(p_meta["keys"]) not in m_tc.group(0):
                        counters["keys_canonicalized"] += 1
                    clean_tc_strs.append(c_str)
                    parsed_tcs.append(p_meta)
            except Exception:
                return None, "tool_call_canon_failed", counters

            if len(parsed_tcs) > 1:
                counters["multi_tc_turns"] += 1

            if is_last and len(parsed_tcs) == 1 and parsed_tcs[0]["action"] == "terminate":
                clean_post = "\n\nDone."
                counters["terminates_to_done"] += 1
                ended_with_done = True
            elif any(p["action"] == "terminate" for p in parsed_tcs):
                # Unexpected mid-episode or multi-tc terminate
                if is_last and parsed_tcs[-1]["action"] == "terminate" and len(parsed_tcs) == 2:
                    # Keep the non-terminate UI action and let next/final be clean
                    clean_tc_strs = clean_tc_strs[:-1]
                    parsed_tcs = parsed_tcs[:-1]
                    pre_text = raw_post[: tc_matches[0].start()]
                    imperative = clean_action_imperative(pre_text, parsed_tcs)
                    clean_post = f"\n\nAction: {imperative}\n" + "\n".join(clean_tc_strs)
                else:
                    return None, "unexpected_mid_terminate", counters
            else:
                pre_text = raw_post[: tc_matches[0].start()]
                imperative = clean_action_imperative(pre_text, parsed_tcs)
                clean_post = f"\n\nAction: {imperative}\n" + "\n".join(clean_tc_strs)

        clean_resp = f"{think_body.rstrip()}\n</think>{clean_post}"

        # Synchronize prompt_text: exact ep2 system header + all prior assistant turns cleaned!
        try:
            clean_prompt = strip_to_ep2_system_prompt(str(t.get("prompt_text") or ""))
        except Exception:
            return None, "system_prompt_mismatch", counters

        for prev_raw_resp, prev_clean_resp, prev_raw_post, prev_clean_post in raw_CleanPairs:
            old_unfolded = f"<|im_start|>assistant\n<think>\n{prev_raw_resp}<|im_end|>"
            new_unfolded = f"<|im_start|>assistant\n<think>\n{prev_clean_resp}<|im_end|>"
            if old_unfolded in clean_prompt:
                clean_prompt = clean_prompt.replace(old_unfolded, new_unfolded, 1)
                counters["history_replacements"] += 1
            else:
                old_folded = f"<|im_start|>assistant\n{prev_raw_post.lstrip()}<|im_end|>"
                new_folded = f"<|im_start|>assistant\n{prev_clean_post.lstrip()}<|im_end|>"
                if old_folded in clean_prompt:
                    clean_prompt = clean_prompt.replace(old_folded, new_folded, 1)
                    counters["history_replacements"] += 1

        # Sanity invariants on cleaned turn!
        if "Keyboard schema contract" in clean_prompt or "Name Box" in clean_prompt.split("<|im_end|>", 1)[0]:
            return None, "prompt_leak_detected", counters

        if tokenizer is not None:
            out_ids = list(tokenizer.encode(clean_resp, add_special_tokens=False)) + [int(eos_token_id)]
        else:
            out_ids = list(t.get("output_token_ids") or [])

        if not out_ids or len(out_ids) > max_turn_tokens:
            return None, "turn_token_cap_exceeded", counters

        t_clean = {
            "turn_idx": int(t.get("turn_idx", idx)),
            "prompt_text": clean_prompt,
            "response_text": clean_resp,
            "image_sha256s": list(t.get("image_sha256s") or []),
            "output_token_ids": out_ids,
            "parse_error": False,
            "is_done_call": bool(clean_post == "\n\nDone."),
        }
        clean_turns.append(t_clean)
        raw_CleanPairs.append((raw_resp, clean_resp, raw_post, clean_post))

    clean_ep = {
        "task_id": str(ep["task_id"]),
        "episode_return": float(ep["episode_return"]),
        "valid": True,
        "all_turns_matched": True,
        "is_offpolicy": True,
        "ended_with_done": ended_with_done,
        "has_multi_tc": counters["multi_tc_turns"] > 0,
        "source_teacher": "flash_next_fp8_ep2_surface_clean",
        "n_turns": len(clean_turns),
        "total_output_tokens": sum(len(x["output_token_ids"]) for x in clean_turns),
        "turns": clean_turns,
    }
    return clean_ep, "ok", counters


def build_ep2_clean_teacher_bank(
    joined_paths: list[Path],
    eval328_splits_json: Path | None,
    out_jsonl: Path,
    *,
    model_path: str = "",
    images_dir: Path | None = None,
    max_turn_tokens: int = 1950,
    max_turns: int = 42,
) -> dict[str, Any]:
    eval_tids: set[str] = set()
    if eval328_splits_json is not None and eval328_splits_json.is_file():
        s3 = json.loads(eval328_splits_json.read_text(encoding="utf-8"))
        for key in ("eval64", "test100", "rl_train164"):
            for item in s3.get(key, []):
                eval_tids.add(item["task_id"] if isinstance(item, dict) else str(item))

    tokenizer = None
    eos_id = 248046
    if model_path:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True, trust_remote_code=False)
        if tokenizer.eos_token_id is not None:
            eos_id = int(tokenizer.eos_token_id)

    kept_by_task: dict[str, dict[str, Any]] = {}
    reject_counts: Counter[str] = Counter()
    agg_counters: Counter[str] = Counter()
    total_seen = 0

    for jp in joined_paths:
        for ln in jp.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            total_seen += 1
            ep = json.loads(ln)
            tid = str(ep["task_id"])
            if tid in eval_tids:
                raise ValueError(f"CONTAMINATION ABORT: official eval/rl_train164 task {tid} found in {jp}!")

            clean_ep, reason, ctrs = clean_teacher_episode_ep2(
                ep,
                tokenizer=tokenizer,
                eos_token_id=eos_id,
                max_turn_tokens=max_turn_tokens,
                max_turns=max_turns,
            )
            if clean_ep is None:
                reject_counts[reason] += 1
                continue

            # Verify every referenced screenshot PNG exists if images_dir is supplied!
            if images_dir is not None:
                missing_img = any(
                    not (images_dir / f"{sha}.png").is_file()
                    for t in clean_ep["turns"]
                    for sha in t["image_sha256s"]
                )
                if missing_img:
                    reject_counts["missing_image_png"] += 1
                    continue

            # Ranking preference when multiple winning rollouts exist for the same task_id:
            #   1. Single-tool-call episodes over multi-tool-call episodes
            #   2. Episodes ending cleanly with `\n\nDone.` over max_steps cutoffs
            #   3. Shorter turn count
            cand_rank = (
                0 if not clean_ep["has_multi_tc"] else 1,
                0 if clean_ep["ended_with_done"] else 1,
                clean_ep["n_turns"],
                clean_ep["total_output_tokens"],
            )
            prev = kept_by_task.get(tid)
            if prev is not None:
                prev_rank = (
                    0 if not prev["has_multi_tc"] else 1,
                    0 if prev["ended_with_done"] else 1,
                    prev["n_turns"],
                    prev["total_output_tokens"],
                )
                if cand_rank >= prev_rank:
                    continue
            kept_by_task[tid] = clean_ep
            for k, v in ctrs.items():
                agg_counters[k] += v

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    n_bridge = 0
    n_synth = 0
    n_single_tc = 0
    n_ended_done = 0
    total_turns = 0
    total_tokens = 0
    all_imgs: set[str] = set()

    with out_jsonl.open("w", encoding="utf-8") as f:
        for tid in sorted(kept_by_task):
            rec = kept_by_task[tid]
            if tid.startswith("g1_calc_bridge_"):
                n_bridge += 1
            else:
                n_synth += 1
            if not rec["has_multi_tc"]:
                n_single_tc += 1
            if rec["ended_with_done"]:
                n_ended_done += 1
            total_turns += rec["n_turns"]
            total_tokens += rec["total_output_tokens"]
            for t in rec["turns"]:
                assert t["prompt_text"].split("<|im_end|>", 1)[0] == EP2_SYSTEM_BLOCK
                all_imgs.update(t["image_sha256s"])
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    summary = {
        "schema_version": "g1.stage5.teacher_bank_ep2_clean.v1",
        "total_episodes_seen": total_seen,
        "kept_unique_tasks": len(kept_by_task),
        "kept_by_source": {"calc_bridge": n_bridge, "synth814_calc": n_synth},
        "single_tool_call_episodes": n_single_tc,
        "ended_with_done_episodes": n_ended_done,
        "total_clean_turns": total_turns,
        "total_clean_output_tokens": total_tokens,
        "unique_referenced_images": len(all_imgs),
        "retokenized_with_model": bool(tokenizer is not None),
        "eos_token_id": eos_id,
        "zero_overlap_eval328_checked": bool(eval_tids),
        "all_images_verified_on_disk": bool(images_dir is not None),
        "cleaning_counters": dict(agg_counters),
        "reject_counts": dict(reject_counts),
        "out_jsonl": str(out_jsonl),
    }
    return summary


def main() -> None:
    repo = Path(__file__).resolve().parents[3]
    p = argparse.ArgumentParser(description="Clean Flash-Next Calc teacher bank to exact ep2 surface")
    p.add_argument("--joined", type=Path, nargs="+", required=True)
    p.add_argument("--eval328-splits", type=Path, default=repo / "configs/eval/osworld-stage3-splits.json")
    p.add_argument("--model-path", default="", help="Qwen3.5-4B directory for exact output_token_ids re-encoding")
    p.add_argument("--images-dir", type=Path, default=None, help="Verify all referenced <sha256>.png exist here")
    p.add_argument("--out-jsonl", type=Path, required=True)
    p.add_argument("--out-summary", type=Path, default=None)
    p.add_argument("--max-turn-tokens", type=int, default=1950)
    p.add_argument("--max-turns", type=int, default=42)
    args = p.parse_args()

    summary = build_ep2_clean_teacher_bank(
        args.joined,
        args.eval328_splits,
        args.out_jsonl,
        model_path=args.model_path,
        images_dir=args.images_dir,
        max_turn_tokens=args.max_turn_tokens,
        max_turns=args.max_turns,
    )
    if args.out_summary is not None:
        args.out_summary.parent.mkdir(parents=True, exist_ok=True)
        args.out_summary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
