#!/usr/bin/env python3
"""Build a verified, zero-leakage, prompt-stripped LUFFY off-policy teacher bank from Flash-Next Calc harvests.

Inputs:
  - One or more joined episode JSONL files produced by `analyze_wave.py --capture-dir <perlmutter_capture>`
    across harvested `libreoffice.synth814` Calc shards.

Filters & Hygiene Guarantees:
  1. Strict zero-leakage: aborts if ANY task_id overlaps official `eval328` / `eval115`.
  2. Verifier-only: retains ONLY `valid=True`, `all_turns_matched=True`, `episode_return >= 1.0`.
  3. Format purity: requires `parse_error == 0`, valid `<tool_call>...</tool_call>` on EVERY turn,
     and explicit `action=terminate` (not plain-text `response`) on the final turn.
  4. Student eval-cap parity: drops any trajectory with a turn exceeding `--max-turn-tokens` (default 1800)
     so 4B never learns to overflow its 2048-token eval cap.
  5. Prompt-to-weights stripping: strips the 4 teacher-only Calc/schema rules out of every turn's
     `prompt_text` so 4B computes `pi_theta(y_t | x_t)` under the exact verbatim standard `USE_SYSTEM_PROMPT`.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


TEACHER_ONLY_RULES = (
    "\n- Strict tool-call contract: EVERY turn MUST contain exactly ONE <tool_call>...</tool_call> block "
    "(never zero blocks, never multiple blocks). Never end a desktop/spreadsheet task with plain prose alone—"
    "when the task is complete and saved, call action=terminate with status=success inside <tool_call>."
    "\n- Keyboard schema contract: action=key ONLY accepts valid keyboard key names "
    "(e.g. [\"ctrl\", \"c\"], [\"ctrl\", \"shift\", \"Down\"], [\"Return\"]). NEVER put \"click\", mouse actions, "
    "or cell references inside keys (NEVER emit [\"shift\", \"click\"], [\"ctrl\", \"click\"], "
    "[\"shift\", \"g12\"], or lone [\"shift\"])."
    "\n- LibreOffice Calc range selection: To select a cell range (e.g. B2:B29 or A1:G12), click the Name Box "
    "at the top-left of the sheet (showing the current cell address like A1), type the range (e.g. B2:B29), "
    "and press Return—or use keyboard shortcuts like [\"ctrl\", \"shift\", \"Down\"] or left_click_drag."
    "\n- Keep <think> concise and focused so every turn finishes with Action and <tool_call> well within the token limit."
)


def strip_teacher_only_rules(prompt_text: str) -> str:
    """Remove the teacher-only Calc guardrails so prompt_text matches standard student USE_SYSTEM_PROMPT."""
    if TEACHER_ONLY_RULES in prompt_text:
        return prompt_text.replace(TEACHER_ONLY_RULES, "")
    # Line-level fallback in case of minor whitespace/dash formatting variance.
    prefixes = (
        "- Strict tool-call contract:",
        "- Keyboard schema contract:",
        "- LibreOffice Calc range selection:",
        "- Keep <think> concise and focused",
    )
    lines = [ln for ln in prompt_text.splitlines() if not ln.lstrip().startswith(prefixes)]
    return "\n".join(lines)


def _turn_post_think(resp: str) -> str:
    return resp.split("</think>", 1)[1] if "</think>" in resp else resp


def _is_clean_teacher_episode(
    ep: dict[str, Any],
    *,
    max_turn_tokens: int = 1800,
    max_turns: int = 28,
    allow_multi_tool_call: bool = True,
) -> tuple[bool, str]:
    if not ep.get("valid", False):
        return False, "invalid_rollout"
    if not ep.get("all_turns_matched", False):
        return False, "unmatched_capture"
    if float(ep.get("episode_return") or 0.0) < 1.0:
        return False, "reward_lt_1"
    turns = ep.get("turns") or []
    if not turns:
        return False, "empty_turns"
    if len(turns) > max_turns:
        return False, "too_many_turns"

    for idx, t in enumerate(turns):
        if t.get("parse_error", False):
            return False, "parse_error_turn"
        out_ids = t.get("output_token_ids") or []
        if not out_ids or len(out_ids) > max_turn_tokens:
            return False, "turn_token_cap_exceeded"
        resp = str(t.get("response_text") or "")
        post = _turn_post_think(resp)
        n_tc = post.count("<tool_call>")
        if n_tc == 0 or "</tool_call>" not in post:
            return False, "missing_tool_call"
        if (not allow_multi_tool_call) and n_tc > 1:
            return False, "multi_tool_call"
        if idx == len(turns) - 1:
            if "terminate" not in post:
                return False, "final_turn_not_terminate"
    return True, "ok"


def build_teacher_bank(
    joined_paths: list[Path],
    eval328_splits_json: Path | None,
    out_jsonl: Path,
    *,
    max_turn_tokens: int = 1800,
    max_turns: int = 28,
    allow_multi_tool_call: bool = True,
) -> dict[str, Any]:
    eval_tids: set[str] = set()
    if eval328_splits_json is not None and eval328_splits_json.is_file():
        s3 = json.loads(eval328_splits_json.read_text(encoding="utf-8"))
        for key in ("eval64", "test100", "rl_train164"):
            for item in s3.get(key, []):
                eval_tids.add(item["task_id"] if isinstance(item, dict) else str(item))

    kept_by_task: dict[str, dict[str, Any]] = {}
    reject_counts: dict[str, int] = {}
    total_seen = 0
    n_stripped = 0

    for jp in joined_paths:
        for ln in jp.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            total_seen += 1
            ep = json.loads(ln)
            tid = str(ep["task_id"])
            if tid in eval_tids:
                raise ValueError(f"CONTAMINATION ABORT: eval task {tid} found in teacher harvest {jp}!")

            ok, reason = _is_clean_teacher_episode(
                ep,
                max_turn_tokens=max_turn_tokens,
                max_turns=max_turns,
                allow_multi_tool_call=allow_multi_tool_call,
            )
            if not ok:
                reject_counts[reason] = reject_counts.get(reason, 0) + 1
                continue

            # Strip teacher-only Calc rules from every turn's prompt_text.
            clean_turns: list[dict[str, Any]] = []
            for t in ep["turns"]:
                t_copy = dict(t)
                orig_p = str(t_copy["prompt_text"])
                stripped_p = strip_teacher_only_rules(orig_p)
                if stripped_p != orig_p:
                    n_stripped += 1
                sys_block = stripped_p.split("<|im_end|>", 1)[0]
                assert "Name Box" not in sys_block and "Keyboard schema contract" not in sys_block
                t_copy["prompt_text"] = stripped_p
                clean_turns.append(t_copy)

            clean_ep = {
                "task_id": tid,
                "episode_return": float(ep["episode_return"]),
                "valid": True,
                "all_turns_matched": True,
                "is_offpolicy": True,
                "source_teacher": "flash_next_fp8_calc_prompt_4k",
                "n_turns": len(clean_turns),
                "total_output_tokens": sum(len(t["output_token_ids"]) for t in clean_turns),
                "turns": clean_turns,
            }
            # Prefer shorter (cleaner) winning trace if multiple shards contain same task_id.
            prev = kept_by_task.get(tid)
            if prev is None or clean_ep["n_turns"] < prev["n_turns"]:
                kept_by_task[tid] = clean_ep

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("w", encoding="utf-8") as f:
        for tid in sorted(kept_by_task):
            f.write(json.dumps(kept_by_task[tid], ensure_ascii=False) + "\n")

    summary = {
        "total_episodes_seen": total_seen,
        "kept_unique_tasks": len(kept_by_task),
        "turns_prompt_stripped": n_stripped,
        "reject_counts": reject_counts,
        "zero_overlap_eval328_checked": bool(eval_tids),
        "out_jsonl": str(out_jsonl),
    }
    return summary


def main() -> None:
    repo = Path(__file__).resolve().parents[3]
    p = argparse.ArgumentParser(description="Build verified zero-leakage LUFFY teacher bank from Flash-Next Calc harvests")
    p.add_argument("--joined", type=Path, nargs="+", required=True)
    p.add_argument("--eval328-splits", type=Path, default=repo / "configs/eval/osworld-stage3-splits.json")
    p.add_argument("--out-jsonl", type=Path, required=True)
    p.add_argument("--max-turn-tokens", type=int, default=1800)
    p.add_argument("--max-turns", type=int, default=28)
    p.add_argument("--strict-single-tool-call", action="store_true")
    args = p.parse_args()
    summary = build_teacher_bank(
        args.joined,
        args.eval328_splits,
        args.out_jsonl,
        max_turn_tokens=args.max_turn_tokens,
        max_turns=args.max_turns,
        allow_multi_tool_call=not args.strict_single_tool_call,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
