#!/usr/bin/env python3
"""Analyze Stage 3 RL rollout waves (pass@1, pass@G, active group yield, behavioral canaries)
and join GCP text rollout archives with Perlmutter serving logprob/token-ID captures for TIS.
"""
from __future__ import annotations

import argparse
from collections import defaultdict, deque
import hashlib
import json
from pathlib import Path
import re
import statistics
import tarfile
from typing import Any

THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _domain_from_task_id(task_id: str) -> str:
    if task_id.startswith("osworld_"):
        body = task_id[len("osworld_"):]
        if "_" in body:
            return body.rsplit("_", 1)[0]
    if task_id.startswith("synth_impress_"):
        return "libreoffice_impress"
    if task_id.startswith("synth_calc_") or task_id.startswith("g1_calc_bridge_"):
        return "libreoffice_calc"
    if task_id.startswith("synth_writer_"):
        return "libreoffice_writer"
    if task_id.startswith("g1_ma_bridge_"):
        return "multi_apps"
    return "unknown"


def _classify_turn(response_text: str, actions_json: dict[str, Any] | None) -> dict[str, Any]:
    m = THINK_RE.search(response_text)
    if m:
        think_chars = len(m.group(1).strip())
        has_think = True
        post_think = response_text[m.end():].strip()
    elif "</think>" in response_text:
        # Qwen3.5 chat template with enable_thinking=True appends "<think>\n" to the prompt,
        # so the generated response starts directly in reasoning text and closes with "</think>".
        pre, post = response_text.split("</think>", 1)
        think_chars = len(pre.strip())
        has_think = True
        post_think = post.strip()
    else:
        think_chars = 0
        has_think = False
        post_think = response_text.strip()

    executed = []
    if isinstance(actions_json, dict):
        executed = actions_json.get("executed_actions") or []
    tool_names = []
    if isinstance(executed, list):
        for act in executed:
            if isinstance(act, dict):
                name = act.get("name") or act.get("tool") or act.get("action_type") or ""
                if name:
                    tool_names.append(str(name).lower())

    lower_post = post_think.lower()
    is_done_call = (
        any(t in {"response", "terminate", "done"} for t in tool_names)
        or ("<tool_call>" not in lower_post and ("done." in lower_post or lower_post == "done"))
        or '"name": "response"' in lower_post
        or "'name': 'response'" in lower_post
        or "<function=response>" in lower_post
        or "<function=terminate>" in lower_post
    )
    # A turn has a parse error when it neither executed any tool nor emitted a Done/response message.
    has_tool_call = bool(tool_names) or "<tool_call>" in lower_post or "<function=" in lower_post
    parse_error = (not has_tool_call) and (not is_done_call)

    return {
        "think_chars": think_chars,
        "has_think": has_think,
        "is_done_call": is_done_call,
        "parse_error": parse_error,
        "tool_names": tool_names,
    }


def _read_trace_files_from_dir(root: Path) -> dict[str, bytes]:
    files: dict[str, bytes] = {}
    for p in root.rglob("*"):
        if p.is_file():
            files[p.relative_to(root).as_posix()] = p.read_bytes()
    return files


def _read_trace_files_from_tar(tar_path: Path) -> dict[str, bytes]:
    files: dict[str, bytes] = {}
    with tarfile.open(tar_path, "r:*") as tf:
        for m in tf.getmembers():
            if not m.isfile():
                continue
            rel = m.name.lstrip("./")
            fobj = tf.extractfile(m)
            if fobj is not None:
                files[rel] = fobj.read()
    return files


def extract_rollouts_from_files(files: dict[str, bytes]) -> list[dict[str, Any]]:
    """Parse CUA-Lite rollout sample directories into structured episode records."""
    # Locate sample directories via sample_XX/summary.json OR sample_XX/turn_0000/01_prompt.txt.
    sample_re = re.compile(r"(?:^|/)([^/]+)/(sample_(\d+))/(summary\.json|error\.txt|turn_(\d+)/(.+))$")
    grouped: dict[tuple[str, int], dict[str, Any]] = {}

    for rel, raw in files.items():
        m = sample_re.search(rel)
        if not m:
            continue
        task_id = m.group(1)
        sample_idx = int(m.group(3))
        tail = m.group(4)
        key = (task_id, sample_idx)
        rec = grouped.setdefault(key, {
            "task_id": task_id,
            "domain": _domain_from_task_id(task_id),
            "sample_idx": sample_idx,
            "summary": None,
            "error": None,
            "turns": defaultdict(dict),
        })
        if tail == "summary.json":
            rec["summary"] = json.loads(raw.decode("utf-8"))
        elif tail == "error.txt":
            rec["error"] = raw.decode("utf-8", errors="replace")
        elif m.group(5) is not None:
            turn_idx = int(m.group(5))
            subfile = m.group(6)
            rec["turns"][turn_idx][subfile] = raw

    rollouts: list[dict[str, Any]] = []
    for (task_id, sample_idx) in sorted(grouped):
        rec = grouped[(task_id, sample_idx)]
        summary = rec["summary"]
        valid = isinstance(summary, dict) and summary.get("episode_return") is not None and not rec["error"]
        episode_return = float(summary["episode_return"]) if valid else None
        solved = bool(valid and episode_return is not None and episode_return >= 1.0 - 1e-6)
        truncated = bool(summary.get("truncated", False)) if isinstance(summary, dict) else False
        terminated = bool(summary.get("terminated", False)) if isinstance(summary, dict) else False

        turns_out: list[dict[str, Any]] = []
        parse_errors = 0
        think_chars_list: list[int] = []
        for tidx in sorted(rec["turns"]):
            tfiles = rec["turns"][tidx]
            prompt_txt = tfiles.get("01_prompt.txt", b"").decode("utf-8", errors="replace")
            resp_txt = tfiles.get("02_response.txt", b"").decode("utf-8", errors="replace")
            actions_obj = None
            if "03_actions.json" in tfiles:
                try:
                    actions_obj = json.loads(tfiles["03_actions.json"].decode("utf-8"))
                except json.JSONDecodeError:
                    actions_obj = None
            cls = _classify_turn(resp_txt, actions_obj)
            if cls["parse_error"]:
                parse_errors += 1
            think_chars_list.append(cls["think_chars"])
            turns_out.append({
                "turn_idx": tidx,
                "prompt_sha256": sha256_text(prompt_txt) if prompt_txt else "",
                "response_sha256": sha256_text(resp_txt) if resp_txt else "",
                "prompt_chars": len(prompt_txt),
                "response_chars": len(resp_txt),
                **cls,
            })

        n_turns = int(summary.get("n_turns", len(turns_out))) if isinstance(summary, dict) else len(turns_out)
        last_is_done = bool(turns_out and turns_out[-1]["is_done_call"])
        premature_done = bool(valid and not solved and (last_is_done or (terminated and not truncated)))
        max_steps_loop = bool(valid and not solved and not premature_done and (truncated or n_turns >= 30))

        rollouts.append({
            "task_id": task_id,
            "domain": rec["domain"],
            "sample_idx": sample_idx,
            "valid": valid,
            "episode_return": episode_return,
            "solved": solved,
            "n_turns": n_turns,
            "terminated": terminated,
            "truncated": truncated,
            "premature_done": premature_done,
            "max_steps_loop": max_steps_loop,
            "parse_error_turns": parse_errors,
            "mean_think_chars": round(statistics.mean(think_chars_list), 1) if think_chars_list else 0.0,
            "error": rec["error"],
            "turns": turns_out,
        })
    return rollouts


def summarize_wave(rollouts: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute pass@1, pass@G, active group yield (0/G, 1..G-1/G, G/G), and behavioral canaries."""
    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rollouts:
        by_task[r["task_id"]].append(r)

    valid_rollouts = [r for r in rollouts if r["valid"]]
    solved_rollouts = [r for r in valid_rollouts if r["solved"]]
    failed_rollouts = [r for r in valid_rollouts if not r["solved"]]

    total_turns = sum(len(r["turns"]) for r in valid_rollouts)
    total_parse_err_turns = sum(r["parse_error_turns"] for r in valid_rollouts)
    all_think_chars = [t["think_chars"] for r in valid_rollouts for t in r["turns"]]

    dead_zero_groups = 0
    active_groups = 0
    saturated_all_solved_groups = 0
    insufficient_valid_groups = 0
    pass_at_g_tasks = 0
    domain_stats: dict[str, dict[str, Any]] = defaultdict(lambda: {
        "tasks": 0, "valid_rollouts": 0, "solved_rollouts": 0,
        "pass_at_g_tasks": 0, "active_groups": 0, "dead_zero_groups": 0,
    })

    per_task_summary: list[dict[str, Any]] = []
    for task_id, items in sorted(by_task.items()):
        dom = items[0]["domain"]
        v_items = [x for x in items if x["valid"]]
        n_v = len(v_items)
        n_s = sum(1 for x in v_items if x["solved"])
        rewards = [float(x["episode_return"]) for x in v_items]
        has_variance = n_v >= 2 and (max(rewards) - min(rewards) > 1e-6)

        ds = domain_stats[dom]
        ds["tasks"] += 1
        ds["valid_rollouts"] += n_v
        ds["solved_rollouts"] += n_s
        if n_s >= 1:
            pass_at_g_tasks += 1
            ds["pass_at_g_tasks"] += 1

        if n_v < 2:
            insufficient_valid_groups += 1
            status = "insufficient_valid"
        elif has_variance:
            active_groups += 1
            ds["active_groups"] += 1
            status = "active"
        elif n_s == 0:
            dead_zero_groups += 1
            ds["dead_zero_groups"] += 1
            status = "dead_0"
        else:
            saturated_all_solved_groups += 1
            status = "all_solved"

        per_task_summary.append({
            "task_id": task_id,
            "domain": dom,
            "group_total": len(items),
            "valid": n_v,
            "solved": n_s,
            "mean_return": round(statistics.mean(rewards), 4) if rewards else None,
            "status": status,
        })

    n_tasks = len(by_task)
    n_valid = len(valid_rollouts)
    n_failed = len(failed_rollouts)
    premature_done_n = sum(1 for r in failed_rollouts if r["premature_done"])
    max_steps_n = sum(1 for r in failed_rollouts if r["max_steps_loop"])

    return {
        "n_tasks": n_tasks,
        "n_rollouts_total": len(rollouts),
        "n_rollouts_valid": n_valid,
        "valid_rate_pct": round(100.0 * n_valid / len(rollouts), 2) if rollouts else 0.0,
        "pass_at_1_pct": round(100.0 * len(solved_rollouts) / n_valid, 2) if n_valid else 0.0,
        "mer_pct": round(100.0 * statistics.mean(r["episode_return"] for r in valid_rollouts), 2) if n_valid else 0.0,
        "pass_at_g_pct": round(100.0 * pass_at_g_tasks / n_tasks, 2) if n_tasks else 0.0,
        "headroom_pts": round(
            (100.0 * pass_at_g_tasks / n_tasks) - (100.0 * len(solved_rollouts) / n_valid), 2
        ) if (n_tasks and n_valid) else 0.0,
        "rl_group_partition": {
            "active_nonzero_var": active_groups,
            "active_pct": round(100.0 * active_groups / n_tasks, 2) if n_tasks else 0.0,
            "dead_zero_solves": dead_zero_groups,
            "dead_zero_pct": round(100.0 * dead_zero_groups / n_tasks, 2) if n_tasks else 0.0,
            "saturated_all_solved": saturated_all_solved_groups,
            "insufficient_valid": insufficient_valid_groups,
        },
        "behavioral_canaries": {
            "premature_done_count": premature_done_n,
            "premature_done_of_failures_pct": round(100.0 * premature_done_n / n_failed, 2) if n_failed else 0.0,
            "max_steps_loop_count": max_steps_n,
            "max_steps_of_failures_pct": round(100.0 * max_steps_n / n_failed, 2) if n_failed else 0.0,
            "total_turns": total_turns,
            "parse_error_turns": total_parse_err_turns,
            "parse_error_rate_pct": round(100.0 * total_parse_err_turns / total_turns, 3) if total_turns else 0.0,
            "mean_think_chars": round(statistics.mean(all_think_chars), 1) if all_think_chars else 0.0,
            "mean_turns_solved": round(statistics.mean(r["n_turns"] for r in solved_rollouts), 2) if solved_rollouts else 0.0,
            "mean_turns_failed": round(statistics.mean(r["n_turns"] for r in failed_rollouts), 2) if failed_rollouts else 0.0,
        },
        "per_domain": dict(sorted(domain_stats.items())),
        "per_task": per_task_summary,
    }


def join_wave_with_capture(
    rollouts: list[dict[str, Any]],
    capture_files: list[Path],
    *,
    wave_tag: str = "",
    expected_adapter: str = "",
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Join GCP episode traces with Perlmutter vLLM logprob/token-ID capture records.

    Matches deterministically on ``(prompt_sha256, response_sha256)`` in chronological FIFO order,
    verifying single-adapter provenance (0 stale-policy version mixing).
    """
    raw_records: list[dict[str, Any]] = []
    for p in sorted(capture_files):
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            if wave_tag and rec.get("wave_tag", "") != wave_tag:
                continue
            raw_records.append(rec)
    raw_records.sort(key=lambda r: float(r.get("ts", 0.0)))

    index: dict[tuple[str, str], deque[dict[str, Any]]] = defaultdict(deque)
    for rec in raw_records:
        key = (str(rec.get("prompt_sha256", "")), str(rec.get("response_sha256", "")))
        index[key].append(rec)

    matched_turns = 0
    missing_turns = 0
    adapters_seen: set[str] = set()
    stale_adapter_turns = 0
    joined_episodes: list[dict[str, Any]] = []

    for ep in rollouts:
        joined_turns: list[dict[str, Any]] = []
        for t in ep["turns"]:
            key = (t["prompt_sha256"], t["response_sha256"])
            bucket = index.get(key)
            cap = bucket.popleft() if bucket else None
            if cap is None:
                missing_turns += 1
                continue
            matched_turns += 1
            ad = str(cap.get("adapter", ""))
            adapters_seen.add(ad)
            if expected_adapter and ad != expected_adapter:
                stale_adapter_turns += 1
            joined_turns.append({
                "turn_idx": t["turn_idx"],
                "request_id": cap["request_id"],
                "adapter": ad,
                "adapter_path": cap.get("adapter_path"),
                "adapter_int_id": cap.get("adapter_int_id"),
                "image_sha256s": cap.get("image_sha256s", []),
                "prompt_text": cap["prompt_text"],
                "response_text": cap["response_text"],
                "prompt_token_ids": cap["prompt_token_ids"],
                "output_token_ids": cap["output_token_ids"],
                "output_logprobs": cap["output_logprobs"],
                "finish_reason": cap.get("finish_reason", "stop"),
                "is_done_call": t["is_done_call"],
                "parse_error": t["parse_error"],
                "think_chars": t["think_chars"],
            })

        ep_copy = {k: v for k, v in ep.items() if k != "turns"}
        ep_copy["turns"] = joined_turns
        ep_copy["all_turns_matched"] = len(joined_turns) == len(ep["turns"])
        joined_episodes.append(ep_copy)

    total_expected = matched_turns + missing_turns
    report = {
        "capture_records_loaded": len(raw_records),
        "matched_turns": matched_turns,
        "missing_turns": missing_turns,
        "match_rate_pct": round(100.0 * matched_turns / total_expected, 3) if total_expected else 0.0,
        "adapters_seen": sorted(adapters_seen),
        "stale_adapter_turns": stale_adapter_turns,
        "zero_stale_policy_mixing": (stale_adapter_turns == 0 and len(adapters_seen) <= 1),
    }
    return joined_episodes, report


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze Stage 3 RL wave traces and optionally join vLLM captures.")
    parser.add_argument("--traces", type=Path, required=True, help="Path to rollout .tar.gz or extracted directory")
    parser.add_argument("--out-summary", type=Path, default=None, help="Optional JSON summary output path")
    parser.add_argument("--capture-dir", type=Path, default=None, help="Optional Perlmutter capture dir (turns-*.jsonl)")
    parser.add_argument("--wave-tag", default="", help="Optional wave_tag filter for capture join")
    parser.add_argument("--expected-adapter", default="", help="Assert all joined turns came from this adapter")
    parser.add_argument("--out-joined-jsonl", type=Path, default=None, help="Optional joined RL episode JSONL output")
    args = parser.parse_args()

    files = _read_trace_files_from_tar(args.traces) if args.traces.is_file() else _read_trace_files_from_dir(args.traces)
    rollouts = extract_rollouts_from_files(files)
    summary = summarize_wave(rollouts)

    if args.capture_dir is not None:
        cap_files = sorted(args.capture_dir.glob("turns-*.jsonl"))
        joined, join_report = join_wave_with_capture(
            rollouts,
            cap_files,
            wave_tag=args.wave_tag,
            expected_adapter=args.expected_adapter,
        )
        summary["capture_join"] = join_report
        if args.out_joined_jsonl is not None:
            args.out_joined_jsonl.parent.mkdir(parents=True, exist_ok=True)
            with args.out_joined_jsonl.open("w", encoding="utf-8") as f:
                for ep in joined:
                    f.write(json.dumps(ep, ensure_ascii=False) + "\n")

    if args.out_summary is not None:
        args.out_summary.parent.mkdir(parents=True, exist_ok=True)
        args.out_summary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(json.dumps({k: v for k, v in summary.items() if k != "per_task"}, indent=2))


if __name__ == "__main__":
    main()
