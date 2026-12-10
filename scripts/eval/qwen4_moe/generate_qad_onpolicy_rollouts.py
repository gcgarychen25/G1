#!/usr/bin/env python3
"""Generate on-policy 4-bit W4A16 student rollouts on real 1920x1080 OSWorld states for Stage 8 OPD-QAD.

Runs natively on Perlmutter 4x A100-80GB inside `docker.io/vllm/vllm-openai:qwen4` (zero GCP required),
loading an exported Stage 8 W4A16 checkpoint with exact Qwen4 sm_80 invariants:
  - `trust_remote_code=True`, `kv_cache_dtype="auto"`, `engram_config={"cpu_offload": True}`
  - `skip_special_tokens=False`, `spaces_between_special_tokens=False`
  - Optional MTP k=3 speculative decoding
Emits exact `load_qad_turn_samples_from_jsonl`-compatible JSONL (`prompt_token_ids`, student
`output_token_ids`, `image_sha256s`, `response_text`) plus a structured behavioral audit
(`<think>` repetition-loop collapse rate, unclosed `<think>` rate, `<tool_call>` format validity, tok/s).
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
import time
from typing import Any

from PIL import Image

from g1.training.qad.qad_objective import compute_repetition_loop_metrics

_TOOL_CALL_RE = re.compile(r"<tool_call>\s*<function=computer_use>.*?</function>\s*</tool_call>", re.DOTALL)


def _check_response_format(text: str) -> dict[str, bool]:
    has_close_think = "</think>" in text
    has_valid_tool_call = bool(_TOOL_CALL_RE.search(text))
    # Stray space before </think> or around <tool_call> tags
    has_stray_tag_space = (" </think>" in text and "\n </think>" in text) or "<tool_call> \n" in text
    return {
        "has_close_think": has_close_think,
        "has_valid_tool_call": has_valid_tool_call,
        "has_stray_tag_space": has_stray_tag_space,
    }


def _load_source_turns(
    jsonl_path: Path,
    images_dir: Path,
    *,
    max_turns: int,
    allow_eval_prefix: bool = False,
) -> list[dict[str, Any]]:
    turns_out: list[dict[str, Any]] = []
    with jsonl_path.open("r", encoding="utf-8") as fh:
        for ep_idx, raw in enumerate(fh):
            raw = raw.strip()
            if not raw:
                continue
            ep = json.loads(raw)
            task_id = str(ep.get("task_id", f"task_{ep_idx}"))
            if not allow_eval_prefix and task_id.startswith("osworld_"):
                raise ValueError(f"Refusing eval-contaminated task_id={task_id!r} for training rollout generation!")
            domain = str(ep.get("domain", "unknown"))
            ep_id = str(ep.get("episode_id", f"{task_id}_ep{ep_idx}"))
            ep_turns = ep.get("turns") if isinstance(ep.get("turns"), list) else [ep]
            for t_idx, turn in enumerate(ep_turns):
                pt = str(turn.get("prompt_text") or "")
                shas = list(turn.get("image_sha256s") or [])
                if not pt or not shas:
                    continue
                img_path = images_dir / f"{shas[0]}.png"
                if not img_path.is_file():
                    continue
                turns_out.append(
                    {
                        "episode_id": ep_id,
                        "task_id": task_id,
                        "domain": domain,
                        "turn_idx": int(turn.get("turn_idx", t_idx)),
                        "turn_id": f"{ep_id}_t{t_idx}",
                        "prompt_text": pt,
                        "image_sha256s": shas[:1],
                        "image_path": str(img_path),
                        "ref_output_token_ids": list(turn.get("output_token_ids") or []),
                        "ref_response_text": str(turn.get("response_text") or ""),
                    }
                )
                if len(turns_out) >= max_turns:
                    return turns_out
    return turns_out


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Generate on-policy W4A16 student rollouts for Stage 8 OPD-QAD")
    p.add_argument("--model-path", required=True, help="Exported W4A16 (or BF16) model directory")
    p.add_argument("--source-jsonl", required=True, help="Source uncontaminated episodes JSONL with prompt_text")
    p.add_argument("--images-dir", required=True, help="Directory holding <sha256>.png screenshots")
    p.add_argument("--out-jsonl", required=True, help="Output JSONL containing student on-policy turns")
    p.add_argument("--out-audit", required=True, help="Output JSON behavioral & throughput audit summary")
    p.add_argument("--max-turns", type=int, default=640)
    p.add_argument("--chunk-size", type=int, default=64)
    p.add_argument("--tp", type=int, default=4)
    p.add_argument("--mtp-tokens", type=int, default=3)
    p.add_argument("--temperature", type=float, default=0.6)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--max-tokens", type=int, default=1024)
    p.add_argument("--max-model-len", type=int, default=32768)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.88)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--think-end-token-id", type=int, default=248069)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    from vllm import LLM, SamplingParams

    src_turns = _load_source_turns(
        Path(args.source_jsonl),
        Path(args.images_dir),
        max_turns=int(args.max_turns),
    )
    if not src_turns:
        raise RuntimeError(f"No valid turns loaded from {args.source_jsonl}")
    print(f"[OPD-QAD Rollout] Loaded {len(src_turns)} uncontaminated turns from {args.source_jsonl}", flush=True)

    llm_kwargs: dict[str, Any] = {
        "model": str(args.model_path),
        "dtype": "auto",
        "trust_remote_code": True,
        "tensor_parallel_size": int(args.tp),
        "disable_custom_all_reduce": int(args.tp) > 1,
        "max_model_len": int(args.max_model_len),
        "gpu_memory_utilization": float(args.gpu_memory_utilization),
        "kv_cache_dtype": "auto",
        "engram_config": {"cpu_offload": True},
        "enable_prefix_caching": True,
        "limit_mm_per_prompt": {"image": 1, "video": 0},
    }
    if int(args.mtp_tokens) > 0:
        llm_kwargs["speculative_config"] = {
            "method": "mtp",
            "num_speculative_tokens": int(args.mtp_tokens),
            "index_share_for_mtp_iteration": True,
        }

    t_boot = time.monotonic()
    llm = LLM(**llm_kwargs)
    boot_s = round(time.monotonic() - t_boot, 2)
    print(f"[OPD-QAD Rollout] vLLM engine booted in {boot_s}s (tp={args.tp}, mtp={args.mtp_tokens})", flush=True)

    sp = SamplingParams(
        temperature=float(args.temperature),
        top_p=float(args.top_p),
        max_tokens=int(args.max_tokens),
        seed=int(args.seed),
        skip_special_tokens=False,
        spaces_between_special_tokens=False,
    )

    out_jsonl = Path(args.out_jsonl)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    out_audit = Path(args.out_audit)
    out_audit.parent.mkdir(parents=True, exist_ok=True)

    generated_rows: list[dict[str, Any]] = []
    t_gen0 = time.monotonic()
    total_out_tokens = 0
    loop_collapse_cnt = 0
    closed_think_cnt = 0
    valid_tool_call_cnt = 0
    think_tokens_list: list[int] = []
    repeat_frac_list: list[float] = []
    dom_stats: dict[str, dict[str, int]] = defaultdict(lambda: {"turns": 0, "valid_tool": 0, "loop_collapse": 0})

    for start in range(0, len(src_turns), int(args.chunk_size)):
        chunk = src_turns[start : start + int(args.chunk_size)]
        prompts_payload = []
        opened_imgs = []
        try:
            for item in chunk:
                img = Image.open(item["image_path"]).convert("RGB")
                opened_imgs.append(img)
                prompts_payload.append(
                    {
                        "prompt": item["prompt_text"],
                        "multi_modal_data": {"image": img},
                    }
                )
            outputs = llm.generate(prompts_payload, sp, use_tqdm=False)
        finally:
            for img in opened_imgs:
                img.close()

        for item, req_out in zip(chunk, outputs):
            comp = req_out.outputs[0]
            prompt_ids = [int(x) for x in req_out.prompt_token_ids]
            out_ids = [int(x) for x in comp.token_ids]
            if not out_ids:
                continue
            text = str(comp.text or "")
            fmt = _check_response_format(text)
            rep = compute_repetition_loop_metrics(
                out_ids,
                think_end_token_id=int(args.think_end_token_id),
            )
            total_out_tokens += len(out_ids)
            if rep["is_loop_collapse"]:
                loop_collapse_cnt += 1
            if fmt["has_close_think"]:
                closed_think_cnt += 1
            if fmt["has_valid_tool_call"]:
                valid_tool_call_cnt += 1
            think_tokens_list.append(int(rep["think_tokens"]))
            repeat_frac_list.append(float(rep["repeated_ngram_frac"]))
            ds = dom_stats[item["domain"]]
            ds["turns"] += 1
            if fmt["has_valid_tool_call"]:
                ds["valid_tool"] += 1
            if rep["is_loop_collapse"]:
                ds["loop_collapse"] += 1

            generated_rows.append(
                {
                    "episode_id": item["episode_id"],
                    "task_id": item["task_id"],
                    "domain": item["domain"],
                    "turn_id": item["turn_id"],
                    "turn_idx": item["turn_idx"],
                    "prompt_token_ids": prompt_ids,
                    "output_token_ids": out_ids,
                    "image_sha256s": item["image_sha256s"],
                    "response_text": text,
                    "finish_reason": str(comp.finish_reason or ""),
                    "has_close_think": fmt["has_close_think"],
                    "has_valid_tool_call": fmt["has_valid_tool_call"],
                    "is_loop_collapse": bool(rep["is_loop_collapse"]),
                }
            )
        elapsed = time.monotonic() - t_gen0
        print(
            f"[OPD-QAD Rollout] {len(generated_rows)}/{len(src_turns)} turns "
            f"({total_out_tokens} tok, {total_out_tokens / max(elapsed, 0.1):.1f} tok/s, "
            f"valid_tool={valid_tool_call_cnt}/{len(generated_rows)}, loops={loop_collapse_cnt})",
            flush=True,
        )

    gen_s = round(time.monotonic() - t_gen0, 2)
    with out_jsonl.open("w", encoding="utf-8") as fh:
        for row in generated_rows:
            fh.write(json.dumps(row) + "\n")

    n_gen = max(len(generated_rows), 1)
    audit = {
        "schema_version": 1,
        "model_path": str(args.model_path),
        "source_jsonl": str(args.source_jsonl),
        "out_jsonl": str(out_jsonl),
        "tp": int(args.tp),
        "mtp_tokens": int(args.mtp_tokens),
        "temperature": float(args.temperature),
        "top_p": float(args.top_p),
        "max_tokens": int(args.max_tokens),
        "boot_seconds": boot_s,
        "gen_seconds": gen_s,
        "num_turns_generated": len(generated_rows),
        "total_output_tokens": total_out_tokens,
        "mean_output_tokens": round(total_out_tokens / n_gen, 2),
        "aggregate_tok_per_s": round(total_out_tokens / max(gen_s, 0.1), 2),
        "closed_think_count": closed_think_cnt,
        "closed_think_rate_pct": round(100.0 * closed_think_cnt / n_gen, 2),
        "valid_tool_call_count": valid_tool_call_cnt,
        "valid_tool_call_rate_pct": round(100.0 * valid_tool_call_cnt / n_gen, 2),
        "loop_collapse_count": loop_collapse_cnt,
        "loop_collapse_rate_pct": round(100.0 * loop_collapse_cnt / n_gen, 2),
        "mean_think_tokens": round(sum(think_tokens_list) / n_gen, 2),
        "mean_repeated_ngram_frac": round(sum(repeat_frac_list) / n_gen, 5),
        "per_domain": {k: dict(v) for k, v in sorted(dom_stats.items())},
    }
    out_audit.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(audit, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
