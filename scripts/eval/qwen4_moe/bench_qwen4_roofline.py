#!/usr/bin/env python3
"""R4-R5 Offline 5-Config MoE Roofline, MTP Batch-Scaling, Logprob Parity,
and `--enable-lora` Smoke Benchmark Suite for Qwen/Qwen4-35B-A3B on 4x A100-80GB.

Executes inside `docker.io/vllm/vllm-openai:qwen4` with zero external pip dependencies
beyond stdlib + packages pre-installed in the vLLM container (`httpx` / `aiohttp`, `PIL`).

Matrix:
  C1: BF16 DP=2 x TP=2          (GPUs 0,1 + 2,3; MTP=off)
  C2: BF16 DP=1 x TP=4          (GPUs 0,1,2,3; EP=off, MTP=off)
  C3: BF16 DP=1 x TP=4 + EP=4   (GPUs 0,1,2,3; --enable-expert-parallel, MTP=off)
  C4: FP8  DP=4 x TP=1          (GPUs 0, 1, 2, 3; MTP=off)
  C5: FP8  DP=1 x TP=4 + EP=4   (GPUs 0,1,2,3; --enable-expert-parallel, MTP=off)
  M1: Winning BF16 topology (C1-C3 by B=32 node tok/s) + MTP k=3
  M2: Winning FP8  topology (C4-C5 by B=32 node tok/s) + MTP k=3
  R5: Exact teacher-forced `prompt_logprobs` parity (vLLM BF16 vs vLLM FP8, plus optional
      PyTorch transformers BF16 reference when transformers >= 5.26) + `--enable-lora` smoke.
"""
from __future__ import annotations

import argparse
import asyncio
import base64
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import signal
import statistics
import subprocess
import sys
import time
from typing import Any


# ---------------------------------------------------------------------------
# Constants & Matrix Configuration
# ---------------------------------------------------------------------------

MTP_SPECULATIVE_CONFIG = {
    "method": "mtp",
    "num_speculative_tokens": 3,
    "index_share_for_mtp_iteration": True,
}

DEFAULT_BATCH_SIZES = [1, 8, 32, 64]
DEFAULT_BASE_PORT = 18400
STOP_TOKEN_IDS = {248046, 248044, 151645, 151643}


@dataclass(frozen=True)
class RooflineConfig:
    config_id: str
    label: str
    precision: str  # "bf16" or "fp8"
    dp: int
    tp: int
    ep: bool = False
    mtp: bool = False
    num_speculative_tokens: int = 3
    enable_lora: bool = False
    max_lora_rank: int = 64
    max_loras: int = 2
    base_config_id: str | None = None

    def logical_gpu_groups(self) -> list[list[int]]:
        groups: list[list[int]] = []
        for rep in range(self.dp):
            start = rep * self.tp
            groups.append(list(range(start, start + self.tp)))
        return groups

    def to_dict(self) -> dict[str, Any]:
        return {
            "config_id": self.config_id,
            "label": self.label,
            "precision": self.precision,
            "dp": self.dp,
            "tp": self.tp,
            "ep": self.ep,
            "mtp": self.mtp,
            "num_speculative_tokens": self.num_speculative_tokens if self.mtp else 0,
            "enable_lora": self.enable_lora,
            "base_config_id": self.base_config_id,
        }


BASE_CONFIGS: dict[str, RooflineConfig] = {
    "C1": RooflineConfig("C1", "BF16 DP=2 x TP=2", "bf16", dp=2, tp=2, ep=False, mtp=False),
    "C2": RooflineConfig("C2", "BF16 DP=1 x TP=4", "bf16", dp=1, tp=4, ep=False, mtp=False),
    "C3": RooflineConfig("C3", "BF16 DP=1 x TP=4 + EP=4", "bf16", dp=1, tp=4, ep=True, mtp=False),
    "C4": RooflineConfig("C4", "FP8 DP=4 x TP=1", "fp8", dp=4, tp=1, ep=False, mtp=False),
    "C5": RooflineConfig("C5", "FP8 DP=1 x TP=4 + EP=4", "fp8", dp=1, tp=4, ep=True, mtp=False),
}


def make_mtp_config(mtp_id: str, base_cfg: RooflineConfig, num_speculative_tokens: int = 3) -> RooflineConfig:
    return RooflineConfig(
        config_id=mtp_id,
        label=f"{base_cfg.label} + MTP k={num_speculative_tokens}",
        precision=base_cfg.precision,
        dp=base_cfg.dp,
        tp=base_cfg.tp,
        ep=base_cfg.ep,
        mtp=True,
        num_speculative_tokens=num_speculative_tokens,
        base_config_id=base_cfg.config_id,
    )


def make_lora_smoke_config(base_cfg: RooflineConfig, max_lora_rank: int = 64, max_loras: int = 2) -> RooflineConfig:
    return RooflineConfig(
        config_id="R5_LORA",
        label=f"{base_cfg.label} + S-LoRA (r={max_lora_rank}, max={max_loras})",
        precision=base_cfg.precision,
        dp=base_cfg.dp,
        tp=base_cfg.tp,
        ep=base_cfg.ep,
        mtp=False,
        enable_lora=True,
        max_lora_rank=max_lora_rank,
        max_loras=max_loras,
        base_config_id=base_cfg.config_id,
    )


# ---------------------------------------------------------------------------
# Pure-Python Math, Parsing & Conversion Helpers (Unit-Testable on CPU)
# ---------------------------------------------------------------------------

def percentile(values: list[float], pct: float) -> float | None:
    """Linear-interpolated percentile (0..100) matching numpy's default method."""
    if not values:
        return None
    s = sorted(float(v) for v in values)
    if len(s) == 1:
        return s[0]
    pos = (max(0.0, min(100.0, pct)) / 100.0) * (len(s) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return s[lo]
    frac = pos - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


def summarize_distribution(values: list[float], digits: int = 3) -> dict[str, float | int | None]:
    if not values:
        return {"count": 0, "mean": None, "p50": None, "p95": None, "p99": None, "min": None, "max": None}
    return {
        "count": len(values),
        "mean": round(sum(values) / len(values), digits),
        "p50": round(percentile(values, 50.0) or 0.0, digits),
        "p95": round(percentile(values, 95.0) or 0.0, digits),
        "p99": round(percentile(values, 99.0) or 0.0, digits),
        "min": round(min(values), digits),
        "max": round(max(values), digits),
    }


def parse_semver_tuple(version_str: str) -> tuple[int, ...]:
    nums = re.findall(r"\d+", version_str or "")
    return tuple(int(x) for x in nums[:3]) if nums else (0, 0, 0)


def map_gpu_groups(logical_groups: list[list[int]], available_gpus: list[str] | None = None) -> list[str]:
    """Map logical GPU indices [0..3] onto physical/visible GPU IDs."""
    phys = available_gpus if available_gpus else [str(i) for i in range(max((max(g) for g in logical_groups), default=0) + 1)]
    mapped: list[str] = []
    for grp in logical_groups:
        ids = [phys[idx] if idx < len(phys) else str(idx) for idx in grp]
        mapped.append(",".join(ids))
    return mapped


def build_replica_env(
    base_env: dict[str, str],
    gpu_ids_csv: str,
    cache_dir: Path,
) -> dict[str, str]:
    """Build isolated per-replica `/tmp` JIT cache environment for Perlmutter."""
    env = dict(base_env)
    env["CUDA_VISIBLE_DEVICES"] = gpu_ids_csv
    env["HOME"] = str(cache_dir)
    env["XDG_CACHE_HOME"] = str(cache_dir / "xdg")
    env["VLLM_CACHE_ROOT"] = str(cache_dir / "vllm")
    env["TRITON_CACHE_DIR"] = str(cache_dir / "triton")
    env["FLASHINFER_WORKSPACE_BASE"] = str(cache_dir / "flashinfer")
    env["TORCHINDUCTOR_CACHE_DIR"] = str(cache_dir / "inductor")
    env["TMPDIR"] = str(cache_dir / "tmp")
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    env["VLLM_NO_USAGE_STATS"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    return env


def detect_supported_vllm_flags(python_exe: str) -> set[str]:
    """Probe `vllm.entrypoints.openai.api_server --help` once to detect optional CLI flags."""
    try:
        out = subprocess.check_output(
            [python_exe, "-m", "vllm.entrypoints.openai.api_server", "--help"],
            text=True,
            stderr=subprocess.STDOUT,
            timeout=30.0,
        )
        return set(re.findall(r"--[a-zA-Z0-9][a-zA-Z0-9_-]*", out))
    except Exception:
        return set()


def build_vllm_server_cmd(
    python_exe: str,
    model_path: str,
    served_name: str,
    port: int,
    cfg: RooflineConfig,
    max_model_len: int = 32768,
    gpu_memory_utilization: float = 0.90,
    max_num_seqs: int = 128,
    limit_mm_image: int = 4,
    moe_backend: str = "",
    disable_custom_all_reduce: bool = False,
    enforce_eager: bool = False,
    enable_kernel_config_no_flashinfer_autotune: bool = False,
) -> list[str]:
    """Construct `vllm.entrypoints.openai.api_server` argv enforcing all A100 sm_80 invariants."""
    cmd = [
        python_exe,
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",
        model_path,
        "--served-model-name",
        served_name,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--tensor-parallel-size",
        str(cfg.tp),
        "--trust-remote-code",
        "--enable-prefix-caching",
        "--kv-cache-dtype",
        "auto",
        "--engram-config",
        json.dumps({"cpu_offload": True}, separators=(",", ":")),
        "--max-model-len",
        str(max_model_len),
        "--gpu-memory-utilization",
        str(gpu_memory_utilization),
        "--max-num-seqs",
        str(max_num_seqs),
        "--limit-mm-per-prompt",
        json.dumps({"image": int(limit_mm_image), "video": 0}),
    ]
    if enable_kernel_config_no_flashinfer_autotune:
        cmd.extend([
            "--kernel-config",
            json.dumps({"enable_flashinfer_autotune": False}, separators=(",", ":")),
        ])
    if cfg.ep:
        cmd.append("--enable-expert-parallel")
    if moe_backend and moe_backend != "auto":
        cmd.extend(["--moe-backend", moe_backend])
    if cfg.mtp:
        spec_cfg = {
            "method": "mtp",
            "num_speculative_tokens": int(cfg.num_speculative_tokens),
            "index_share_for_mtp_iteration": True,
        }
        cmd.extend(["--speculative-config", json.dumps(spec_cfg, separators=(",", ":"))])
    if cfg.enable_lora:
        cmd.extend([
            "--enable-lora",
            "--max-lora-rank",
            str(cfg.max_lora_rank),
            "--max-loras",
            str(cfg.max_loras),
        ])
    if disable_custom_all_reduce and cfg.tp > 1:
        cmd.append("--disable-custom-all-reduce")
    if enforce_eager:
        cmd.append("--enforce-eager")
    return cmd


def build_sglang_server_cmd(
    python_exe: str,
    serve_script: str,
    model_path: str,
    served_name: str,
    port: int,
    cfg: RooflineConfig,
    max_model_len: int = 32768,
    gpu_memory_utilization: float = 0.90,
    max_num_seqs: int = 128,
    limit_mm_image: int = 4,
    moe_backend: str = "",
    disable_custom_all_reduce: bool = False,
    enforce_eager: bool = False,
) -> list[str]:
    """Construct `serve_qwen4_vllm.py` argv enforcing exact raw prompts + Qwen4 A100 sm_80 invariants."""
    cmd = [
        python_exe,
        serve_script,
        "--model",
        model_path,
        "--served-name",
        served_name,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--tp",
        str(cfg.tp),
        "--kv-cache-dtype",
        "auto",
        "--max-model-len",
        str(max_model_len),
        "--gpu-memory-utilization",
        str(gpu_memory_utilization),
        "--max-num-seqs",
        str(max_num_seqs),
        "--limit-mm-image",
        str(int(limit_mm_image)),
        "--enable-prefix-caching",
        "--engram-cpu-offload",
        "--reasoning-effort",
        "none",
    ]
    if cfg.ep:
        cmd.append("--enable-expert-parallel")
    if moe_backend and moe_backend != "auto":
        cmd.extend(["--moe-backend", moe_backend])
    if cfg.mtp:
        cmd.extend(["--mtp-tokens", str(int(cfg.num_speculative_tokens))])
    if cfg.enable_lora:
        cmd.extend([
            "--enable-lora",
            "--max-lora-rank",
            str(cfg.max_lora_rank),
            "--max-loras",
            str(cfg.max_loras),
        ])
    if disable_custom_all_reduce and cfg.tp > 1:
        cmd.append("--disable-custom-all-reduce")
    if enforce_eager:
        cmd.append("--enforce-eager")
    return cmd


def _best_shift_alignment(
    cand_ids: list[int],
    ref_ids: list[int],
    max_shift: int = 8,
) -> tuple[int, float]:
    """Find integer shift offset in `[-max_shift, +max_shift]` maximizing token-ID match rate."""
    if not cand_ids or not ref_ids:
        return 0, 0.0
    best_off = 0
    best_rate = -1.0
    n_cand = len(cand_ids)
    n_ref = len(ref_ids)
    for off in range(-max_shift, max_shift + 1):
        # Compare cand_ids[i + off] vs ref_ids[i]
        start = max(0, -off)
        end = min(n_ref, n_cand - off)
        span = end - start
        if span <= 0:
            continue
        matches = sum(1 for i in range(start, end) if cand_ids[i + off] == ref_ids[i])
        rate = matches / span
        if rate > best_rate or (rate == best_rate and abs(off) < abs(best_off)):
            best_rate = rate
            best_off = off
    return best_off, round(max(0.0, best_rate), 6)


def extract_sglang_tail_logprobs(
    tail_token_ids: list[int],
    tail_logprobs: list[float | None],
    output_token_ids: list[int] | None = None,
    fallback_resp_len: int | None = None,
    *,
    return_diagnostics: bool = False,
) -> tuple[list[int], list[float]] | tuple[list[int], list[float], dict[str, Any]]:
    """Align `(tail_token_ids, tail_logprobs)` from `/prompt_logprobs` to exact response tokens.

    Pass `return_diagnostics=True` to also receive alignment & `token_id_match_rate` diagnostics
    so silent tokenization-shift misalignment cannot go unnoticed.
    """
    pairs = [
        (int(tid), float(lp))
        for tid, lp in zip(tail_token_ids or [], tail_logprobs or [])
        if tid is not None and lp is not None
    ]
    if not pairs:
        diag: dict[str, Any] = {
            "alignment_mode": "empty",
            "exact_suffix_matched": False,
            "token_id_match_rate": 0.0 if output_token_ids else None,
            "matched_tokens": 0,
            "compared_tokens": len(output_token_ids) if output_token_ids else 0,
            "expected_len": len(output_token_ids) if output_token_ids else None,
            "returned_len": 0,
            "best_shift_offset": None,
            "best_shift_match_rate": None,
        }
        return ([], [], diag) if return_diagnostics else ([], [])
    all_ids = [p[0] for p in pairs]
    all_lps = [p[1] for p in pairs]

    if output_token_ids:
        candidates: list[tuple[str, list[int]]] = [("exact_suffix", list(output_token_ids))]
        if output_token_ids[-1] in STOP_TOKEN_IDS and len(output_token_ids) > 1:
            candidates.append(("exact_suffix_no_eos", list(output_token_ids[:-1])))
        for mode_name, cand in candidates:
            n = len(cand)
            if n <= len(all_ids) and all_ids[-n:] == cand:
                diag = {
                    "alignment_mode": mode_name,
                    "exact_suffix_matched": True,
                    "token_id_match_rate": 1.0,
                    "matched_tokens": n,
                    "compared_tokens": n,
                    "expected_len": len(output_token_ids),
                    "returned_len": n,
                    "best_shift_offset": 0,
                    "best_shift_match_rate": 1.0,
                }
                return (all_ids[-n:], all_lps[-n:], diag) if return_diagnostics else (all_ids[-n:], all_lps[-n:])

    resp_len = len(output_token_ids) if output_token_ids else (fallback_resp_len or len(all_lps))
    resp_len = max(1, min(resp_len, len(all_lps)))
    sel_ids = all_ids[-resp_len:]
    sel_lps = all_lps[-resp_len:]

    if output_token_ids:
        n_cmp = min(len(sel_ids), len(output_token_ids))
        ref_slice = output_token_ids[-n_cmp:]
        cand_slice = sel_ids[-n_cmp:]
        matched = sum(1 for a, b in zip(cand_slice, ref_slice) if a == b)
        match_rate: float | None = round(matched / n_cmp, 6) if n_cmp > 0 else 0.0
        best_off, best_shift_rate = _best_shift_alignment(cand_slice, ref_slice)
    else:
        n_cmp = 0
        matched = 0
        match_rate = None
        best_off = None
        best_shift_rate = None

    diag = {
        "alignment_mode": "tail_fallback",
        "exact_suffix_matched": False,
        "token_id_match_rate": match_rate,
        "matched_tokens": matched,
        "compared_tokens": n_cmp,
        "expected_len": len(output_token_ids) if output_token_ids else None,
        "returned_len": len(sel_ids),
        "best_shift_offset": best_off,
        "best_shift_match_rate": best_shift_rate,
    }
    return (sel_ids, sel_lps, diag) if return_diagnostics else (sel_ids, sel_lps)


_CHATML_BLOCK_RE = re.compile(
    r"<\|im_start\|>(system|user|assistant|tool)[ \t]*\n(.*?)(?=<\|im_end\|>|<\|im_start\|>|\Z)",
    re.DOTALL,
)
_IMG_PLACEHOLDER_RE = re.compile(
    r"<\|vision_start\|>(?:<\|image_pad\|>)+<\|vision_end\|>|<\|image_pad\|>|<image>"
)


def _attach_images_to_content(text: str, image_urls: list[str], img_cursor: list[int]) -> str | list[dict[str, Any]]:
    matches = list(_IMG_PLACEHOLDER_RE.finditer(text))
    if not matches:
        return text
    parts: list[dict[str, Any]] = []
    last = 0
    for m in matches:
        before = text[last : m.start()]
        if before:
            parts.append({"type": "text", "text": before})
        if img_cursor[0] < len(image_urls):
            parts.append({"type": "image_url", "image_url": {"url": image_urls[img_cursor[0]]}})
            img_cursor[0] += 1
        last = m.end()
    after = text[last:]
    if after:
        parts.append({"type": "text", "text": after})
    return parts if parts else text


def _materialize_existing_messages(raw_messages: list[dict[str, Any]], image_urls: list[str]) -> list[dict[str, Any]]:
    """Replace placeholder image items in pre-structured `messages` with data URLs."""
    img_cursor = 0
    out: list[dict[str, Any]] = []
    for msg in raw_messages:
        role = msg.get("role", "user")
        content = msg.get("content", "")
        if isinstance(content, list):
            new_parts: list[dict[str, Any]] = []
            for part in content:
                if not isinstance(part, dict):
                    new_parts.append({"type": "text", "text": str(part)})
                    continue
                ptype = part.get("type")
                if ptype in ("image", "image_url"):
                    url = None
                    if ptype == "image_url" and isinstance(part.get("image_url"), dict):
                        url = part["image_url"].get("url")
                    if not url or not str(url).startswith("data:"):
                        if img_cursor < len(image_urls):
                            url = image_urls[img_cursor]
                            img_cursor += 1
                    if url:
                        new_parts.append({"type": "image_url", "image_url": {"url": url}})
                else:
                    new_parts.append(part)
            out.append({"role": role, "content": new_parts})
        else:
            out.append({"role": role, "content": str(content)})
    # Attach any leftover images to the last user message
    if img_cursor < len(image_urls) and out:
        for msg in reversed(out):
            if msg["role"] == "user":
                remaining = [{"type": "image_url", "image_url": {"url": u}} for u in image_urls[img_cursor:]]
                if isinstance(msg["content"], list):
                    msg["content"] = remaining + msg["content"]
                else:
                    msg["content"] = remaining + [{"type": "text", "text": msg["content"]}]
                break
    return out


def turn_to_chat_messages(
    turn: dict[str, Any],
    image_urls: list[str],
    append_assistant_response: str | None = None,
) -> list[dict[str, Any]]:
    """Convert a fixture turn (`prompt_text` + `image_paths`) into OpenAI `/v1/chat/completions` messages."""
    raw_msgs = turn.get("messages")
    assistant_gen_prefix = ""
    if isinstance(raw_msgs, list) and raw_msgs:
        messages = _materialize_existing_messages(raw_msgs, image_urls)
    else:
        prompt_text = str(turn.get("prompt_text") or "")
        blocks = list(_CHATML_BLOCK_RE.finditer(prompt_text))
        messages = []
        img_cursor = [0]
        if blocks:
            for idx, m in enumerate(blocks):
                role = m.group(1)
                body = m.group(2)
                is_last = idx == len(blocks) - 1
                # Strip trailing empty / `<think>` generation prompt block
                if is_last and role == "assistant" and body.strip() in ("", "<think>"):
                    assistant_gen_prefix = body
                    continue
                if role == "tool":
                    role = "user"
                content = _attach_images_to_content(body, image_urls, img_cursor)
                messages.append({"role": role, "content": content})

            # If any images were not matched by explicit placeholders, prepend them to the last user turn
            if img_cursor[0] < len(image_urls):
                extra = [{"type": "image_url", "image_url": {"url": u}} for u in image_urls[img_cursor[0] :]]
                attached = False
                for msg in reversed(messages):
                    if msg["role"] == "user":
                        if isinstance(msg["content"], list):
                            msg["content"] = extra + msg["content"]
                        else:
                            msg["content"] = extra + [{"type": "text", "text": msg["content"]}]
                        attached = True
                        break
                if not attached:
                    messages.append({"role": "user", "content": extra})
        else:
            parts: list[dict[str, Any]] = [
                {"type": "image_url", "image_url": {"url": u}} for u in image_urls
            ]
            if prompt_text:
                parts.append({"type": "text", "text": prompt_text})
            messages = [{"role": "user", "content": parts if image_urls else prompt_text}]

    if append_assistant_response is not None:
        resp_content = append_assistant_response
        if (
            assistant_gen_prefix.strip() == "<think>"
            and not resp_content.lstrip().startswith("<think>")
        ):
            resp_content = assistant_gen_prefix + resp_content
        messages = list(messages) + [{"role": "assistant", "content": resp_content}]
    return messages


def extract_actual_prompt_token_logprob(
    entry: dict[str, Any] | None,
    expected_token_id: int | None = None,
) -> tuple[int | None, float | None]:
    """Extract `(actual_token_id, logprob)` from a single vLLM `prompt_logprobs` position dict.

    With `prompt_logprobs=1`, vLLM returns:
      - 1 key `{actual_tid: {rank: 1, logprob: lp}}` when the prompt token is rank 1;
      - 2 keys `{top1_tid: {rank: 1, ...}, actual_tid: {rank: r > 1, logprob: lp}}` otherwise.
    """
    if not entry or not isinstance(entry, dict):
        return None, None

    if expected_token_id is not None:
        hit = entry.get(str(expected_token_id))
        if hit is None:
            hit = entry.get(expected_token_id)  # type: ignore[arg-type]
        if isinstance(hit, dict) and "logprob" in hit:
            return int(expected_token_id), float(hit["logprob"])

    parsed: list[tuple[int, int, float]] = []
    for k, v in entry.items():
        if not isinstance(v, dict) or "logprob" not in v:
            continue
        try:
            tid = int(k)
        except (TypeError, ValueError):
            tid = -1
        rank = int(v["rank"]) if v.get("rank") is not None else 0
        parsed.append((rank, tid, float(v["logprob"])))

    if not parsed:
        return None, None
    if len(parsed) == 1:
        _, tid, lp = parsed[0]
        return tid, lp

    # For prompt_logprobs=k (with k=1), the actual prompt token when not rank-1 has the highest rank (> k).
    parsed.sort(key=lambda item: (item[0], item[1]))
    _, tid, lp = parsed[-1]
    return tid, lp


def extract_response_prompt_logprobs(
    prompt_logprobs: list[dict[str, Any] | None],
    output_token_ids: list[int] | None = None,
    prefix_len: int | None = None,
    fallback_resp_len: int | None = None,
) -> tuple[list[int], list[float]]:
    """Extract aligned `(token_ids, logprobs)` for the teacher-forced response tail."""
    if not prompt_logprobs:
        return [], []

    # Step 1: Extract every non-null position from the prompt_logprobs sequence
    extracted: list[tuple[int, float]] = []
    for entry in prompt_logprobs:
        if entry is None:
            continue
        tid, lp = extract_actual_prompt_token_logprob(entry)
        if tid is not None and lp is not None:
            extracted.append((tid, lp))

    if not extracted:
        return [], []

    all_ids = [x[0] for x in extracted]
    all_lps = [x[1] for x in extracted]

    # Step 2: Exact suffix match against recorded output_token_ids (with or without trailing stop token)
    if output_token_ids:
        candidates = [list(output_token_ids)]
        if output_token_ids[-1] in STOP_TOKEN_IDS and len(output_token_ids) > 1:
            candidates.append(list(output_token_ids[:-1]))
        for cand in candidates:
            n = len(cand)
            if n <= len(all_ids) and all_ids[-n:] == cand:
                # Re-extract using exact expected_token_id to handle any prompt_logprobs > 1 case
                non_null_entries = [e for e in prompt_logprobs if e is not None][-n:]
                exact_ids: list[int] = []
                exact_lps: list[float] = []
                for expected_tid, entry in zip(cand, non_null_entries):
                    tid, lp = extract_actual_prompt_token_logprob(entry, expected_token_id=expected_tid)
                    if tid is not None and lp is not None:
                        exact_ids.append(tid)
                        exact_lps.append(lp)
                if len(exact_lps) == n:
                    return exact_ids, exact_lps

    # Step 3: Exact prefix-length subtraction (from prefix_len measured on same server)
    if prefix_len is not None and 0 < prefix_len < len(prompt_logprobs):
        tail_entries = [e for e in prompt_logprobs[prefix_len:] if e is not None]
        tail_ids: list[int] = []
        tail_lps: list[float] = []
        for entry in tail_entries:
            tid, lp = extract_actual_prompt_token_logprob(entry)
            if tid is not None and lp is not None:
                tail_ids.append(tid)
                tail_lps.append(lp)
        if tail_lps:
            return tail_ids, tail_lps

    # Step 4: Tail length fallback
    resp_len = len(output_token_ids) if output_token_ids else (fallback_resp_len or len(all_lps))
    resp_len = max(1, min(resp_len, len(all_lps)))
    return all_ids[-resp_len:], all_lps[-resp_len:]


# ---------------------------------------------------------------------------
# Prometheus `/metrics` Parser & Multi-Replica Delta Aggregator
# ---------------------------------------------------------------------------

_PROM_LINE_RE = re.compile(
    r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{([^}]*)\})?\s+([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?|[+-]?Inf|NaN)(?:\s+\d+)?$"
)
_PROM_LABEL_RE = re.compile(r'([a-zA-Z_][a-zA-Z0-9_]*)="((?:\\.|[^"\\])*)"')


def parse_prometheus_metrics(text: str) -> dict[str, list[tuple[dict[str, str], float]]]:
    """Parse Prometheus exposition text into `{metric_name: [(labels_dict, value), ...]}`."""
    parsed: dict[str, list[tuple[dict[str, str], float]]] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        m = _PROM_LINE_RE.match(line)
        if not m:
            continue
        name, label_str, val_str = m.group(1), m.group(2), m.group(3)
        try:
            val = float(val_str)
        except ValueError:
            continue
        if math.isnan(val) or math.isinf(val):
            continue
        labels: dict[str, str] = {}
        if label_str:
            for lm in _PROM_LABEL_RE.finditer(label_str):
                labels[lm.group(1)] = lm.group(2)
        parsed.setdefault(name, []).append((labels, val))
    return parsed


def _sum_metric(parsed: dict[str, list[tuple[dict[str, str], float]]], names: tuple[str, ...]) -> float | None:
    for name in names:
        if name in parsed and parsed[name]:
            return sum(v for _, v in parsed[name])
    return None


def _gauge_values(parsed: dict[str, list[tuple[dict[str, str], float]]], names: tuple[str, ...]) -> list[float]:
    for name in names:
        if name in parsed and parsed[name]:
            return [v for _, v in parsed[name]]
    return []


def _per_pos_sum(parsed: dict[str, list[tuple[dict[str, str], float]]], names: tuple[str, ...]) -> dict[str, float]:
    out: dict[str, float] = {}
    for name in names:
        if name in parsed and parsed[name]:
            for labels, v in parsed[name]:
                pos = labels.get("position") or labels.get("pos") or "0"
                out[pos] = out.get(pos, 0.0) + v
            break
    return out


def compute_prometheus_delta(
    pre_replicas: list[dict[str, list[tuple[dict[str, str], float]]]],
    post_replicas: list[dict[str, list[tuple[dict[str, str], float]]]],
    during_kv_samples: list[float] | None = None,
    num_speculative_tokens: int = 3,
) -> dict[str, Any]:
    """Compute multi-replica Prometheus counter deltas, KV cache usage, prefix hit rate, and MTP tau."""
    kv_names = ("vllm:kv_cache_usage_perc", "vllm:gpu_cache_usage_perc")
    hits_names = (
        "vllm:prefix_cache_hits_total",
        "vllm:prefix_cache_hits",
        "vllm:gpu_prefix_cache_hits_total",
        "vllm:gpu_prefix_cache_hits",
    )
    queries_names = (
        "vllm:prefix_cache_queries_total",
        "vllm:prefix_cache_queries",
        "vllm:gpu_prefix_cache_queries_total",
        "vllm:gpu_prefix_cache_queries",
    )
    accepted_names = (
        "vllm:spec_decode_num_accepted_tokens_total",
        "vllm:spec_decode_num_accepted_tokens",
    )
    draft_tok_names = (
        "vllm:spec_decode_num_draft_tokens_total",
        "vllm:spec_decode_num_draft_tokens",
    )
    drafts_names = (
        "vllm:spec_decode_num_drafts_total",
        "vllm:spec_decode_num_drafts",
    )
    per_pos_names = (
        "vllm:spec_decode_num_accepted_tokens_per_pos_total",
        "vllm:spec_decode_num_accepted_tokens_per_pos",
    )
    prompt_tok_names = ("vllm:prompt_tokens_total", "vllm:prompt_tokens")
    gen_tok_names = ("vllm:generation_tokens_total", "vllm:generation_tokens")

    def _delta_across_replicas(names: tuple[str, ...]) -> float | None:
        saw_any = False
        total = 0.0
        for pre, post in zip(pre_replicas, post_replicas):
            v_post = _sum_metric(post, names)
            if v_post is None:
                continue
            saw_any = True
            v_pre = _sum_metric(pre, names) or 0.0
            total += max(0.0, v_post - v_pre)
        return total if saw_any else None

    # KV cache usage gauges (convert 0..1 fraction to 0..100%)
    post_kv_raw: list[float] = []
    for post in post_replicas:
        post_kv_raw.extend(_gauge_values(post, kv_names))
    all_kv_raw = list(during_kv_samples or []) + post_kv_raw
    to_pct = lambda x: round(x * 100.0 if x <= 1.0 else x, 3)
    kv_post_pct = round(sum(to_pct(x) for x in post_kv_raw) / len(post_kv_raw), 3) if post_kv_raw else None
    kv_peak_pct = max((to_pct(x) for x in all_kv_raw), default=None)

    hits_delta = _delta_across_replicas(hits_names)
    queries_delta = _delta_across_replicas(queries_names)
    prefix_hit_rate = (
        round(hits_delta / queries_delta, 4)
        if (hits_delta is not None and queries_delta is not None and queries_delta > 0)
        else None
    )

    accepted_delta = _delta_across_replicas(accepted_names)
    draft_tokens_delta = _delta_across_replicas(draft_tok_names)
    drafts_delta = _delta_across_replicas(drafts_names)

    mtp_accept_rate: float | None = None
    mtp_tau: float | None = None
    if accepted_delta is not None and draft_tokens_delta is not None and draft_tokens_delta > 0:
        mtp_accept_rate = round(accepted_delta / draft_tokens_delta, 4)
    if accepted_delta is not None:
        if drafts_delta is not None and drafts_delta > 0:
            mtp_tau = round(1.0 + accepted_delta / drafts_delta, 4)
        elif draft_tokens_delta is not None and draft_tokens_delta > 0 and num_speculative_tokens > 0:
            mtp_tau = round(1.0 + num_speculative_tokens * (accepted_delta / draft_tokens_delta), 4)

    # Per-position acceptance rate
    per_pos_rates: dict[str, float] = {}
    pos_deltas: dict[str, float] = {}
    for pre, post in zip(pre_replicas, post_replicas):
        p_post = _per_pos_sum(post, per_pos_names)
        p_pre = _per_pos_sum(pre, per_pos_names)
        for pos, val in p_post.items():
            pos_deltas[pos] = pos_deltas.get(pos, 0.0) + max(0.0, val - p_pre.get(pos, 0.0))
    denom = drafts_delta if (drafts_delta and drafts_delta > 0) else (
        (draft_tokens_delta / num_speculative_tokens)
        if (draft_tokens_delta and draft_tokens_delta > 0 and num_speculative_tokens > 0)
        else 0.0
    )
    if pos_deltas and denom > 0:
        for pos in sorted(pos_deltas.keys(), key=lambda x: int(x) if x.isdigit() else 999):
            per_pos_rates[pos] = round(pos_deltas[pos] / denom, 4)

    return {
        "kv_cache_usage_pct_post": kv_post_pct,
        "kv_cache_usage_pct_peak": kv_peak_pct,
        "prefix_cache_hits_delta": round(hits_delta, 1) if hits_delta is not None else None,
        "prefix_cache_queries_delta": round(queries_delta, 1) if queries_delta is not None else None,
        "prefix_cache_hit_rate": prefix_hit_rate,
        "spec_decode_num_drafts_delta": round(drafts_delta, 1) if drafts_delta is not None else None,
        "spec_decode_num_draft_tokens_delta": round(draft_tokens_delta, 1) if draft_tokens_delta is not None else None,
        "spec_decode_num_accepted_tokens_delta": round(accepted_delta, 1) if accepted_delta is not None else None,
        "mtp_acceptance_rate": mtp_accept_rate,
        "mtp_mean_acceptance_length_tau": mtp_tau,
        "mtp_per_pos_acceptance_rate": per_pos_rates,
        "prompt_tokens_delta": _delta_across_replicas(prompt_tok_names),
        "generation_tokens_delta": _delta_across_replicas(gen_tok_names),
    }


# ---------------------------------------------------------------------------
# Streaming Request Metrics & Sweep Aggregation
# ---------------------------------------------------------------------------

@dataclass
class StreamRequestResult:
    request_idx: int
    turn_id: str
    bucket: str
    replica_url: str
    ok: bool
    t_start: float
    t_first_token: float | None
    t_end: float
    prompt_tokens: int
    completion_tokens: int
    stream_chunks: int = 0
    finish_reason: str | None = None
    text_preview: str = ""
    error: str | None = None

    @property
    def ttft_ms(self) -> float | None:
        if not self.ok or self.t_first_token is None:
            return None
        return max(0.0, (self.t_first_token - self.t_start) * 1000.0)

    @property
    def tpot_ms(self) -> float | None:
        if not self.ok or self.t_first_token is None or self.completion_tokens <= 1:
            return None
        decode_s = max(0.0, self.t_end - self.t_first_token)
        return (decode_s / (self.completion_tokens - 1)) * 1000.0

    @property
    def e2e_s(self) -> float | None:
        if not self.ok:
            return None
        return max(0.0, self.t_end - self.t_start)


def parse_sse_chunk_payload(line: str) -> dict[str, Any] | None:
    """Parse one `data: ...` SSE line from OpenAI streaming `/v1/chat/completions`."""
    s = line.strip()
    if not s or s.startswith(":"):
        return None
    if s.startswith("data:"):
        s = s[5:].strip()
    if not s or s == "[DONE]":
        return None
    try:
        obj = json.loads(s)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        return None


def chunk_has_output_delta(chunk: dict[str, Any]) -> tuple[bool, str, str | None]:
    """Return `(has_delta, text_piece, finish_reason)` for an OpenAI SSE chunk."""
    choices = chunk.get("choices")
    if not isinstance(choices, list) or not choices:
        return False, "", None
    c0 = choices[0] if isinstance(choices[0], dict) else {}
    finish_reason = c0.get("finish_reason")
    delta = c0.get("delta")
    if not isinstance(delta, dict):
        # Support /v1/completions style fallback (`text`)
        txt = c0.get("text")
        if isinstance(txt, str) and txt:
            return True, txt, finish_reason
        return False, "", finish_reason

    piece = ""
    for key in ("content", "reasoning_content", "reasoning"):
        val = delta.get(key)
        if isinstance(val, str) and val:
            piece += val
    has_tool = bool(delta.get("tool_calls"))
    return bool(piece or has_tool), piece, finish_reason


def aggregate_sweep_metrics(
    results: list[StreamRequestResult],
    wall_s: float | None = None,
) -> dict[str, Any]:
    """Aggregate streaming TTFT/TPOT/node tok/s/turns-per-min across a concurrency sweep."""
    succeeded = [r for r in results if r.ok]
    failed = [r for r in results if not r.ok]

    if wall_s is None:
        if results:
            t0 = min(r.t_start for r in results)
            t1 = max(r.t_end for r in results)
            wall_s = max(1e-6, t1 - t0)
        else:
            wall_s = 0.0

    ttfts = [r.ttft_ms for r in succeeded if r.ttft_ms is not None]
    tpots = [r.tpot_ms for r in succeeded if r.tpot_ms is not None]
    e2es = [r.e2e_s for r in succeeded if r.e2e_s is not None]

    total_prompt_tok = sum(r.prompt_tokens for r in succeeded)
    total_comp_tok = sum(r.completion_tokens for r in succeeded)

    node_output_tps = round(total_comp_tok / wall_s, 2) if wall_s > 0 else 0.0
    node_total_tps = round((total_prompt_tok + total_comp_tok) / wall_s, 2) if wall_s > 0 else 0.0
    turns_per_min = round((len(succeeded) / wall_s) * 60.0, 2) if wall_s > 0 else 0.0

    return {
        "num_requests": len(results),
        "num_succeeded": len(succeeded),
        "num_failed": len(failed),
        "wall_s": round(wall_s, 3),
        "total_prompt_tokens": total_prompt_tok,
        "total_completion_tokens": total_comp_tok,
        "mean_completion_tokens": round(total_comp_tok / len(succeeded), 2) if succeeded else 0.0,
        "node_output_tok_per_s": node_output_tps,
        "node_total_tok_per_s": node_total_tps,
        "turns_per_min": turns_per_min,
        "ttft_ms": summarize_distribution(ttfts, digits=2),
        "tpot_ms": summarize_distribution(tpots, digits=3),
        "e2e_s": summarize_distribution(e2es, digits=3),
        "sample_errors": [r.error for r in failed[:5] if r.error],
    }


def select_topology_winner(
    config_results: dict[str, dict[str, Any]],
    candidate_ids: list[str],
    target_batch: int = 32,
    override: str | None = None,
    fallback: str | None = None,
) -> tuple[str | None, str]:
    """Select winning topology among `candidate_ids` by highest `B=target_batch` node output tok/s."""
    if override and override in BASE_CONFIGS:
        return override, f"explicit override ({override})"

    scored: list[tuple[float, str]] = []
    for cid in candidate_ids:
        res = config_results.get(cid)
        if not res or res.get("status") != "ok":
            continue
        sweeps = res.get("sweeps") or {}
        sw = sweeps.get(str(target_batch)) or sweeps.get(target_batch)
        if not sw or sw.get("num_succeeded", 0) <= 0:
            # Fall back to largest completed sweep for this config
            valid_keys = [
                int(k) for k, v in sweeps.items()
                if str(k).isdigit() and isinstance(v, dict) and v.get("num_succeeded", 0) > 0
            ]
            if not valid_keys:
                continue
            sw = sweeps[str(max(valid_keys))]
        tps = float(sw.get("node_output_tok_per_s") or 0.0)
        scored.append((tps, cid))

    if scored:
        scored.sort(key=lambda item: (-item[0], item[1]))
        best_tps, best_id = scored[0]
        return best_id, f"highest B={target_batch} node_output_tok_per_s ({best_tps:.2f} tok/s)"

    if fallback and fallback in BASE_CONFIGS:
        return fallback, f"fallback ({fallback}; no successful candidate sweeps)"
    return None, "no eligible winner"


# ---------------------------------------------------------------------------
# R5 Logprob Parity & TIS Weight Math
# ---------------------------------------------------------------------------

def compute_logprob_parity_stats(
    ref_logprobs: list[float],
    cand_logprobs: list[float],
    tis_cap: float = 2.0,
) -> dict[str, Any]:
    """Compute exact token-level `|Delta logp|` and simulated RL TIS weight statistics.

    Signed drift is `delta = lp_ref - lp_cand` (e.g., `log pi_BF16 - log pi_FP8`), so
    `tis_weight = exp(delta)` corresponds to BF16-train / FP8-rollout importance ratios.
    """
    n = min(len(ref_logprobs), len(cand_logprobs))
    if n == 0:
        return {
            "num_tokens": 0,
            "tis_cap": tis_cap,
            "mean_abs_diff": None,
            "median_abs_diff": None,
            "p95_abs_diff": None,
            "p99_abs_diff": None,
            "max_abs_diff": None,
            "mean_signed_diff": None,
            "tis_weight_mean": None,
            "tis_weight_median": None,
            "tis_weight_p95": None,
            "tis_weight_p99": None,
            "tis_weight_max": None,
            "tis_weight_min": None,
            "tis_clipped_high_frac": None,
            "tis_clipped_low_frac": None,
            "tis_outside_band_frac": None,
            "tis_clipped_weight_mean": None,
            "verdict": "NO_DATA",
        }

    signed_diffs: list[float] = []
    abs_diffs: list[float] = []
    tis_weights: list[float] = []
    clipped_weights: list[float] = []
    clipped_high = 0
    clipped_low = 0
    inv_cap = 1.0 / tis_cap

    for lp_ref, lp_cand in zip(ref_logprobs[:n], cand_logprobs[:n]):
        d = float(lp_ref) - float(lp_cand)
        signed_diffs.append(d)
        abs_diffs.append(abs(d))
        w = math.exp(max(-50.0, min(50.0, d)))
        tis_weights.append(w)
        clipped_weights.append(min(w, tis_cap))
        if w > tis_cap:
            clipped_high += 1
        if w < inv_cap:
            clipped_low += 1

    mean_abs = sum(abs_diffs) / n
    clipped_high_frac = clipped_high / n
    clipped_low_frac = clipped_low / n
    outside_band_frac = (clipped_high + clipped_low) / n

    if mean_abs < 0.05 and clipped_high_frac < 0.01:
        verdict = "PASS_TIGHT"
    elif mean_abs < 0.15 and clipped_high_frac < 0.05:
        verdict = "PASS_WITH_TIS"
    else:
        verdict = "HIGH_DRIFT_REVIEW"

    return {
        "num_tokens": n,
        "tis_cap": tis_cap,
        "mean_abs_diff": round(mean_abs, 6),
        "median_abs_diff": round(percentile(abs_diffs, 50.0) or 0.0, 6),
        "p95_abs_diff": round(percentile(abs_diffs, 95.0) or 0.0, 6),
        "p99_abs_diff": round(percentile(abs_diffs, 99.0) or 0.0, 6),
        "max_abs_diff": round(max(abs_diffs), 6),
        "mean_signed_diff": round(sum(signed_diffs) / n, 6),
        "tis_weight_mean": round(sum(tis_weights) / n, 6),
        "tis_weight_median": round(percentile(tis_weights, 50.0) or 0.0, 6),
        "tis_weight_p95": round(percentile(tis_weights, 95.0) or 0.0, 6),
        "tis_weight_p99": round(percentile(tis_weights, 99.0) or 0.0, 6),
        "tis_weight_max": round(max(tis_weights), 6),
        "tis_weight_min": round(min(tis_weights), 6),
        "tis_clipped_high_frac": round(clipped_high_frac, 6),
        "tis_clipped_low_frac": round(clipped_low_frac, 6),
        "tis_outside_band_frac": round(outside_band_frac, 6),
        "tis_clipped_weight_mean": round(sum(clipped_weights) / n, 6),
        "verdict": verdict,
    }


def compare_turn_logprob_maps(
    ref_turns: dict[str, dict[str, Any]],
    cand_turns: dict[str, dict[str, Any]],
    tis_cap: float = 2.0,
) -> dict[str, Any]:
    """Pool aligned per-turn logprobs across parity turns and compute aggregate + per-turn stats."""
    common_ids = sorted(set(ref_turns.keys()) & set(cand_turns.keys()))
    pooled_ref: list[float] = []
    pooled_cand: list[float] = []
    per_turn: list[dict[str, Any]] = []
    total_matched_tids = 0
    total_compared_tids = 0

    for tid in common_ids:
        r = ref_turns[tid]
        c = cand_turns[tid]
        r_lps = r.get("logprobs") or []
        c_lps = c.get("logprobs") or []
        r_ids = r.get("token_ids") or []
        c_ids = c.get("token_ids") or []
        n = min(len(r_lps), len(c_lps))
        if n == 0:
            continue
        # Align from the tail when lengths differ slightly
        r_slice = r_lps[-n:]
        c_slice = c_lps[-n:]
        pooled_ref.extend(r_slice)
        pooled_cand.extend(c_slice)

        if len(r_ids) >= n and len(c_ids) >= n:
            matches = sum(1 for a, b in zip(r_ids[-n:], c_ids[-n:]) if a == b)
            total_matched_tids += matches
            total_compared_tids += n
            tid_match_rate = round(matches / n, 4)
        else:
            tid_match_rate = None

        st = compute_logprob_parity_stats(r_slice, c_slice, tis_cap=tis_cap)
        per_turn.append({
            "turn_id": tid,
            "num_tokens": n,
            "token_id_match_rate": tid_match_rate,
            "mean_abs_diff": st["mean_abs_diff"],
            "p95_abs_diff": st["p95_abs_diff"],
            "max_abs_diff": st["max_abs_diff"],
            "tis_clipped_high_frac": st["tis_clipped_high_frac"],
        })

    agg = compute_logprob_parity_stats(pooled_ref, pooled_cand, tis_cap=tis_cap)
    return {
        "turns_compared": len(per_turn),
        "token_id_match_rate": round(total_matched_tids / total_compared_tids, 6) if total_compared_tids > 0 else None,
        "aggregate": agg,
        "per_turn": per_turn,
    }


# ---------------------------------------------------------------------------
# H1-H4 Hypothesis Evaluation & Markdown Report Renderer
# ---------------------------------------------------------------------------

def _get_sweep(results: dict[str, Any], cfg_id: str, batch: int) -> dict[str, Any] | None:
    cfg = (results.get("configs") or {}).get(cfg_id)
    if not cfg or cfg.get("status") != "ok":
        return None
    sweeps = cfg.get("sweeps") or {}
    sw = sweeps.get(str(batch)) or sweeps.get(batch)
    if isinstance(sw, dict) and sw.get("num_succeeded", 0) > 0:
        return sw
    return None


def evaluate_hypotheses(results: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Evaluate empirical measurements directly against plan hypotheses H1-H4."""
    verdicts: dict[str, dict[str, Any]] = {}

    # H1: Batch Pooling Beats DP Replication in MoE (TP=4 vs DP=2xTP=2 for BF16; TP=4+EP=4 vs DP=4xTP=1 for FP8)
    h1_checks: list[dict[str, Any]] = []
    for label, pooled_ids, dp_id in [
        ("BF16 (TP=4 vs DP=2xTP=2)", ["C2", "C3"], "C1"),
        ("FP8 (TP=4+EP=4 vs DP=4xTP=1)", ["C5"], "C4"),
    ]:
        for b in (32, 64):
            dp_sw = _get_sweep(results, dp_id, b)
            pooled_sws = [(cid, _get_sweep(results, cid, b)) for cid in pooled_ids]
            pooled_sws = [(cid, sw) for cid, sw in pooled_sws if sw is not None]
            if not dp_sw or not pooled_sws:
                continue
            best_cid, best_sw = max(pooled_sws, key=lambda x: x[1]["node_output_tok_per_s"])
            tps_ratio = best_sw["node_output_tok_per_s"] / max(dp_sw["node_output_tok_per_s"], 1e-6)
            dp_tpot = (dp_sw.get("tpot_ms") or {}).get("p50")
            pl_tpot = (best_sw.get("tpot_ms") or {}).get("p50")
            tpot_faster = (pl_tpot is not None and dp_tpot is not None and pl_tpot < dp_tpot)
            h1_checks.append({
                "pair": f"{label} @ B={b}",
                "pooled": best_cid,
                "dp": dp_id,
                "pooled_tps": best_sw["node_output_tok_per_s"],
                "dp_tps": dp_sw["node_output_tok_per_s"],
                "tps_ratio": round(tps_ratio, 3),
                "pooled_tpot_p50_ms": pl_tpot,
                "dp_tpot_p50_ms": dp_tpot,
                "passed": bool(tps_ratio > 1.0 and (tpot_faster or dp_tpot is None)),
            })
    if not h1_checks:
        h1_status = "INCOMPLETE"
    elif all(c["passed"] for c in h1_checks):
        h1_status = "CONFIRMED"
    elif any(c["passed"] for c in h1_checks):
        h1_status = "PARTIAL"
    else:
        h1_status = "REFUTED"
    verdicts["H1"] = {
        "name": "Batch Pooling Beats DP Replication in MoE",
        "prediction": "At B=32-64, TP=4 beats DP=2xTP=2 (BF16) and DP=4xTP=1 (FP8) in both TPOT and node tok/s.",
        "verdict": h1_status,
        "checks": h1_checks,
    }

    # H2: EP=4 vs Pure TP=4 (C3 vs C2 on BF16)
    h2_checks: list[dict[str, Any]] = []
    for b in (32, 64):
        c2 = _get_sweep(results, "C2", b)
        c3 = _get_sweep(results, "C3", b)
        if c2 and c3:
            ratio = c3["node_output_tok_per_s"] / max(c2["node_output_tok_per_s"], 1e-6)
            h2_checks.append({
                "batch": b,
                "c3_ep4_tps": c3["node_output_tok_per_s"],
                "c2_tp4_tps": c2["node_output_tok_per_s"],
                "ep4_vs_tp4_ratio": round(ratio, 3),
                "passed": ratio > 1.0,
            })
    if not h2_checks:
        h2_status = "INCOMPLETE"
    elif all(c["passed"] for c in h2_checks):
        h2_status = "CONFIRMED"
    elif any(c["passed"] for c in h2_checks):
        h2_status = "PARTIAL"
    else:
        h2_status = "REFUTED"
    verdicts["H2"] = {
        "name": "EP=4 vs. Pure TP=4 (Unsharded Experts vs. All-to-All)",
        "prediction": "EP=4 keeps moe_intermediate_size=512 unsharded, improving GEMM efficiency unless All-to-All dominates.",
        "verdict": h2_status,
        "checks": h2_checks,
    }

    # H3: sm_80 FP8 Marlin vs BF16 (~1.4-1.6x decode speedup + parity check)
    h3_checks: list[dict[str, Any]] = []
    bf16_winner = (results.get("winners") or {}).get("bf16")
    fp8_winner = (results.get("winners") or {}).get("fp8")
    for b in (32, 64):
        sw_bf16 = _get_sweep(results, bf16_winner, b) if bf16_winner else None
        sw_fp8 = _get_sweep(results, fp8_winner, b) if fp8_winner else None
        if sw_bf16 and sw_fp8:
            speedup = sw_fp8["node_output_tok_per_s"] / max(sw_bf16["node_output_tok_per_s"], 1e-6)
            h3_checks.append({
                "batch": b,
                "fp8_config": fp8_winner,
                "bf16_config": bf16_winner,
                "fp8_tps": sw_fp8["node_output_tok_per_s"],
                "bf16_tps": sw_bf16["node_output_tok_per_s"],
                "speedup": round(speedup, 3),
                "in_predicted_band_1_3_to_1_8": speedup >= 1.25,
            })
    if not h3_checks:
        h3_status = "INCOMPLETE"
    elif all(c["speedup"] >= 1.30 for c in h3_checks):
        h3_status = "CONFIRMED"
    elif any(c["speedup"] > 1.05 for c in h3_checks):
        h3_status = "PARTIAL"
    else:
        h3_status = "REFUTED"
    verdicts["H3"] = {
        "name": "sm_80 FP8 Marlin vs. BF16 Decode Speedup",
        "prediction": "Halving routed MoE traffic yields ~1.4-1.6x decode speedup at B=32-64 with tight logprob parity.",
        "verdict": h3_status,
        "checks": h3_checks,
    }

    # H4: Inverted MTP Batch Scaling (larger speedup at B=32-64 than at B=1)
    h4_checks: list[dict[str, Any]] = []
    for mtp_id in ("M1", "M2"):
        mtp_res = (results.get("configs") or {}).get(mtp_id)
        if not mtp_res or mtp_res.get("status") != "ok":
            continue
        base_id = (mtp_res.get("config") or {}).get("base_config_id")
        if not base_id:
            continue
        sw_m_b1 = _get_sweep(results, mtp_id, 1)
        sw_b_b1 = _get_sweep(results, base_id, 1)
        if not sw_m_b1 or not sw_b_b1:
            continue
        s_b1 = sw_m_b1["node_output_tok_per_s"] / max(sw_b_b1["node_output_tok_per_s"], 1e-6)
        for hi_b in (32, 64):
            sw_m_hi = _get_sweep(results, mtp_id, hi_b)
            sw_b_hi = _get_sweep(results, base_id, hi_b)
            if sw_m_hi and sw_b_hi:
                s_hi = sw_m_hi["node_output_tok_per_s"] / max(sw_b_hi["node_output_tok_per_s"], 1e-6)
                tau_hi = ((sw_m_hi.get("prometheus") or {}).get("mtp_mean_acceptance_length_tau"))
                h4_checks.append({
                    "pair": f"{mtp_id}/{base_id} (B={hi_b} vs B=1)",
                    "speedup_b1": round(s_b1, 3),
                    "speedup_hi": round(s_hi, 3),
                    "inverted_ratio": round(s_hi / max(s_b1, 1e-6), 3),
                    "tau_hi": tau_hi,
                    "passed": bool(s_hi > s_b1 and s_hi > 1.15),
                })
    if not h4_checks:
        h4_status = "INCOMPLETE"
    elif all(c["passed"] for c in h4_checks):
        h4_status = "CONFIRMED"
    elif any(c["passed"] for c in h4_checks):
        h4_status = "PARTIAL"
    else:
        h4_status = "REFUTED"
    verdicts["H4"] = {
        "name": "Inverted MTP Batch Scaling in Ultra-Sparse MoE",
        "prediction": "MTP k=3 yields a larger speedup at B=32-64 (~1.8-2.2x) than at B=1 (~1.1-1.2x).",
        "verdict": h4_status,
        "checks": h4_checks,
    }

    return verdicts


def _fmt(val: Any, suffix: str = "", digits: int = 1) -> str:
    if val is None:
        return "—"
    if isinstance(val, float):
        return f"{val:.{digits}f}{suffix}"
    return f"{val}{suffix}"


def render_roofline_report(results: dict[str, Any]) -> str:
    """Render a crisp Markdown report (`roofline-report.md`) comparing measurements to H1-H4 and R5 gates."""
    lines: list[str] = []
    lines.append("# Qwen4-35B-A3B Offline MoE Roofline, MTP & R5 Readiness Report")
    lines.append("")
    meta = results.get("meta") or {}
    lines.append(f"- **Generated (UTC):** `{meta.get('created_at_utc', 'unknown')}`")
    lines.append(f"- **Host / GPUs:** `{meta.get('hostname', 'unknown')}` · `{meta.get('gpu_summary', 'unknown')}`")
    lines.append(f"- **Replay Fixture:** `{meta.get('replay_fixture_count', 0)}` turns (`{meta.get('replay_fixture_source', 'unknown')}`)")
    winners = results.get("winners") or {}
    lines.append(
        f"- **Selected Winners (by B=32 node tok/s):** BF16=`{winners.get('bf16') or 'none'}` "
        f"({winners.get('bf16_reason', '')}), FP8=`{winners.get('fp8') or 'none'}` ({winners.get('fp8_reason', '')})"
    )
    lines.append("")

    # 1. Config & Controlled Sweep Table
    lines.append("## 1. Controlled Roofline Matrix (`ignore_eos=True`, `max_tokens=256`, `T=0.0`)")
    lines.append("")
    lines.append(
        "| Config | Topology | Boot (s) | Peak HBM (MiB) | Host RSS (GB) | "
        "B=1 tok/s (TPOT p50) | B=8 tok/s (TPOT p50) | B=32 tok/s (TPOT p50 / TTFT p50) | "
        "B=64 tok/s (TPOT p50 / KV%) | Prefix Hit |"
    )
    lines.append("| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

    configs = results.get("configs") or {}
    order = ["C1", "C2", "C3", "C4", "C5", "M1", "M2"]
    for cid in [c for c in order if c in configs] + [c for c in configs if c not in order]:
        entry = configs[cid]
        label = (entry.get("config") or {}).get("label", cid)
        if entry.get("status") != "ok":
            err_short = str(entry.get("error") or "failed").replace("\n", " ")[:90]
            lines.append(f"| **{cid}** | {label} | — | — | — | FAILED: `{err_short}` | — | — | — | — |")
            continue

        boot_s = _fmt(entry.get("boot_time_s"), "s", 1)
        sweeps = entry.get("sweeps") or {}

        peak_hbm = max(
            (
                (sw.get("telemetry") or {}).get("hbm_used_peak_mib") or 0.0
                for sw in sweeps.values()
                if isinstance(sw, dict)
            ),
            default=0.0,
        )
        rss_gb = (entry.get("post_warmup_ram") or {}).get("replica_rss_gb")

        def _cell_basic(b: int) -> str:
            sw = sweeps.get(str(b)) or sweeps.get(b)
            if not sw:
                return "—"
            tps = _fmt(sw.get("node_output_tok_per_s"), "", 1)
            tpot = _fmt((sw.get("tpot_ms") or {}).get("p50"), "ms", 1)
            return f"{tps} ({tpot})"

        def _cell_b32() -> str:
            sw = sweeps.get("32") or sweeps.get(32)
            if not sw:
                return "—"
            tps = _fmt(sw.get("node_output_tok_per_s"), "", 1)
            tpot = _fmt((sw.get("tpot_ms") or {}).get("p50"), "ms", 1)
            ttft = _fmt((sw.get("ttft_ms") or {}).get("p50"), "ms", 0)
            return f"**{tps}** ({tpot} / {ttft})"

        def _cell_b64() -> str:
            sw = sweeps.get("64") or sweeps.get(64)
            if not sw:
                return "—"
            tps = _fmt(sw.get("node_output_tok_per_s"), "", 1)
            tpot = _fmt((sw.get("tpot_ms") or {}).get("p50"), "ms", 1)
            kv = _fmt((sw.get("prometheus") or {}).get("kv_cache_usage_pct_peak"), "%", 1)
            return f"**{tps}** ({tpot} / {kv})"

        sw32 = sweeps.get("32") or sweeps.get(32) or {}
        pfx = (sw32.get("prometheus") or {}).get("prefix_cache_hit_rate")
        pfx_s = f"{pfx * 100:.1f}%" if isinstance(pfx, (int, float)) else "—"

        lines.append(
            f"| **{cid}** | {label} | {boot_s} | {_fmt(peak_hbm if peak_hbm > 0 else None, '', 0)} | "
            f"{_fmt(rss_gb, '', 1)} | {_cell_basic(1)} | {_cell_basic(8)} | {_cell_b32()} | {_cell_b64()} | {pfx_s} |"
        )
    lines.append("")

    # 2. MTP Batch Scaling & Natural GUI Acceptance Length
    lines.append("## 2. MTP (`k=3`) Batch Scaling & Natural GUI Acceptance Length")
    lines.append("")
    lines.append("| Config | Base | B=1 Speedup | B=8 Speedup | B=32 Speedup (tau) | B=64 Speedup (tau) | Natural GUI tok/s | Natural GUI tau (Accept %) |")
    lines.append("| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for mtp_id in ("M1", "M2"):
        m_entry = configs.get(mtp_id)
        if not m_entry or m_entry.get("status") != "ok":
            continue
        base_id = (m_entry.get("config") or {}).get("base_config_id") or "—"

        def _sp(b: int, include_tau: bool = False) -> str:
            sw_m = _get_sweep(results, mtp_id, b)
            sw_b = _get_sweep(results, base_id, b) if base_id != "—" else None
            if not sw_m:
                return "—"
            sp_s = f"{sw_m['node_output_tok_per_s'] / max(sw_b['node_output_tok_per_s'], 1e-6):.2f}x" if sw_b else "—"
            if not include_tau:
                return sp_s
            tau = (sw_m.get("prometheus") or {}).get("mtp_mean_acceptance_length_tau")
            return f"{sp_s} ({_fmt(tau, '', 2)})"

        nat = m_entry.get("natural_gui") or {}
        nat_tps = _fmt(nat.get("node_output_tok_per_s"), "", 1)
        nat_prom = nat.get("prometheus") or {}
        nat_tau = _fmt(nat_prom.get("mtp_mean_acceptance_length_tau"), "", 2)
        nat_acc = nat_prom.get("mtp_acceptance_rate")
        nat_acc_s = f"{nat_acc * 100:.1f}%" if isinstance(nat_acc, (int, float)) else "—"
        lines.append(
            f"| **{mtp_id}** | {base_id} | {_sp(1)} | {_sp(8)} | {_sp(32, True)} | {_sp(64, True)} | {nat_tps} | {nat_tau} ({nat_acc_s}) |"
        )
    lines.append("")

    # 3. H1-H4 Hypotheses Table
    hypotheses = results.get("hypotheses") or evaluate_hypotheses(results)
    lines.append("## 3. First-Principles Hypotheses Verification (H1–H4)")
    lines.append("")
    lines.append("| Hypothesis | Prediction | Empirical Evidence | Verdict |")
    lines.append("| :---: | :--- | :--- | :---: |")
    for hid in ("H1", "H2", "H3", "H4"):
        h = hypotheses.get(hid) or {}
        checks = h.get("checks") or []
        if not checks:
            ev = "Insufficient completed configs"
        else:
            bits = []
            for c in checks:
                if hid == "H1":
                    bits.append(f"{c['pair']}: {c['tps_ratio']:.2f}x ({c['pooled_tps']:.0f} vs {c['dp_tps']:.0f})")
                elif hid == "H2":
                    bits.append(f"B={c['batch']}: {c['ep4_vs_tp4_ratio']:.2f}x ({c['c3_ep4_tps']:.0f} vs {c['c2_tp4_tps']:.0f})")
                elif hid == "H3":
                    bits.append(f"B={c['batch']}: {c['speedup']:.2f}x ({c['fp8_tps']:.0f} vs {c['bf16_tps']:.0f})")
                elif hid == "H4":
                    bits.append(f"{c['pair']}: {c['speedup_hi']:.2f}x vs {c['speedup_b1']:.2f}x")
            ev = "; ".join(bits)
        lines.append(f"| **{hid}** ({h.get('name', '')}) | {h.get('prediction', '')} | {ev} | **{h.get('verdict', 'INCOMPLETE')}** |")
    lines.append("")

    # 4. R5 Logprob Parity & S-LoRA Smoke
    r5 = results.get("r5") or {}
    lines.append("## 4. R5 Post-Training Readiness (Logprob Parity & S-LoRA Gate)")
    lines.append("")
    vllm_par = (r5.get("vllm_bf16_vs_fp8") or {}).get("aggregate")
    if vllm_par and vllm_par.get("num_tokens", 0) > 0:
        lines.append("### 4.1 Exact Teacher-Forced `prompt_logprobs` Parity")
        lines.append("")
        lines.append(
            "| Comparison | Tokens | Mean `|Δlogp|` | Median `|Δlogp|` | P95 `|Δlogp|` | Max `|Δlogp|` | "
            "TIS Mean | TIS P95 | `% > 2.0` | Verdict |"
        )
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

        def _par_row(name: str, agg: dict[str, Any]) -> str:
            clip_pct = f"{(agg['tis_clipped_high_frac'] or 0.0) * 100:.2f}%" if agg.get("tis_clipped_high_frac") is not None else "—"
            return (
                f"| {name} | {agg.get('num_tokens', 0)} | "
                f"{_fmt(agg.get('mean_abs_diff'), '', 4)} | {_fmt(agg.get('median_abs_diff'), '', 4)} | "
                f"{_fmt(agg.get('p95_abs_diff'), '', 4)} | {_fmt(agg.get('max_abs_diff'), '', 4)} | "
                f"{_fmt(agg.get('tis_weight_mean'), '', 4)} | {_fmt(agg.get('tis_weight_p95'), '', 4)} | "
                f"{clip_pct} | **{agg.get('verdict', '—')}** |"
            )

        ref_lbl = r5.get("bf16_parity_config") or "vLLM BF16"
        cand_lbl = r5.get("fp8_parity_config") or "vLLM FP8"
        lines.append(_par_row(f"{ref_lbl} vs {cand_lbl}", vllm_par))

        live_chk = (r5.get("vllm_bf16_prefill_vs_live_decode") or {}).get("aggregate")
        if live_chk and live_chk.get("num_tokens", 0) > 0:
            lines.append(_par_row(f"{ref_lbl} prefill vs R1/R2 live decode", live_chk))

        for tname, tagg in (r5.get("within_precision_topology_parity") or {}).items():
            if isinstance(tagg, dict) and tagg.get("num_tokens", 0) > 0:
                lines.append(_par_row(f"Topology {tname}", tagg))

        pt_ref = r5.get("pytorch_bf16_ref") or {}
        pt_vs_vllm = (pt_ref.get("vs_vllm_bf16") or {}).get("aggregate")
        if pt_vs_vllm and pt_vs_vllm.get("num_tokens", 0) > 0:
            lines.append(_par_row(f"PyTorch BF16 vs {ref_lbl}", pt_vs_vllm))
        lines.append("")
    else:
        lines.append("- **vLLM BF16 vs FP8 Logprob Parity:** _not collected or insufficient data_")
        lines.append("")

    pt_ref = r5.get("pytorch_bf16_ref") or {}
    if pt_ref:
        lines.append(
            f"- **PyTorch `transformers` BF16 Reference:** `{pt_ref.get('status', 'skipped')}` "
            f"(transformers=`{pt_ref.get('transformers_version', 'unknown')}`, detail=`{pt_ref.get('reason') or pt_ref.get('error') or 'ok'}`)"
        )

    lora = r5.get("lora_smoke") or {}
    if lora:
        lines.append(
            f"- **`--enable-lora` S-LoRA Smoke (`r=64, max_loras=2`):** **`{lora.get('status', 'NOT_RUN')}`** "
            f"(base=`{lora.get('base_config_id', '—')}`, boot=`{_fmt(lora.get('boot_time_s'), 's', 1)}`, "
            f"requests_ok=`{lora.get('requests_ok', 0)}/{lora.get('requests_total', 0)}`"
            + (f", error=`{lora['error'][:160]}`" if lora.get("error") else "")
            + ")"
        )
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Async HTTP Client Abstraction (httpx preferred, aiohttp fallback)
# ---------------------------------------------------------------------------

class AsyncHTTPPool:
    """Thin async HTTP wrapper supporting `httpx` (primary) and `aiohttp` (fallback)."""

    def __init__(self, max_connections: int = 256, timeout_s: float = 600.0) -> None:
        self.max_connections = max_connections
        self.timeout_s = timeout_s
        self._backend = ""
        self._client: Any = None

    async def __aenter__(self) -> "AsyncHTTPPool":
        try:
            import httpx

            self._backend = "httpx"
            self._client = httpx.AsyncClient(
                limits=httpx.Limits(
                    max_connections=self.max_connections,
                    max_keepalive_connections=min(128, self.max_connections),
                ),
                timeout=httpx.Timeout(connect=30.0, read=self.timeout_s, write=120.0, pool=self.timeout_s),
            )
            return self
        except ImportError:
            import aiohttp

            self._backend = "aiohttp"
            conn = aiohttp.TCPConnector(limit=self.max_connections)
            timeout = aiohttp.ClientTimeout(total=self.timeout_s, connect=30.0)
            self._client = aiohttp.ClientSession(connector=conn, timeout=timeout)
            return self

    async def __aexit__(self, *exc: Any) -> None:
        if self._client is None:
            return
        if self._backend == "httpx":
            await self._client.aclose()
        else:
            await self._client.close()
        self._client = None

    async def get_text(self, url: str, timeout_s: float = 10.0) -> tuple[int, str]:
        if self._backend == "httpx":
            resp = await self._client.get(url, timeout=timeout_s)
            return resp.status_code, resp.text
        import aiohttp

        async with self._client.get(url, timeout=aiohttp.ClientTimeout(total=timeout_s)) as resp:
            return resp.status, await resp.text()

    async def post_json(self, url: str, payload: dict[str, Any], timeout_s: float = 300.0) -> tuple[int, dict[str, Any]]:
        if self._backend == "httpx":
            resp = await self._client.post(url, json=payload, timeout=timeout_s)
            if resp.status_code >= 400:
                return resp.status_code, {"error": resp.text[:1000]}
            return resp.status_code, resp.json()
        import aiohttp

        async with self._client.post(
            url, json=payload, timeout=aiohttp.ClientTimeout(total=timeout_s)
        ) as resp:
            if resp.status >= 400:
                return resp.status, {"error": (await resp.text())[:1000]}
            return resp.status, await resp.json()

    async def stream_chat(
        self,
        url: str,
        payload: dict[str, Any],
        turn_id: str,
        bucket: str,
        request_idx: int,
        replica_url: str,
        fallback_prompt_tokens: int = 0,
    ) -> StreamRequestResult:
        t_start = time.monotonic()
        t_first: float | None = None
        chunks = 0
        text_parts: list[str] = []
        usage_prompt = 0
        usage_comp = 0
        finish_reason: str | None = None

        try:
            if self._backend == "httpx":
                async with self._client.stream("POST", url, json=payload) as resp:
                    if resp.status_code >= 400:
                        err_body = (await resp.aread()).decode("utf-8", errors="replace")[:500]
                        return StreamRequestResult(
                            request_idx=request_idx,
                            turn_id=turn_id,
                            bucket=bucket,
                            replica_url=replica_url,
                            ok=False,
                            t_start=t_start,
                            t_first_token=None,
                            t_end=time.monotonic(),
                            prompt_tokens=0,
                            completion_tokens=0,
                            error=f"HTTP {resp.status_code}: {err_body}",
                        )
                    async for raw_line in resp.aiter_lines():
                        obj = parse_sse_chunk_payload(raw_line)
                        if obj is None:
                            continue
                        if isinstance(obj.get("usage"), dict):
                            usage_prompt = int(obj["usage"].get("prompt_tokens") or usage_prompt)
                            usage_comp = int(obj["usage"].get("completion_tokens") or usage_comp)
                        has_delta, piece, fr = chunk_has_output_delta(obj)
                        if fr:
                            finish_reason = fr
                        if has_delta:
                            if t_first is None:
                                t_first = time.monotonic()
                            chunks += 1
                            if len(text_parts) < 32 and piece:
                                text_parts.append(piece)
            else:
                async with self._client.post(url, json=payload) as resp:
                    if resp.status >= 400:
                        err_body = (await resp.text())[:500]
                        return StreamRequestResult(
                            request_idx=request_idx,
                            turn_id=turn_id,
                            bucket=bucket,
                            replica_url=replica_url,
                            ok=False,
                            t_start=t_start,
                            t_first_token=None,
                            t_end=time.monotonic(),
                            prompt_tokens=0,
                            completion_tokens=0,
                            error=f"HTTP {resp.status}: {err_body}",
                        )
                    async for raw_bytes in resp.content:
                        raw_line = raw_bytes.decode("utf-8", errors="replace")
                        obj = parse_sse_chunk_payload(raw_line)
                        if obj is None:
                            continue
                        if isinstance(obj.get("usage"), dict):
                            usage_prompt = int(obj["usage"].get("prompt_tokens") or usage_prompt)
                            usage_comp = int(obj["usage"].get("completion_tokens") or usage_comp)
                        has_delta, piece, fr = chunk_has_output_delta(obj)
                        if fr:
                            finish_reason = fr
                        if has_delta:
                            if t_first is None:
                                t_first = time.monotonic()
                            chunks += 1
                            if len(text_parts) < 32 and piece:
                                text_parts.append(piece)

            t_end = time.monotonic()
            comp_tokens = usage_comp if usage_comp > 0 else chunks
            prompt_tokens = usage_prompt if usage_prompt > 0 else fallback_prompt_tokens
            if comp_tokens <= 0:
                return StreamRequestResult(
                    request_idx=request_idx,
                    turn_id=turn_id,
                    bucket=bucket,
                    replica_url=replica_url,
                    ok=False,
                    t_start=t_start,
                    t_first_token=t_first,
                    t_end=t_end,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=0,
                    stream_chunks=chunks,
                    finish_reason=finish_reason,
                    error="Zero completion tokens returned",
                )
            return StreamRequestResult(
                request_idx=request_idx,
                turn_id=turn_id,
                bucket=bucket,
                replica_url=replica_url,
                ok=True,
                t_start=t_start,
                t_first_token=t_first or t_end,
                t_end=t_end,
                prompt_tokens=prompt_tokens,
                completion_tokens=comp_tokens,
                stream_chunks=chunks,
                finish_reason=finish_reason,
                text_preview="".join(text_parts)[:240],
            )
        except Exception as exc:
            return StreamRequestResult(
                request_idx=request_idx,
                turn_id=turn_id,
                bucket=bucket,
                replica_url=replica_url,
                ok=False,
                t_start=t_start,
                t_first_token=t_first,
                t_end=time.monotonic(),
                prompt_tokens=0,
                completion_tokens=0,
                stream_chunks=chunks,
                error=f"{type(exc).__name__}: {exc}",
            )

    async def generate_sglang(
        self,
        url: str,
        payload: dict[str, Any],
        turn_id: str,
        bucket: str,
        request_idx: int,
        replica_url: str,
        fallback_prompt_tokens: int = 0,
    ) -> StreamRequestResult:
        """Dispatch raw prompt + image_data to `serve_qwen4_vllm.py` `/generate` and capture exact engine metrics."""
        t_start = time.monotonic()
        try:
            code, resp = await self.post_json(url, payload, timeout_s=self.timeout_s)
            t_end_wall = time.monotonic()
            if code != 200:
                return StreamRequestResult(
                    request_idx=request_idx,
                    turn_id=turn_id,
                    bucket=bucket,
                    replica_url=replica_url,
                    ok=False,
                    t_start=t_start,
                    t_first_token=None,
                    t_end=t_end_wall,
                    prompt_tokens=0,
                    completion_tokens=0,
                    error=f"HTTP {code}: {str(resp.get('error', resp))[:500]}",
                )
            meta = resp.get("meta_info") or {}
            comp_tokens = int(meta.get("completion_tokens") or 0)
            prompt_tokens = int(meta.get("prompt_tokens") or fallback_prompt_tokens)
            ttft_s = meta.get("ttft_s")
            latency_s = meta.get("latency_s")
            fr = meta.get("finish_reason")
            if isinstance(fr, dict):
                fr = fr.get("type")
            if comp_tokens <= 0:
                return StreamRequestResult(
                    request_idx=request_idx,
                    turn_id=turn_id,
                    bucket=bucket,
                    replica_url=replica_url,
                    ok=False,
                    t_start=t_start,
                    t_first_token=None,
                    t_end=t_end_wall,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=0,
                    finish_reason=str(fr) if fr else None,
                    error="Zero completion tokens returned",
                )
            eff_end = (t_start + float(latency_s)) if isinstance(latency_s, (int, float)) else t_end_wall
            eff_first = (t_start + float(ttft_s)) if isinstance(ttft_s, (int, float)) else eff_end
            eff_first = min(eff_first, eff_end)
            return StreamRequestResult(
                request_idx=request_idx,
                turn_id=turn_id,
                bucket=bucket,
                replica_url=replica_url,
                ok=True,
                t_start=t_start,
                t_first_token=eff_first,
                t_end=eff_end,
                prompt_tokens=prompt_tokens,
                completion_tokens=comp_tokens,
                stream_chunks=comp_tokens,
                finish_reason=str(fr) if fr else None,
                text_preview=str(resp.get("text") or "")[:240],
            )
        except Exception as exc:
            return StreamRequestResult(
                request_idx=request_idx,
                turn_id=turn_id,
                bucket=bucket,
                replica_url=replica_url,
                ok=False,
                t_start=t_start,
                t_first_token=None,
                t_end=time.monotonic(),
                prompt_tokens=0,
                completion_tokens=0,
                error=f"{type(exc).__name__}: {exc}",
            )


@dataclass
class ReplicaEndpoint:
    url: str
    inflight: int = 0
    total_dispatched: int = 0


class LeastInflightBalancer:
    """Zero-overhead least-inflight load balancer across DP replicas."""

    def __init__(self, urls: list[str]) -> None:
        self.endpoints = [ReplicaEndpoint(url=u) for u in urls]

    def acquire(self) -> ReplicaEndpoint:
        ep = min(
            enumerate(self.endpoints),
            key=lambda item: (item[1].inflight, item[1].total_dispatched, item[0]),
        )[1]
        ep.inflight += 1
        ep.total_dispatched += 1
        return ep

    def release(self, ep: ReplicaEndpoint) -> None:
        ep.inflight = max(0, ep.inflight - 1)


# ---------------------------------------------------------------------------
# GPU, Host RAM & Subprocess Lifecycle Telemetry
# ---------------------------------------------------------------------------

def detect_visible_gpus() -> list[str]:
    env_cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if env_cvd:
        return [x.strip() for x in env_cvd.split(",") if x.strip()]
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
            text=True,
            timeout=5.0,
        )
        gpus = [ln.strip() for ln in out.splitlines() if ln.strip()]
        if gpus:
            return gpus
    except Exception:
        pass
    return ["0", "1", "2", "3"]


def query_gpu_summary() -> str:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            text=True,
            timeout=5.0,
        )
        lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
        if lines:
            return f"{len(lines)}x {lines[0]}"
    except Exception:
        pass
    return "no-gpu"


def query_gpu_telemetry_sample() -> list[dict[str, float]]:
    """Query one snapshot of per-GPU util%, HBM MiB, and power W via nvidia-smi."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,utilization.gpu,memory.used,power.draw",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=3.0,
        )
        rows: list[dict[str, float]] = []
        for ln in out.splitlines():
            parts = [p.strip() for p in ln.split(",")]
            if len(parts) < 4:
                continue
            try:
                rows.append({
                    "index": float(parts[0]),
                    "util_pct": float(parts[1]),
                    "mem_mib": float(parts[2]),
                    "power_w": float(parts[3]) if parts[3] not in ("N/A", "[N/A]", "") else 0.0,
                })
            except ValueError:
                continue
        return rows
    except Exception:
        return []


def read_host_ram_snapshot(root_pids: list[int] | None = None) -> dict[str, float | None]:
    """Read host RAM usage from `/proc/meminfo` plus total RSS across replica process trees."""
    total_gb: float | None = None
    used_gb: float | None = None
    avail_gb: float | None = None

    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        vals: dict[str, float] = {}
        try:
            for ln in meminfo.read_text(encoding="utf-8").splitlines():
                if ":" not in ln:
                    continue
                k, rest = ln.split(":", 1)
                toks = rest.strip().split()
                if toks:
                    vals[k] = float(toks[0])  # KiB
            if "MemTotal" in vals:
                total_gb = round(vals["MemTotal"] / (1024.0 * 1024.0), 2)
                avail_kib = vals.get("MemAvailable", vals.get("MemFree", 0.0))
                avail_gb = round(avail_kib / (1024.0 * 1024.0), 2)
                used_gb = round((vals["MemTotal"] - avail_kib) / (1024.0 * 1024.0), 2)
        except OSError:
            pass

    replica_rss_gb: float | None = None
    if root_pids:
        try:
            # Sum RSS across all descendant processes of root_pids using `ps`
            out = subprocess.check_output(
                ["ps", "-eo", "pid=,ppid=,rss="],
                text=True,
                timeout=3.0,
            )
            children: dict[int, list[int]] = {}
            rss_kib: dict[int, int] = {}
            for ln in out.splitlines():
                parts = ln.split()
                if len(parts) < 3:
                    continue
                try:
                    pid, ppid, rss = int(parts[0]), int(parts[1]), int(parts[2])
                    children.setdefault(ppid, []).append(pid)
                    rss_kib[pid] = rss
                except ValueError:
                    continue
            seen: set[int] = set()
            stack = list(root_pids)
            while stack:
                cur = stack.pop()
                if cur in seen:
                    continue
                seen.add(cur)
                stack.extend(children.get(cur, []))
            total_kib = sum(rss_kib.get(p, 0) for p in seen)
            replica_rss_gb = round(total_kib / (1024.0 * 1024.0), 2)
        except Exception:
            pass

    return {
        "host_ram_total_gb": total_gb,
        "host_ram_used_gb": used_gb,
        "host_ram_avail_gb": avail_gb,
        "replica_rss_gb": replica_rss_gb,
    }


def wait_for_gpus_clear(threshold_mib: float = 500.0, timeout_s: float = 60.0) -> dict[str, Any]:
    """Poll `nvidia-smi` until every GPU's memory drops below `threshold_mib`."""
    t0 = time.monotonic()
    last_mems: list[float] = []
    while time.monotonic() - t0 < timeout_s:
        sample = query_gpu_telemetry_sample()
        if not sample:
            return {"cleared": True, "elapsed_s": round(time.monotonic() - t0, 2), "gpu_mems_mib": []}
        last_mems = [row["mem_mib"] for row in sample]
        if all(m < threshold_mib for m in last_mems):
            return {"cleared": True, "elapsed_s": round(time.monotonic() - t0, 2), "gpu_mems_mib": last_mems}
        time.sleep(2.0)
    return {"cleared": False, "elapsed_s": round(time.monotonic() - t0, 2), "gpu_mems_mib": last_mems}


@dataclass
class ReplicaProcess:
    idx: int
    port: int
    gpu_ids_csv: str
    url: str
    log_path: Path
    proc: subprocess.Popen[Any]
    log_file: Any


def terminate_replicas(replicas: list[ReplicaProcess]) -> None:
    """Strictly terminate process groups for all vLLM replicas (SIGTERM -> SIGKILL)."""
    for rep in replicas:
        if rep.proc.poll() is None:
            try:
                os.killpg(os.getpgid(rep.proc.pid), signal.SIGTERM)
            except Exception:
                try:
                    rep.proc.terminate()
                except Exception:
                    pass

    deadline = time.monotonic() + 20.0
    for rep in replicas:
        remaining = max(0.5, deadline - time.monotonic())
        if rep.proc.poll() is None:
            try:
                rep.proc.wait(timeout=remaining)
            except subprocess.TimeoutExpired:
                pass

    for rep in replicas:
        if rep.proc.poll() is None:
            try:
                os.killpg(os.getpgid(rep.proc.pid), signal.SIGKILL)
            except Exception:
                try:
                    rep.proc.kill()
                except Exception:
                    pass
            try:
                rep.proc.wait(timeout=10.0)
            except Exception:
                pass
        try:
            rep.log_file.close()
        except Exception:
            pass

    # Belt-and-suspenders cleanup for orphaned vLLM engine workers inside the container
    try:
        subprocess.run(
            ["pkill", "-KILL", "-f", "VLLM::EngineCore|VLLM::Worker_"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=5.0,
            check=False,
        )
    except Exception:
        pass


class TelemetryMonitor:
    """1s background sampler for nvidia-smi GPU stats, host RAM, and mid-sweep KV cache gauges."""

    def __init__(
        self,
        http_pool: AsyncHTTPPool,
        replica_urls: list[str],
        root_pids: list[int],
        interval_s: float = 1.0,
    ) -> None:
        self.http_pool = http_pool
        self.replica_urls = replica_urls
        self.root_pids = root_pids
        self.interval_s = interval_s
        self._task: asyncio.Task[None] | None = None
        self._stop = asyncio.Event()
        self.gpu_utils: list[float] = []
        self.gpu_mems: list[float] = []
        self.gpu_powers: list[float] = []
        self.host_used_gbs: list[float] = []
        self.replica_rss_gbs: list[float] = []
        self.kv_gauge_samples: list[float] = []

    async def _loop(self) -> None:
        tick = 0
        while not self._stop.is_set():
            tick += 1
            sample = await asyncio.to_thread(query_gpu_telemetry_sample)
            for row in sample:
                self.gpu_utils.append(row["util_pct"])
                self.gpu_mems.append(row["mem_mib"])
                self.gpu_powers.append(row["power_w"])

            if tick % 2 == 1:
                ram = await asyncio.to_thread(read_host_ram_snapshot, self.root_pids)
                if ram["host_ram_used_gb"] is not None:
                    self.host_used_gbs.append(ram["host_ram_used_gb"])
                if ram["replica_rss_gb"] is not None:
                    self.replica_rss_gbs.append(ram["replica_rss_gb"])

                # Sample KV cache gauge while sweep is actively in-flight
                for url in self.replica_urls:
                    try:
                        code, txt = await self.http_pool.get_text(f"{url}/metrics", timeout_s=3.0)
                        if code == 200:
                            parsed = parse_prometheus_metrics(txt)
                            self.kv_gauge_samples.extend(
                                _gauge_values(parsed, ("vllm:kv_cache_usage_perc", "vllm:gpu_cache_usage_perc"))
                            )
                    except Exception:
                        pass

            try:
                await asyncio.wait_for(self._stop.wait(), timeout=self.interval_s)
            except asyncio.TimeoutError:
                pass

    def start(self) -> None:
        self._task = asyncio.create_task(self._loop())

    async def stop(self) -> dict[str, Any]:
        self._stop.set()
        if self._task is not None:
            try:
                await self._task
            except Exception:
                pass
        return {
            "gpu_util_mean_pct": round(sum(self.gpu_utils) / len(self.gpu_utils), 2) if self.gpu_utils else None,
            "gpu_util_p95_pct": round(percentile(self.gpu_utils, 95.0) or 0.0, 2) if self.gpu_utils else None,
            "hbm_used_mean_mib": round(sum(self.gpu_mems) / len(self.gpu_mems), 1) if self.gpu_mems else None,
            "hbm_used_peak_mib": round(max(self.gpu_mems), 1) if self.gpu_mems else None,
            "power_mean_w": round(sum(self.gpu_powers) / len(self.gpu_powers), 1) if self.gpu_powers else None,
            "host_ram_used_peak_gb": round(max(self.host_used_gbs), 2) if self.host_used_gbs else None,
            "replica_rss_peak_gb": round(max(self.replica_rss_gbs), 2) if self.replica_rss_gbs else None,
            "num_samples": len(self.gpu_utils),
        }


# ---------------------------------------------------------------------------
# Async Benchmark Execution Engine
# ---------------------------------------------------------------------------

def preload_image_data_urls(turns: list[dict[str, Any]]) -> dict[str, str]:
    """Base64-encode every unique PNG referenced by fixtures once up front."""
    cache: dict[str, str] = {}
    for t in turns:
        for p_str in t.get("image_paths") or []:
            if p_str in cache:
                continue
            raw = Path(p_str).read_bytes()
            cache[p_str] = "data:image/png;base64," + base64.b64encode(raw).decode("ascii")
    return cache


async def launch_and_wait_replicas(
    cfg: RooflineConfig,
    model_path: str,
    served_name: str,
    base_port: int,
    available_gpus: list[str],
    cache_base: Path,
    logs_dir: Path,
    python_exe: str,
    http_pool: AsyncHTTPPool,
    max_model_len: int,
    gpu_memory_utilization: float,
    max_num_seqs: int,
    limit_mm_image: int,
    moe_backend: str,
    disable_custom_all_reduce: bool,
    enforce_eager: bool,
    enable_kernel_config_no_flashinfer_autotune: bool,
    boot_timeout_s: float,
    server_mode: str = "sglang",
    serve_script: str = "",
) -> tuple[list[ReplicaProcess], float]:
    """Launch all DP replicas for `cfg` and wait until every replica's `/health` & `/v1/models` are ready."""
    gpu_groups = map_gpu_groups(cfg.logical_gpu_groups(), available_gpus)
    replicas: list[ReplicaProcess] = []
    t_boot_start = time.monotonic()

    try:
        for idx, gpu_csv in enumerate(gpu_groups):
            port = base_port + idx
            rcache = cache_base / f"{cfg.config_id}-rep{idx}"
            for sub in ("xdg", "vllm", "triton", "flashinfer", "inductor", "tmp"):
                (rcache / sub).mkdir(parents=True, exist_ok=True)
            env = build_replica_env(dict(os.environ), gpu_csv, rcache)
            if server_mode == "sglang":
                cmd = build_sglang_server_cmd(
                    python_exe=python_exe,
                    serve_script=serve_script,
                    model_path=model_path,
                    served_name=served_name,
                    port=port,
                    cfg=cfg,
                    max_model_len=max_model_len,
                    gpu_memory_utilization=gpu_memory_utilization,
                    max_num_seqs=max_num_seqs,
                    limit_mm_image=limit_mm_image,
                    moe_backend=moe_backend,
                    disable_custom_all_reduce=disable_custom_all_reduce,
                    enforce_eager=enforce_eager,
                )
            else:
                cmd = build_vllm_server_cmd(
                    python_exe=python_exe,
                    model_path=model_path,
                    served_name=served_name,
                    port=port,
                    cfg=cfg,
                    max_model_len=max_model_len,
                    gpu_memory_utilization=gpu_memory_utilization,
                    max_num_seqs=max_num_seqs,
                    limit_mm_image=limit_mm_image,
                    moe_backend=moe_backend,
                    disable_custom_all_reduce=disable_custom_all_reduce,
                    enforce_eager=enforce_eager,
                    enable_kernel_config_no_flashinfer_autotune=enable_kernel_config_no_flashinfer_autotune,
                )
            log_path = logs_dir / f"vllm-{cfg.config_id}-rep{idx}.log"
            log_f = log_path.open("w", encoding="utf-8")
            log_f.write(f"# CMD: {' '.join(cmd)}\n# CUDA_VISIBLE_DEVICES={gpu_csv}\n\n")
            log_f.flush()
            proc = subprocess.Popen(
                cmd,
                env=env,
                stdout=log_f,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            replicas.append(
                ReplicaProcess(
                    idx=idx,
                    port=port,
                    gpu_ids_csv=gpu_csv,
                    url=f"http://127.0.0.1:{port}",
                    log_path=log_path,
                    proc=proc,
                    log_file=log_f,
                )
            )

        ready = [False] * len(replicas)
        deadline = t_boot_start + boot_timeout_s
        while not all(ready):
            if time.monotonic() >= deadline:
                tails = []
                for rep in replicas:
                    if not ready[rep.idx]:
                        tail = rep.log_path.read_text(encoding="utf-8", errors="replace")[-1200:]
                        tails.append(f"[rep{rep.idx}]: {tail}")
                raise TimeoutError(f"Boot timeout after {boot_timeout_s:.0f}s for {cfg.config_id}: {' | '.join(tails)}")

            for rep in replicas:
                if ready[rep.idx]:
                    continue
                rc = rep.proc.poll()
                if rc is not None:
                    rep.log_file.flush()
                    tail = rep.log_path.read_text(encoding="utf-8", errors="replace")[-2000:]
                    raise RuntimeError(f"Replica {rep.idx} ({cfg.config_id}) exited rc={rc}: {tail}")
                try:
                    code, _ = await http_pool.get_text(f"{rep.url}/health", timeout_s=3.0)
                    if code == 200:
                        mcode, _ = await http_pool.get_text(f"{rep.url}/v1/models", timeout_s=3.0)
                        if mcode == 200:
                            ready[rep.idx] = True
                            print(
                                f"[{cfg.config_id}] replica {rep.idx} ready on {rep.url} "
                                f"(GPUs={rep.gpu_ids_csv}, {time.monotonic() - t_boot_start:.1f}s)",
                                flush=True,
                            )
                except Exception:
                    pass
            if not all(ready):
                await asyncio.sleep(2.0)

        boot_time_s = round(time.monotonic() - t_boot_start, 2)
        return replicas, boot_time_s
    except Exception:
        terminate_replicas(replicas)
        raise


async def scrape_all_prometheus(
    http_pool: AsyncHTTPPool,
    replica_urls: list[str],
) -> list[dict[str, list[tuple[dict[str, str], float]]]]:
    out: list[dict[str, list[tuple[dict[str, str], float]]]] = []
    for url in replica_urls:
        try:
            code, txt = await http_pool.get_text(f"{url}/metrics", timeout_s=10.0)
            out.append(parse_prometheus_metrics(txt) if code == 200 else {})
        except Exception:
            out.append({})
    return out


async def reset_all_prefix_caches(
    http_pool: AsyncHTTPPool,
    replica_urls: list[str],
) -> None:
    """Clear prefix and multimodal caches across all replicas between controlled batch sweeps."""
    for url in replica_urls:
        try:
            await http_pool.post_json(f"{url}/reset_prefix_cache", {}, timeout_s=15.0)
        except Exception:
            pass


async def run_sweep(
    http_pool: AsyncHTTPPool,
    balancer: LeastInflightBalancer,
    root_pids: list[int],
    served_name: str,
    turns: list[dict[str, Any]],
    image_url_cache: dict[str, str],
    concurrency: int,
    num_requests: int,
    max_tokens: int,
    ignore_eos: bool,
    num_speculative_tokens: int = 3,
    label: str = "",
    server_mode: str = "sglang",
    reset_cache_before: bool = False,
) -> dict[str, Any]:
    """Run an async sweep of `num_requests` bounded by `Semaphore(concurrency)`."""
    replica_urls = [ep.url for ep in balancer.endpoints]
    if reset_cache_before:
        await reset_all_prefix_caches(http_pool, replica_urls)
    pre_prom = await scrape_all_prometheus(http_pool, replica_urls)

    monitor = TelemetryMonitor(http_pool, replica_urls, root_pids, interval_s=1.0)
    monitor.start()

    sem = asyncio.Semaphore(max(1, concurrency))
    t_wall_start = time.monotonic()

    async def _one(req_idx: int) -> StreamRequestResult:
        turn = turns[req_idx % len(turns)]
        img_urls = [image_url_cache[p] for p in (turn.get("image_paths") or []) if p in image_url_cache]
        async with sem:
            ep = balancer.acquire()
            try:
                if server_mode == "sglang":
                    payload: dict[str, Any] = {
                        "text": str(turn.get("prompt_text") or ""),
                        "image_data": img_urls,
                        "normalize": False,
                        "sampling_params": {
                            "temperature": 0.0,
                            "max_new_tokens": int(max_tokens),
                            "ignore_eos": bool(ignore_eos),
                        },
                    }
                    return await http_pool.generate_sglang(
                        url=f"{ep.url}/generate",
                        payload=payload,
                        turn_id=str(turn.get("id") or f"turn-{req_idx}"),
                        bucket=str(turn.get("bucket") or "unknown"),
                        request_idx=req_idx,
                        replica_url=ep.url,
                        fallback_prompt_tokens=int(turn.get("prompt_tokens") or 0),
                    )
                messages = turn_to_chat_messages(turn, img_urls)
                payload = {
                    "model": served_name,
                    "messages": messages,
                    "temperature": 0.0,
                    "max_tokens": int(max_tokens),
                    "ignore_eos": bool(ignore_eos),
                    "skip_special_tokens": False,
                    "stream": True,
                    "stream_options": {"include_usage": True},
                }
                return await http_pool.stream_chat(
                    url=f"{ep.url}/v1/chat/completions",
                    payload=payload,
                    turn_id=str(turn.get("id") or f"turn-{req_idx}"),
                    bucket=str(turn.get("bucket") or "unknown"),
                    request_idx=req_idx,
                    replica_url=ep.url,
                    fallback_prompt_tokens=int(turn.get("prompt_tokens") or 0),
                )
            finally:
                balancer.release(ep)

    tasks = [asyncio.create_task(_one(i)) for i in range(num_requests)]
    req_results = await asyncio.gather(*tasks)
    wall_s = max(1e-6, time.monotonic() - t_wall_start)

    telemetry = await monitor.stop()
    post_prom = await scrape_all_prometheus(http_pool, replica_urls)
    prom_delta = compute_prometheus_delta(
        pre_prom,
        post_prom,
        during_kv_samples=monitor.kv_gauge_samples,
        num_speculative_tokens=num_speculative_tokens,
    )

    agg = aggregate_sweep_metrics(req_results, wall_s=wall_s)
    agg["concurrency"] = concurrency
    agg["ignore_eos"] = ignore_eos
    agg["max_tokens"] = max_tokens
    agg["telemetry"] = telemetry
    agg["prometheus"] = prom_delta

    print(
        f"  [{label}] B={concurrency} N={num_requests} ok={agg['num_succeeded']}/{agg['num_requests']} "
        f"wall={agg['wall_s']:.2f}s node_tok/s={agg['node_output_tok_per_s']:.1f} "
        f"TTFT_p50={_fmt(agg['ttft_ms']['p50'], 'ms', 0)} TPOT_p50={_fmt(agg['tpot_ms']['p50'], 'ms', 2)} "
        f"tau={_fmt(prom_delta['mtp_mean_acceptance_length_tau'], '', 2)} "
        f"KV_peak={_fmt(prom_delta['kv_cache_usage_pct_peak'], '%', 1)}",
        flush=True,
    )
    return agg


async def collect_vllm_parity_logprobs(
    http_pool: AsyncHTTPPool,
    replica_url: str,
    served_name: str,
    parity_turns: list[dict[str, Any]],
    image_url_cache: dict[str, str],
    server_mode: str = "sglang",
) -> dict[str, dict[str, Any]]:
    """Collect exact teacher-forced `prompt_logprobs` on every turn of `parity-fixture-16.json`."""
    out: dict[str, dict[str, Any]] = {}
    for turn in parity_turns:
        tid = str(turn.get("id") or turn.get("request_id"))
        resp_text = str(turn.get("response_text") or "")
        prompt_token_ids = [int(x) for x in (turn.get("prompt_token_ids") or [])]
        out_token_ids = [int(x) for x in (turn.get("output_token_ids") or [])]
        if not resp_text.strip() and not (prompt_token_ids and out_token_ids):
            continue
        img_urls = [image_url_cache[p] for p in (turn.get("image_paths") or []) if p in image_url_cache]

        if server_mode == "sglang":
            tail_n = max(len(out_token_ids) + 16, int(turn.get("completion_tokens") or 0) + 16, 256)
            if prompt_token_ids and out_token_ids:
                req_payload: dict[str, Any] = {
                    "prompt_token_ids": list(prompt_token_ids) + list(out_token_ids),
                    "image_data": img_urls,
                    "normalize": False,
                    "prompt_logprobs": 1,
                    "tail_tokens": tail_n,
                }
                scoring_mode = "exact_prompt_token_ids"
            else:
                prompt_text = str(turn.get("prompt_text") or "")
                eos_suffix = "<|im_end|>" if (out_token_ids and out_token_ids[-1] == 248046) else ""
                full_text = prompt_text + resp_text + eos_suffix
                req_payload = {
                    "text": full_text,
                    "image_data": img_urls,
                    "normalize": False,
                    "prompt_logprobs": 1,
                    "tail_tokens": tail_n,
                }
                scoring_mode = "text_retokenized_fallback"
            code, resp = await http_pool.post_json(
                f"{replica_url}/prompt_logprobs",
                req_payload,
                timeout_s=240.0,
            )
            if code != 200 or not resp.get("ok"):
                out[tid] = {"error": f"HTTP {code}: {resp.get('error', resp)}", "token_ids": [], "logprobs": []}
                continue
            tok_ids, lps, align_diag = extract_sglang_tail_logprobs(
                resp.get("tail_token_ids") or [],
                resp.get("tail_logprobs") or [],
                output_token_ids=out_token_ids,
                fallback_resp_len=int(turn.get("completion_tokens") or len(out_token_ids) or 1),
                return_diagnostics=True,
            )
            match_rate = align_diag.get("token_id_match_rate")
            if match_rate is not None and match_rate < 1.0:
                print(
                    f"  [R5 ALIGN WARN] {served_name} turn={tid} mode={scoring_mode} "
                    f"token_id_match_rate={match_rate:.4f} alignment={align_diag.get('alignment_mode')} "
                    f"best_shift={align_diag.get('best_shift_offset')}",
                    flush=True,
                )
            out[tid] = {
                "prompt_len": int(resp.get("prompt_tokens") or 0),
                "prefix_len": int(resp.get("prompt_tokens") or 0) - len(tok_ids),
                "scoring_mode": scoring_mode,
                "alignment_mode": align_diag.get("alignment_mode"),
                "exact_suffix_matched": align_diag.get("exact_suffix_matched"),
                "token_id_match_rate": match_rate,
                "token_ids": tok_ids,
                "logprobs": lps,
            }
            continue

        prefix_msgs = turn_to_chat_messages(turn, img_urls)
        full_msgs = turn_to_chat_messages(turn, img_urls, append_assistant_response=resp_text)

        # Measure exact prefix length via 1-token prefix call (cached in prefix cache!)
        prefix_len: int | None = None
        try:
            p_code, p_resp = await http_pool.post_json(
                f"{replica_url}/v1/chat/completions",
                {
                    "model": served_name,
                    "messages": prefix_msgs,
                    "temperature": 0.0,
                    "max_tokens": 1,
                },
                timeout_s=180.0,
            )
            if p_code == 200 and isinstance(p_resp.get("usage"), dict):
                prefix_len = int(p_resp["usage"].get("prompt_tokens") or 0) or None
        except Exception:
            prefix_len = None

        code, resp = await http_pool.post_json(
            f"{replica_url}/v1/chat/completions",
            {
                "model": served_name,
                "messages": full_msgs,
                "temperature": 0.0,
                "max_tokens": 1,
                "prompt_logprobs": 1,
                "continue_final_message": True,
                "add_generation_prompt": False,
            },
            timeout_s=240.0,
        )
        if code != 200:
            out[tid] = {"error": f"HTTP {code}: {resp.get('error', '')}", "token_ids": [], "logprobs": []}
            continue

        plp = resp.get("prompt_logprobs")
        if not isinstance(plp, list) or not plp:
            out[tid] = {"error": "Missing prompt_logprobs in vLLM response", "token_ids": [], "logprobs": []}
            continue

        tok_ids, lps = extract_response_prompt_logprobs(
            plp,
            output_token_ids=out_token_ids,
            prefix_len=prefix_len,
            fallback_resp_len=int(turn.get("completion_tokens") or len(out_token_ids) or 1),
        )
        out[tid] = {
            "prompt_len": len(plp),
            "prefix_len": prefix_len,
            "token_ids": tok_ids,
            "logprobs": lps,
        }
    return out


async def run_single_config(
    cfg: RooflineConfig,
    model_path: str,
    replay_turns: list[dict[str, Any]],
    parity_turns: list[dict[str, Any]],
    image_url_cache: dict[str, str],
    batch_sizes: list[int],
    args: argparse.Namespace,
    available_gpus: list[str],
    logs_dir: Path,
    collect_parity: bool,
    run_natural_gui: bool,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Run boot, warmup, controlled sweeps, optional natural GUI pass, and optional R5 logprob probe."""
    served_name = f"qwen4-{cfg.config_id.lower()}"
    entry: dict[str, Any] = {
        "config": cfg.to_dict(),
        "model_path": model_path,
        "status": "error",
        "boot_time_s": None,
        "post_warmup_ram": None,
        "sweeps": {},
        "natural_gui": None,
        "error": None,
    }
    parity_lps: dict[str, dict[str, Any]] = {}
    replicas: list[ReplicaProcess] = []

    print(f"\n=== [{cfg.config_id}] Starting {cfg.label} (model={model_path}) ===", flush=True)
    try:
        async with AsyncHTTPPool(max_connections=max(256, max(batch_sizes) * 4), timeout_s=600.0) as http_pool:
            replicas, boot_time_s = await launch_and_wait_replicas(
                cfg=cfg,
                model_path=model_path,
                served_name=served_name,
                base_port=args.base_port,
                available_gpus=available_gpus,
                cache_base=Path(args.cache_base),
                logs_dir=logs_dir,
                python_exe=args.vllm_python,
                http_pool=http_pool,
                max_model_len=args.max_model_len,
                gpu_memory_utilization=args.gpu_memory_utilization,
                max_num_seqs=args.max_num_seqs,
                limit_mm_image=args.limit_mm_image,
                moe_backend=args.moe_backend,
                disable_custom_all_reduce=args.disable_custom_all_reduce,
                enforce_eager=args.enforce_eager,
                enable_kernel_config_no_flashinfer_autotune=args._use_kernel_config_no_flashinfer,
                boot_timeout_s=args.boot_timeout_s,
                server_mode=args.server_mode,
                serve_script=args.serve_script,
            )
            entry["boot_time_s"] = boot_time_s
            balancer = LeastInflightBalancer([r.url for r in replicas])
            root_pids = [r.proc.pid for r in replicas]

            # Warmup (4 requests)
            print(f"  [{cfg.config_id}] Warming up ({args.warmup_requests} requests)...", flush=True)
            await run_sweep(
                http_pool=http_pool,
                balancer=balancer,
                root_pids=root_pids,
                served_name=served_name,
                turns=replay_turns,
                image_url_cache=image_url_cache,
                concurrency=min(args.warmup_requests, max(cfg.dp, 2)),
                num_requests=args.warmup_requests,
                max_tokens=32,
                ignore_eos=False,
                num_speculative_tokens=cfg.num_speculative_tokens,
                label=f"{cfg.config_id}:warmup",
                server_mode=args.server_mode,
                reset_cache_before=False,
            )
            entry["post_warmup_ram"] = read_host_ram_snapshot(root_pids)
            print(f"  [{cfg.config_id}] Host RAM snapshot: {entry['post_warmup_ram']}", flush=True)

            # Controlled sweep: B_node = 1, 8, 32, 64 (reset prefix/MM cache before each B so sweeps are independent)
            for b in batch_sizes:
                n_reqs = 9 if b == 1 else (max(b, 16) if b < 32 else max(b, 64))
                if args.max_requests_per_sweep > 0:
                    n_reqs = min(n_reqs, args.max_requests_per_sweep)
                sw = await run_sweep(
                    http_pool=http_pool,
                    balancer=balancer,
                    root_pids=root_pids,
                    served_name=served_name,
                    turns=replay_turns,
                    image_url_cache=image_url_cache,
                    concurrency=b,
                    num_requests=n_reqs,
                    max_tokens=args.controlled_max_tokens,
                    ignore_eos=True,
                    num_speculative_tokens=cfg.num_speculative_tokens,
                    label=f"{cfg.config_id}:ctrl",
                    server_mode=args.server_mode,
                    reset_cache_before=True,
                )
                entry["sweeps"][str(b)] = sw

            # Natural GUI pass: ignore_eos=False, max_tokens=512, 16 turns
            if run_natural_gui:
                nat_n = min(args.natural_gui_turns, len(replay_turns))
                nat_c = min(16, nat_n)
                entry["natural_gui"] = await run_sweep(
                    http_pool=http_pool,
                    balancer=balancer,
                    root_pids=root_pids,
                    served_name=served_name,
                    turns=replay_turns[:nat_n],
                    image_url_cache=image_url_cache,
                    concurrency=nat_c,
                    num_requests=nat_n,
                    max_tokens=args.natural_max_tokens,
                    ignore_eos=False,
                    num_speculative_tokens=cfg.num_speculative_tokens,
                    label=f"{cfg.config_id}:natural_gui",
                    server_mode=args.server_mode,
                    reset_cache_before=True,
                )

            # Optional R5 exact prompt_logprobs collection (zero extra reboots!)
            if collect_parity and parity_turns:
                print(
                    f"  [{cfg.config_id}] Collecting R5 prompt_logprobs on {len(parity_turns)} turns...",
                    flush=True,
                )
                parity_lps = await collect_vllm_parity_logprobs(
                    http_pool=http_pool,
                    replica_url=replicas[0].url,
                    served_name=served_name,
                    parity_turns=parity_turns,
                    image_url_cache=image_url_cache,
                    server_mode=args.server_mode,
                )
                ok_turns = sum(1 for v in parity_lps.values() if v.get("logprobs"))
                print(f"  [{cfg.config_id}] R5 prompt_logprobs collected: {ok_turns}/{len(parity_turns)} turns", flush=True)

            entry["status"] = "ok"
    except Exception as exc:
        entry["status"] = "error"
        entry["error"] = f"{type(exc).__name__}: {exc}"
        print(f"  [{cfg.config_id}] ERROR: {entry['error']}", flush=True)
    finally:
        terminate_replicas(replicas)
        clear_info = wait_for_gpus_clear(threshold_mib=500.0, timeout_s=60.0)
        entry["gpu_clear_after"] = clear_info
        print(f"  [{cfg.config_id}] Teardown complete: gpu_clear={clear_info}", flush=True)

    return entry, parity_lps


async def run_lora_smoke_gate(
    base_cfg: RooflineConfig,
    model_path: str,
    replay_turns: list[dict[str, Any]],
    image_url_cache: dict[str, str],
    args: argparse.Namespace,
    available_gpus: list[str],
    logs_dir: Path,
) -> dict[str, Any]:
    """Run the 2-minute R5 `--enable-lora --max-lora-rank 64 --max-loras 2` multimodal boot + 2-request smoke test."""
    lora_cfg = make_lora_smoke_config(base_cfg, max_lora_rank=64, max_loras=2)
    served_name = "qwen4-lora-smoke"
    result: dict[str, Any] = {
        "status": "FAIL",
        "base_config_id": base_cfg.config_id,
        "config": lora_cfg.to_dict(),
        "model_path": model_path,
        "boot_time_s": None,
        "requests_total": 2,
        "requests_ok": 0,
        "samples": [],
        "error": None,
    }
    replicas: list[ReplicaProcess] = []
    print(f"\n=== [R5_LORA] Starting --enable-lora smoke on {lora_cfg.label} ===", flush=True)
    try:
        async with AsyncHTTPPool(max_connections=32, timeout_s=240.0) as http_pool:
            replicas, boot_time_s = await launch_and_wait_replicas(
                cfg=lora_cfg,
                model_path=model_path,
                served_name=served_name,
                base_port=args.base_port,
                available_gpus=available_gpus,
                cache_base=Path(args.cache_base),
                logs_dir=logs_dir,
                python_exe=args.vllm_python,
                http_pool=http_pool,
                max_model_len=args.max_model_len,
                gpu_memory_utilization=args.gpu_memory_utilization,
                max_num_seqs=min(args.max_num_seqs, 32),
                limit_mm_image=args.limit_mm_image,
                moe_backend=args.moe_backend,
                disable_custom_all_reduce=args.disable_custom_all_reduce,
                enforce_eager=args.enforce_eager,
                enable_kernel_config_no_flashinfer_autotune=args._use_kernel_config_no_flashinfer,
                boot_timeout_s=min(args.boot_timeout_s, 360.0),
                server_mode=args.server_mode,
                serve_script=args.serve_script,
            )
            result["boot_time_s"] = boot_time_s

            for i in range(2):
                turn = replay_turns[i % len(replay_turns)]
                img_urls = [image_url_cache[p] for p in (turn.get("image_paths") or []) if p in image_url_cache]
                t0 = time.monotonic()
                if args.server_mode == "sglang":
                    code, resp = await http_pool.post_json(
                        f"{replicas[0].url}/generate",
                        {
                            "text": str(turn.get("prompt_text") or ""),
                            "image_data": img_urls,
                            "normalize": False,
                            "sampling_params": {
                                "temperature": 0.0,
                                "max_new_tokens": 64,
                            },
                        },
                        timeout_s=180.0,
                    )
                    dt = round(time.monotonic() - t0, 3)
                    if code == 200 and str(resp.get("text") or "").strip():
                        txt = str(resp.get("text") or "").strip()
                        result["requests_ok"] += 1
                        result["samples"].append({
                            "turn_id": turn.get("id"),
                            "latency_s": dt,
                            "text_preview": txt[:200],
                            "usage": resp.get("meta_info", {}),
                        })
                    else:
                        result["samples"].append({"turn_id": turn.get("id"), "error": f"HTTP {code}: {resp}"})
                    continue

                messages = turn_to_chat_messages(turn, img_urls)
                code, resp = await http_pool.post_json(
                    f"{replicas[0].url}/v1/chat/completions",
                    {
                        "model": served_name,
                        "messages": messages,
                        "temperature": 0.0,
                        "max_tokens": 64,
                        "skip_special_tokens": False,
                    },
                    timeout_s=180.0,
                )
                dt = round(time.monotonic() - t0, 3)
                if code == 200 and resp.get("choices"):
                    msg = resp["choices"][0].get("message") or {}
                    txt = (msg.get("content") or msg.get("reasoning_content") or "").strip()
                    if txt:
                        result["requests_ok"] += 1
                    result["samples"].append({
                        "turn_id": turn.get("id"),
                        "latency_s": dt,
                        "text_preview": txt[:200],
                        "usage": resp.get("usage", {}),
                    })
                else:
                    result["samples"].append({"turn_id": turn.get("id"), "error": f"HTTP {code}: {resp}"})

            if result["requests_ok"] == 2:
                result["status"] = "PASS"
            else:
                result["error"] = f"Only {result['requests_ok']}/2 multimodal requests succeeded"
    except Exception as exc:
        result["status"] = "FAIL"
        result["error"] = f"{type(exc).__name__}: {exc}"
        print(f"  [R5_LORA] FAIL: {result['error']}", flush=True)
    finally:
        terminate_replicas(replicas)
        result["gpu_clear_after"] = wait_for_gpus_clear(threshold_mib=500.0, timeout_s=60.0)
        print(f"  [R5_LORA] Finished: status={result['status']}", flush=True)
    return result


# ---------------------------------------------------------------------------
# Optional Isolated PyTorch `transformers` BF16 Reference (R5)
# ---------------------------------------------------------------------------

def _run_pytorch_ref_worker(
    model_path: str,
    parity_fixture_path: Path,
    max_turns: int,
    output_path: Path,
) -> int:
    """Subprocess entrypoint for optional PyTorch transformers BF16 teacher-forced logprobs."""
    res: dict[str, Any] = {
        "status": "skipped",
        "transformers_version": None,
        "turns": {},
        "reason": None,
    }
    try:
        import transformers

        tv = str(getattr(transformers, "__version__", "0.0.0"))
        res["transformers_version"] = tv
        if parse_semver_tuple(tv) < (5, 26, 0):
            res["status"] = "skipped"
            res["reason"] = f"transformers {tv} < 5.26.0 required for qwen4_moe HF reference"
            output_path.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
            return 0

        import torch
        import torch.nn.functional as F
        from PIL import Image
        from transformers import AutoModelForImageTextToText, AutoProcessor

        fixture = json.loads(parity_fixture_path.read_text(encoding="utf-8"))
        turns = (fixture.get("turns") or [])[:max_turns]
        processor = AutoProcessor.from_pretrained(model_path, local_files_only=True, trust_remote_code=True)
        model = AutoModelForImageTextToText.from_pretrained(
            model_path,
            dtype=torch.bfloat16,
            device_map="auto",
            local_files_only=True,
            trust_remote_code=True,
        )
        model.eval()
        first_device = next(model.parameters()).device

        for turn in turns:
            tid = str(turn.get("id") or turn.get("request_id"))
            resp_text = str(turn.get("response_text") or "")
            if not resp_text.strip():
                continue
            pil_images = [Image.open(p).convert("RGB") for p in (turn.get("image_paths") or [])]
            prompt_text = str(turn.get("prompt_text") or "")
            full_text = prompt_text + resp_text

            prefix_inputs = processor(
                text=prompt_text,
                images=pil_images if pil_images else None,
                return_tensors="pt",
                padding=False,
                truncation=False,
            )
            full_inputs = processor(
                text=full_text,
                images=pil_images if pil_images else None,
                return_tensors="pt",
                padding=False,
                truncation=False,
            )
            prefix_len = int(prefix_inputs["input_ids"].shape[-1])
            full_len = int(full_inputs["input_ids"].shape[-1])
            resp_ids = full_inputs["input_ids"][0, prefix_len:].tolist()
            if not resp_ids:
                continue
            resp_len = len(resp_ids)
            batch = {k: (v.to(first_device) if hasattr(v, "to") else v) for k, v in full_inputs.items()}
            with torch.no_grad():
                logits = model(**batch, logits_to_keep=resp_len + 1, use_cache=False).logits[:, :-1, :].float()
                log_p = F.log_softmax(logits, dim=-1)
                target = torch.tensor(resp_ids, dtype=torch.long, device=log_p.device).view(1, -1, 1)
                lps = log_p.gather(-1, target).squeeze(0).squeeze(-1).cpu().tolist()
            res["turns"][tid] = {
                "prompt_len": full_len,
                "prefix_len": prefix_len,
                "token_ids": [int(x) for x in resp_ids],
                "logprobs": [float(x) for x in lps],
            }

        res["status"] = "ok" if res["turns"] else "error"
        if not res["turns"]:
            res["reason"] = "No parity turns scored"
    except Exception as exc:
        res["status"] = "error"
        res["reason"] = f"{type(exc).__name__}: {exc}"

    output_path.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    return 0


def run_optional_pytorch_ref_subprocess(
    python_exe: str,
    model_bf16: str,
    parity_fixture_path: Path,
    max_turns: int,
    out_dir: Path,
) -> dict[str, Any]:
    """Run optional PyTorch BF16 reference in an isolated subprocess so all GPU/CPU RAM is freed on exit."""
    tmp_out = out_dir / "r5-pytorch-ref-raw.json"
    cmd = [
        python_exe,
        str(Path(__file__).resolve()),
        "--internal-pytorch-ref",
        "--model-bf16",
        model_bf16,
        "--parity-fixture",
        str(parity_fixture_path),
        "--r5-pytorch-max-turns",
        str(max_turns),
        "--internal-out",
        str(tmp_out),
    ]
    print(f"\n=== [R5_PYTORCH] Probing optional PyTorch transformers BF16 ref (max_turns={max_turns}) ===", flush=True)
    try:
        proc = subprocess.run(cmd, timeout=600, capture_output=True, text=True, check=False)
        if tmp_out.is_file():
            data = json.loads(tmp_out.read_text(encoding="utf-8"))
        else:
            data = {
                "status": "error",
                "reason": f"Subprocess rc={proc.returncode}: {(proc.stderr or proc.stdout)[-800:]}",
                "turns": {},
            }
    except Exception as exc:
        data = {"status": "error", "reason": f"{type(exc).__name__}: {exc}", "turns": {}}
    finally:
        wait_for_gpus_clear(threshold_mib=500.0, timeout_s=60.0)
    print(f"  [R5_PYTORCH] status={data.get('status')} reason={data.get('reason')}", flush=True)
    return data


# ---------------------------------------------------------------------------
# Main Orchestration
# ---------------------------------------------------------------------------

def _save_outputs(results: dict[str, Any], out_dir: Path) -> None:
    results["hypotheses"] = evaluate_hypotheses(results)
    json_path = out_dir / "roofline-results.json"
    md_path = out_dir / "roofline-report.md"
    json_path.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    md_path.write_text(render_roofline_report(results), encoding="utf-8")


async def run_suite(args: argparse.Namespace) -> int:
    out_dir = Path(args.output_dir)
    logs_dir = out_dir / "logs"
    out_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    replay_fixture = json.loads(Path(args.replay_fixture).read_text(encoding="utf-8"))
    replay_turns: list[dict[str, Any]] = replay_fixture.get("turns") or []
    if not replay_turns:
        raise RuntimeError(f"Replay fixture {args.replay_fixture} contains 0 turns")

    parity_turns: list[dict[str, Any]] = []
    if args.parity_fixture and Path(args.parity_fixture).is_file():
        parity_fixture = json.loads(Path(args.parity_fixture).read_text(encoding="utf-8"))
        parity_turns = parity_fixture.get("turns") or []

    # Auto-size --limit-mm-image to at least the max images per turn in our fixtures
    max_imgs = max((len(t.get("image_paths") or []) for t in replay_turns + parity_turns), default=1)
    args.limit_mm_image = max(args.limit_mm_image, max_imgs, 1)

    print(
        f"Preloading PNG screenshots for {len(replay_turns)} replay turns + {len(parity_turns)} parity turns...",
        flush=True,
    )
    image_url_cache = preload_image_data_urls(replay_turns + parity_turns)
    print(f"Cached {len(image_url_cache)} unique PNG data URLs.", flush=True)

    available_gpus = detect_visible_gpus()
    if args.server_mode == "openai":
        supported_flags = detect_supported_vllm_flags(args.vllm_python)
        args._use_kernel_config_no_flashinfer = "--kernel-config" in supported_flags
    else:
        args._use_kernel_config_no_flashinfer = False
    print(
        f"Server mode={args.server_mode} (serve_script={args.serve_script}) | "
        f"--kernel-config={args._use_kernel_config_no_flashinfer}",
        flush=True,
    )
    batch_sizes = [int(x) for x in args.batch_sizes]
    requested_configs = list(args.configs)

    results: dict[str, Any] = {
        "meta": {
            "created_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "hostname": os.uname().nodename if hasattr(os, "uname") else "unknown",
            "gpu_summary": query_gpu_summary(),
            "visible_gpus": available_gpus,
            "model_bf16": args.model_bf16,
            "model_fp8": args.model_fp8,
            "replay_fixture": str(args.replay_fixture),
            "replay_fixture_count": len(replay_turns),
            "replay_fixture_source": replay_fixture.get("source", "unknown"),
            "parity_fixture": str(args.parity_fixture) if args.parity_fixture else None,
            "parity_fixture_count": len(parity_turns),
            "batch_sizes": batch_sizes,
            "controlled_max_tokens": args.controlled_max_tokens,
            "natural_max_tokens": args.natural_max_tokens,
        },
        "configs": {},
        "winners": {},
        "hypotheses": {},
        "r5": {},
    }

    parity_store: dict[str, dict[str, dict[str, Any]]] = {}

    # 1. Run base configs C1-C5 (as requested)
    for cid in ("C1", "C2", "C3", "C4", "C5"):
        if cid not in requested_configs:
            continue
        cfg = BASE_CONFIGS[cid]
        model_path = args.model_bf16 if cfg.precision == "bf16" else args.model_fp8
        entry, plps = await run_single_config(
            cfg=cfg,
            model_path=model_path,
            replay_turns=replay_turns,
            parity_turns=parity_turns,
            image_url_cache=image_url_cache,
            batch_sizes=batch_sizes,
            args=args,
            available_gpus=available_gpus,
            logs_dir=logs_dir,
            collect_parity=bool(args.run_r5 and parity_turns),
            run_natural_gui=True,
        )
        results["configs"][cid] = entry
        if plps:
            parity_store[cid] = plps
        _save_outputs(results, out_dir)

    # 2. Select BF16 (C1-C3) and FP8 (C4-C5) winners by highest B=32 node tok/s
    bf16_winner, bf16_reason = select_topology_winner(
        results["configs"],
        candidate_ids=["C1", "C2", "C3"],
        target_batch=32,
        override=args.m1_base,
        fallback="C3",
    )
    fp8_winner, fp8_reason = select_topology_winner(
        results["configs"],
        candidate_ids=["C4", "C5"],
        target_batch=32,
        override=args.m2_base,
        fallback="C5",
    )
    results["winners"] = {
        "bf16": bf16_winner,
        "bf16_reason": bf16_reason,
        "fp8": fp8_winner,
        "fp8_reason": fp8_reason,
    }
    print(f"\n=== Selected Winners: BF16={bf16_winner} ({bf16_reason}) | FP8={fp8_winner} ({fp8_reason}) ===", flush=True)
    _save_outputs(results, out_dir)

    # 3. Run M1 (Winning BF16 + MTP k=3) and M2 (Winning FP8 + MTP k=3)
    for mtp_id, winner_id, model_path in [
        ("M1", bf16_winner, args.model_bf16),
        ("M2", fp8_winner, args.model_fp8),
    ]:
        if mtp_id not in requested_configs or not winner_id:
            continue
        mtp_cfg = make_mtp_config(mtp_id, BASE_CONFIGS[winner_id], num_speculative_tokens=3)
        need_parity = bool(
            args.run_r5
            and parity_turns
            and not any(BASE_CONFIGS[k].precision == mtp_cfg.precision for k in parity_store if k in BASE_CONFIGS)
        )
        entry, plps = await run_single_config(
            cfg=mtp_cfg,
            model_path=model_path,
            replay_turns=replay_turns,
            parity_turns=parity_turns,
            image_url_cache=image_url_cache,
            batch_sizes=batch_sizes,
            args=args,
            available_gpus=available_gpus,
            logs_dir=logs_dir,
            collect_parity=need_parity,
            run_natural_gui=True,
        )
        results["configs"][mtp_id] = entry
        if plps:
            parity_store[mtp_id] = plps
        _save_outputs(results, out_dir)

    # 4. R5 Logprob Parity Analysis + Optional PyTorch BF16 Reference + --enable-lora Smoke
    if args.run_r5:
        r5: dict[str, Any] = {}
        # Prefer winning BF16 / FP8 parity logprobs, falling back to any collected BF16 / FP8 config
        bf16_par_id = bf16_winner if bf16_winner in parity_store else next(
            (k for k in ("C3", "C2", "C1", "M1") if k in parity_store), None
        )
        fp8_par_id = fp8_winner if fp8_winner in parity_store else next(
            (k for k in ("C5", "C4", "M2") if k in parity_store), None
        )
        r5["bf16_parity_config"] = bf16_par_id
        r5["fp8_parity_config"] = fp8_par_id

        # Persist raw collected logprobs for offline post-hoc inspection
        if parity_store:
            (out_dir / "r5-vllm-prompt-logprobs.json").write_text(
                json.dumps(parity_store, indent=2) + "\n", encoding="utf-8"
            )

        if bf16_par_id and fp8_par_id:
            r5["vllm_bf16_vs_fp8"] = compare_turn_logprob_maps(
                parity_store[bf16_par_id], parity_store[fp8_par_id], tis_cap=args.tis_cap
            )
            print(
                f"\n=== [R5] vLLM {bf16_par_id} vs {fp8_par_id} Parity: "
                f"{json.dumps(r5['vllm_bf16_vs_fp8']['aggregate'])} ===",
                flush=True,
            )

        # Self-consistency check: BF16 teacher-forced prefill prompt_logprobs vs live R1/R2 decode output_logprobs
        if bf16_par_id and parity_turns:
            live_decode_map = {
                str(t.get("id") or t.get("request_id")): {
                    "token_ids": [int(x) for x in (t.get("output_token_ids") or [])],
                    "logprobs": [float(x) for x in (t.get("output_logprobs") or [])],
                }
                for t in parity_turns
                if t.get("output_logprobs")
            }
            if live_decode_map:
                r5["vllm_bf16_prefill_vs_live_decode"] = compare_turn_logprob_maps(
                    parity_store[bf16_par_id], live_decode_map, tis_cap=args.tis_cap
                )
                print(
                    f"=== [R5] {bf16_par_id} Prefill vs R1/R2 Live Decode Parity: "
                    f"{json.dumps(r5['vllm_bf16_prefill_vs_live_decode']['aggregate'])} ===",
                    flush=True,
                )

        # Within-precision topology parity (bonus diagnostic when multiple configs ran)
        topo_checks: dict[str, Any] = {}
        if "C2" in parity_store and "C3" in parity_store:
            topo_checks["bf16_C2_vs_C3"] = compare_turn_logprob_maps(
                parity_store["C2"], parity_store["C3"], tis_cap=args.tis_cap
            )["aggregate"]
        if "C1" in parity_store and "C3" in parity_store:
            topo_checks["bf16_C1_vs_C3"] = compare_turn_logprob_maps(
                parity_store["C1"], parity_store["C3"], tis_cap=args.tis_cap
            )["aggregate"]
        if "C4" in parity_store and "C5" in parity_store:
            topo_checks["fp8_C4_vs_C5"] = compare_turn_logprob_maps(
                parity_store["C4"], parity_store["C5"], tis_cap=args.tis_cap
            )["aggregate"]
        if topo_checks:
            r5["within_precision_topology_parity"] = topo_checks

        # Optional PyTorch transformers BF16 reference (up to 8 turns)
        if not args.skip_pytorch_ref and args.parity_fixture and Path(args.parity_fixture).is_file():
            pt_raw = run_optional_pytorch_ref_subprocess(
                python_exe=args.vllm_python,
                model_bf16=args.model_bf16,
                parity_fixture_path=Path(args.parity_fixture),
                max_turns=args.r5_pytorch_max_turns,
                out_dir=out_dir,
            )
            pt_summary: dict[str, Any] = {
                "status": pt_raw.get("status"),
                "transformers_version": pt_raw.get("transformers_version"),
                "reason": pt_raw.get("reason"),
                "turns_scored": len(pt_raw.get("turns") or {}),
            }
            if pt_raw.get("status") == "ok" and bf16_par_id and bf16_par_id in parity_store:
                pt_summary["vs_vllm_bf16"] = compare_turn_logprob_maps(
                    pt_raw["turns"], parity_store[bf16_par_id], tis_cap=args.tis_cap
                )
            if pt_raw.get("status") == "ok" and fp8_par_id and fp8_par_id in parity_store:
                pt_summary["vs_vllm_fp8"] = compare_turn_logprob_maps(
                    pt_raw["turns"], parity_store[fp8_par_id], tis_cap=args.tis_cap
                )
            r5["pytorch_bf16_ref"] = pt_summary

        # 2-minute --enable-lora smoke test on winning config
        if not args.skip_lora_smoke:
            lora_base_id = args.lora_base or bf16_winner or "C3"
            lora_base_cfg = BASE_CONFIGS[lora_base_id]
            lora_model = args.model_bf16 if lora_base_cfg.precision == "bf16" else args.model_fp8
            r5["lora_smoke"] = await run_lora_smoke_gate(
                base_cfg=lora_base_cfg,
                model_path=lora_model,
                replay_turns=replay_turns,
                image_url_cache=image_url_cache,
                args=args,
                available_gpus=available_gpus,
                logs_dir=logs_dir,
            )

        results["r5"] = r5
        _save_outputs(results, out_dir)

    print(
        f"\n=== Benchmark complete! Outputs written to:\n"
        f"  JSON:   {out_dir / 'roofline-results.json'}\n"
        f"  Report: {out_dir / 'roofline-report.md'} ===",
        flush=True,
    )
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-bf16", default="/pscratch/sd/u/YOUR_NERSC_USER/g1-qwen4/models/Qwen4-35B-A3B")
    parser.add_argument("--model-fp8", default="/pscratch/sd/u/YOUR_NERSC_USER/g1-qwen4/models/Qwen4-35B-A3B-FP8")
    parser.add_argument("--replay-fixture", default="")
    parser.add_argument("--parity-fixture", default="")
    parser.add_argument("--output-dir", default="")
    parser.add_argument("--configs", nargs="+", default=["C1", "C2", "C3", "C4", "C5", "M1", "M2"])
    parser.add_argument("--batch-sizes", nargs="+", type=int, default=DEFAULT_BATCH_SIZES)
    parser.add_argument("--m1-base", choices=["C1", "C2", "C3"], default=None)
    parser.add_argument("--m2-base", choices=["C4", "C5"], default=None)
    parser.add_argument("--lora-base", choices=["C1", "C2", "C3", "C4", "C5"], default=None)
    parser.add_argument("--run-r5", action="store_true")
    parser.add_argument("--skip-pytorch-ref", action="store_true")
    parser.add_argument("--skip-lora-smoke", action="store_true")
    parser.add_argument("--r5-pytorch-max-turns", type=int, default=8)
    parser.add_argument("--tis-cap", type=float, default=2.0)
    parser.add_argument("--warmup-requests", type=int, default=4)
    parser.add_argument("--controlled-max-tokens", type=int, default=256)
    parser.add_argument("--natural-max-tokens", type=int, default=512)
    parser.add_argument("--natural-gui-turns", type=int, default=16)
    parser.add_argument("--max-requests-per-sweep", type=int, default=0, help="Optional cap for fast dry-runs.")
    parser.add_argument("--max-model-len", type=int, default=32768)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    parser.add_argument("--max-num-seqs", type=int, default=128)
    parser.add_argument("--limit-mm-image", type=int, default=4)
    parser.add_argument("--moe-backend", default="auto")
    parser.add_argument("--disable-custom-all-reduce", action="store_true")
    parser.add_argument("--enforce-eager", action="store_true")
    parser.add_argument("--base-port", type=int, default=DEFAULT_BASE_PORT)
    parser.add_argument("--boot-timeout-s", type=float, default=600.0)
    parser.add_argument("--cache-base", default="/tmp/vllm-qwen4-roofline")
    parser.add_argument("--vllm-python", default=sys.executable)
    parser.add_argument("--server-mode", choices=["sglang", "openai"], default="sglang")
    parser.add_argument(
        "--serve-script",
        default=str(Path(__file__).resolve().with_name("serve_qwen4_vllm.py")),
    )
    # Internal subprocess mode for isolated PyTorch BF16 reference
    parser.add_argument("--internal-pytorch-ref", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--internal-out", default="", help=argparse.SUPPRESS)
    return parser


def main() -> int:
    parser = build_arg_parser()
    args = parser.parse_args()

    if args.internal_pytorch_ref:
        return _run_pytorch_ref_worker(
            model_path=args.model_bf16,
            parity_fixture_path=Path(args.parity_fixture),
            max_turns=args.r5_pytorch_max_turns,
            output_path=Path(args.internal_out),
        )

    if not args.replay_fixture or not args.output_dir:
        parser.error("--replay-fixture and --output-dir are required")

    return asyncio.run(run_suite(args))


if __name__ == "__main__":
    raise SystemExit(main())
