#!/usr/bin/env python3
"""Stage 9B Single-GPU Consumer-Class Edge Serving Benchmark for Qwen4-35B-A3B W4A16 vs BF16.

Runs one isolated vLLM TP=1 profile per invocation (so GPU memory & host RAM are measured cleanly
from cold start with zero cross-profile residual allocations) on real 1920x1080 OSWorld states.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import statistics
import subprocess
import time
from typing import Any

from PIL import Image


def _query_gpu0_mem_mib() -> dict[str, float]:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--id=0",
                "--query-gpu=memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=10,
        ).strip()
        used, tot = [float(x.strip()) for x in out.split(",")[:2]]
        return {"gpu0_used_mib": used, "gpu0_total_mib": tot, "gpu0_used_gib": round(used / 1024.0, 2)}
    except Exception:
        return {"gpu0_used_mib": -1.0, "gpu0_total_mib": -1.0, "gpu0_used_gib": -1.0}


def _query_host_ram_gib() -> dict[str, float]:
    try:
        info: dict[str, float] = {}
        for line in Path("/proc/meminfo").read_text().splitlines():
            parts = line.split()
            if len(parts) >= 2 and parts[0].rstrip(":") in {"MemTotal", "MemAvailable"}:
                info[parts[0].rstrip(":")] = float(parts[1]) / (1024.0 * 1024.0)
        tot = info.get("MemTotal", 0.0)
        avail = info.get("MemAvailable", 0.0)
        return {"ram_total_gib": round(tot, 2), "ram_used_gib": round(max(tot - avail, 0.0), 2)}
    except Exception:
        return {"ram_total_gib": -1.0, "ram_used_gib": -1.0}


def _load_prompts(source_jsonl: Path, images_dir: Path, limit: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with source_jsonl.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            ep = json.loads(line)
            turns = ep.get("turns") if isinstance(ep.get("turns"), list) else [ep]
            for t in turns:
                pt = str(t.get("prompt_text") or "")
                shas = list(t.get("image_sha256s") or [])
                if not pt or not shas:
                    continue
                img_path = images_dir / f"{shas[0]}.png"
                if not img_path.is_file():
                    continue
                rows.append(
                    {
                        "task_id": str(ep.get("task_id", "")),
                        "domain": str(ep.get("domain", "unknown")),
                        "prompt_text": pt,
                        "image_path": str(img_path),
                    }
                )
                if len(rows) >= limit:
                    return rows
    return rows


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Stage 9B Single-GPU (TP=1) Edge Serving Benchmark")
    p.add_argument("--profile-name", required=True)
    p.add_argument("--model-path", required=True)
    p.add_argument("--source-jsonl", required=True)
    p.add_argument("--images-dir", required=True)
    p.add_argument("--out-json", required=True)
    p.add_argument("--tp", type=int, default=1)
    p.add_argument("--mtp-tokens", type=int, default=3)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.40)
    p.add_argument("--max-model-len", type=int, default=16384)
    p.add_argument("--max-num-seqs", type=int, default=32)
    p.add_argument("--max-tokens", type=int, default=256)
    p.add_argument("--b1-turns", type=int, default=12)
    p.add_argument("--batch-sizes", default="1,4,8,16")
    args = p.parse_args(argv)

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    batch_sizes = [int(x.strip()) for x in str(args.batch_sizes).split(",") if x.strip()]
    max_needed = max(int(args.b1_turns), max(batch_sizes) * 2)
    prompts = _load_prompts(Path(args.source_jsonl), Path(args.images_dir), limit=max_needed)
    if len(prompts) < max(batch_sizes):
        raise RuntimeError(f"Loaded only {len(prompts)} prompts, need at least {max(batch_sizes)}")

    ram_before = _query_host_ram_gib()
    gpu_before = _query_gpu0_mem_mib()

    from vllm import LLM, SamplingParams

    llm_kwargs: dict[str, Any] = {
        "model": str(args.model_path),
        "dtype": "auto",
        "trust_remote_code": True,
        "tensor_parallel_size": int(args.tp),
        "max_model_len": int(args.max_model_len),
        "max_num_seqs": int(args.max_num_seqs),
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

    result: dict[str, Any] = {
        "schema_version": 1,
        "profile_name": args.profile_name,
        "model_path": args.model_path,
        "tp": int(args.tp),
        "mtp_tokens": int(args.mtp_tokens),
        "gpu_memory_utilization": float(args.gpu_memory_utilization),
        "simulated_vram_cap_gib": round(float(args.gpu_memory_utilization) * 80.0, 1),
        "max_model_len": int(args.max_model_len),
        "max_num_seqs": int(args.max_num_seqs),
        "max_tokens": int(args.max_tokens),
        "status": "RUNNING",
    }

    t_boot0 = time.monotonic()
    try:
        llm = LLM(**llm_kwargs)
    except Exception as exc:
        result["status"] = "BOOT_FAILED"
        result["error"] = f"{type(exc).__name__}: {exc}"
        result["gpu_after_fail"] = _query_gpu0_mem_mib()
        result["ram_after_fail"] = _query_host_ram_gib()
        out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(result, indent=2), flush=True)
        return 0

    boot_s = round(time.monotonic() - t_boot0, 2)
    gpu_loaded = _query_gpu0_mem_mib()
    ram_loaded = _query_host_ram_gib()

    sp = SamplingParams(
        temperature=0.0,
        top_p=1.0,
        max_tokens=int(args.max_tokens),
        seed=42,
        skip_special_tokens=False,
        spaces_between_special_tokens=False,
    )

    def _run_batch(items: list[dict[str, Any]]) -> tuple[float, int, int]:
        opened = []
        payload = []
        try:
            for it in items:
                im = Image.open(it["image_path"]).convert("RGB")
                opened.append(im)
                payload.append({"prompt": it["prompt_text"], "multi_modal_data": {"image": im}})
            t0 = time.monotonic()
            outs = llm.generate(payload, sp, use_tqdm=False)
            dt = time.monotonic() - t0
            in_tok = sum(len(o.prompt_token_ids) for o in outs)
            out_tok = sum(len(o.outputs[0].token_ids) for o in outs)
            return dt, in_tok, out_tok
        finally:
            for im in opened:
                im.close()

    # Warmup 2 single-turn 1920x1080 calls so CUDA graphs & Triton JIT are hot.
    _run_batch(prompts[:2])

    peak_gpu_gib = gpu_loaded["gpu0_used_gib"]
    peak_ram_gib = ram_loaded["ram_used_gib"]
    bench_by_bs: dict[str, Any] = {}

    for bs in batch_sizes:
        if bs == 1:
            turn_dts: list[float] = []
            turn_tps: list[float] = []
            tot_in = 0
            tot_out = 0
            for idx in range(int(args.b1_turns)):
                dt, n_in, n_out = _run_batch([prompts[idx % len(prompts)]])
                turn_dts.append(dt)
                tot_in += n_in
                tot_out += n_out
                if n_out > 0 and dt > 0:
                    turn_tps.append(n_out / dt)
                gnow = _query_gpu0_mem_mib()
                rnow = _query_host_ram_gib()
                peak_gpu_gib = max(peak_gpu_gib, gnow["gpu0_used_gib"])
                peak_ram_gib = max(peak_ram_gib, rnow["ram_used_gib"])
            tot_dt = sum(turn_dts)
            bench_by_bs["B1"] = {
                "batch_size": 1,
                "num_turns": len(turn_dts),
                "total_prompt_tokens": tot_in,
                "total_output_tokens": tot_out,
                "mean_output_tokens": round(tot_out / max(len(turn_dts), 1), 1),
                "mean_turn_latency_s": round(tot_dt / max(len(turn_dts), 1), 3),
                "p50_turn_latency_s": round(statistics.median(turn_dts), 3),
                "p90_turn_latency_s": round(sorted(turn_dts)[min(len(turn_dts) - 1, int(0.9 * len(turn_dts)))], 3),
                "interactive_e2e_tok_per_s": round(tot_out / max(tot_dt, 1e-6), 2),
                "mean_ms_per_output_token_incl_prefill": round(1000.0 * tot_dt / max(tot_out, 1), 2),
            }
        else:
            # 2 consecutive batches of size `bs` for steady-state aggregate throughput
            n_batches = 2 if len(prompts) >= bs * 2 else 1
            tot_dt = 0.0
            tot_in = 0
            tot_out = 0
            for bi in range(n_batches):
                chunk = prompts[bi * bs : (bi + 1) * bs]
                dt, n_in, n_out = _run_batch(chunk)
                tot_dt += dt
                tot_in += n_in
                tot_out += n_out
                gnow = _query_gpu0_mem_mib()
                rnow = _query_host_ram_gib()
                peak_gpu_gib = max(peak_gpu_gib, gnow["gpu0_used_gib"])
                peak_ram_gib = max(peak_ram_gib, rnow["ram_used_gib"])
            bench_by_bs[f"B{bs}"] = {
                "batch_size": bs,
                "num_turns": bs * n_batches,
                "total_prompt_tokens": tot_in,
                "total_output_tokens": tot_out,
                "total_seconds": round(tot_dt, 2),
                "aggregate_tok_per_s": round(tot_out / max(tot_dt, 1e-6), 2),
                "turns_per_min": round(60.0 * (bs * n_batches) / max(tot_dt, 1e-6), 1),
            }

    result.update(
        {
            "status": "PASS",
            "boot_seconds": boot_s,
            "gpu0_before": gpu_before,
            "gpu0_loaded": gpu_loaded,
            "peak_gpu0_used_gib": round(peak_gpu_gib, 2),
            "ram_before": ram_before,
            "ram_loaded": ram_loaded,
            "ram_delta_gib": round(max(peak_ram_gib - ram_before["ram_used_gib"], 0.0), 2),
            "peak_ram_used_gib": round(peak_ram_gib, 2),
            "benchmarks": bench_by_bs,
        }
    )
    out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
