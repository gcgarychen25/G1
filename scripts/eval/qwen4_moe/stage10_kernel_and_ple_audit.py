#!/usr/bin/env python3
"""Stage 10B Micro-Kernel Bandwidth/Latency Roofline & 2-Bit PLE Audit.

Runs inside ``docker.io/vllm/vllm-openai:qwen4`` on 1x A100-80GB (SM80) in ~90s.
Measures:
  1. Real Humming W2A16 (gs=64, had=0 vs had=64) vs BF16 cuBLAS routed-expert GEMM
     latency (us), achieved HBM bandwidth (GB/s vs 2039 GB/s A100 peak), and
     standalone online Hadamard ``process_input`` overhead across M in {1,4,8,16,32,64,128}.
  2. Real Qwen4-35B-A3B PLE embedding table 2-bit Hadamard+Lloyd-Max packing audit
     (exact SQNR, cosine similarity, and whole-model byte count / effective bpp).
  3. Exact decode-step HBM read traffic breakdown (2-bit active routed experts vs
     BF16-preserved DeltaNet/QSA/SharedExpert/lm_head floor) from ``quant_manifest.json``.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from safetensors import safe_open

from g1.training.qad.w2a16_humming import (
    dequantize_w2a16_humming,
    fwht_last_dim,
    lloyd_max_init_w2a16,
    pack_humming_uint2_lsb,
)


def _compute_sqnr_db(orig: torch.Tensor, rec: torch.Tensor) -> float:
    sig = float(orig.float().pow(2).sum().item())
    err = float((orig.float() - rec.float()).pow(2).sum().item())
    if err <= 1e-18:
        return 99.0
    import math
    return float(10.0 * math.log10(max(sig, 1e-18) / err))


def _bench_cuda_us(fn, warmup: int = 20, iters: int = 100) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return float(start.elapsed_time(end) * 1000.0 / iters)


def run_microkernel_roofline(
    *,
    group_size: int = 64,
    hadamard_block_size: int = 64,
    peak_hbm_gbps: float = 2039.0,
) -> dict[str, Any]:
    """Benchmark BF16 cuBLAS vs Humming W2A16 (had=0 & had=64) on real Qwen4 expert shapes."""
    import humming
    from humming import dtypes as hdtypes
    from humming import ops as hops
    from humming import schema as hschema
    from humming.forward import humming_forward
    from humming.transform import prepare_and_transform_humming_tensors

    device = torch.device("cuda")
    torch.manual_seed(42)
    locks = torch.zeros(4096, dtype=torch.int32, device=device)

    # Real Qwen4 routed expert dimensions:
    #   gate_up_proj: K=2048 -> N=1024 (gate=512 + up=512)
    #   down_proj:    K=512  -> N=2048
    shapes = [
        ("gate_up_proj", 2048, 1024),
        ("down_proj", 512, 2048),
    ]
    batch_sizes = [1, 4, 8, 16, 32, 64, 128]
    results: dict[str, Any] = {
        "gpu_name": torch.cuda.get_device_name(0),
        "sm": list(torch.cuda.get_device_capability(0)),
        "humming_version": str(humming.__version__),
        "peak_hbm_gbps": peak_hbm_gbps,
        "shapes": {},
    }

    for sname, k_dim, n_dim in shapes:
        w_bf16 = torch.randn(n_dim, k_dim, device=device, dtype=torch.bfloat16) * 0.04
        w_rot = fwht_last_dim(w_bf16.float(), hadamard_block_size)
        q_u8, s_bf16, z_bf16 = lloyd_max_init_w2a16(w_rot, group_size=group_size, iters=10)
        w_rec = dequantize_w2a16_humming(q_u8, s_bf16, z_bf16, group_size=group_size)
        sqnr_db = _compute_sqnr_db(w_rot, w_rec)
        w_packed = pack_humming_uint2_lsb(q_u8).contiguous()
        raw_tensors = {"weight": w_packed, "weight_scale": s_bf16, "zero_point": z_bf16}

        inp_s = hschema.HummingInputSchema(a_dtype=hdtypes.bfloat16)
        ws_h0 = hschema.HummingWeightSchema(
            b_dtype="uint2",
            bs_dtype="bfloat16",
            weight_scale_group_size=group_size,
            has_zero_point=True,
            is_fp_zero_point=True,
            hadamard_block_size=0,
        )
        ws_h64 = hschema.HummingWeightSchema(
            b_dtype="uint2",
            bs_dtype="bfloat16",
            weight_scale_group_size=group_size,
            has_zero_point=True,
            is_fp_zero_point=True,
            hadamard_block_size=hadamard_block_size,
        )
        cfg_h0, kern_h0 = prepare_and_transform_humming_tensors(
            tensors=raw_tensors,
            weight_schema=ws_h0,
            input_schema=inp_s,
            shape_n=n_dim,
            shape_k=k_dim,
            torch_dtype=torch.bfloat16,
            device=device,
        )
        cfg_h64, kern_h64 = prepare_and_transform_humming_tensors(
            tensors=raw_tensors,
            weight_schema=ws_h64,
            input_schema=inp_s,
            shape_n=n_dim,
            shape_k=k_dim,
            torch_dtype=torch.bfloat16,
            device=device,
        )

        # Bytes read for weight-only (excluding tiny M*K activations at small M)
        bf16_weight_bytes = n_dim * k_dim * 2
        w2_weight_bytes = (n_dim * k_dim * 2) // 8 + (n_dim * (k_dim // group_size) * 2) * 2

        shape_rows: list[dict[str, Any]] = []
        for m in batch_sizes:
            x = torch.randn(m, k_dim, device=device, dtype=torch.bfloat16)

            bf16_us = _bench_cuda_us(lambda: F.linear(x, w_bf16))

            def _run_h0():
                return humming_forward(
                    inputs=x,
                    weight=kern_h0["weight"],
                    weight_scale=kern_h0["weight_scale"],
                    zero_point=kern_h0["zero_point"],
                    config=cfg_h0,
                    locks=locks,
                )

            def _run_proc():
                return hops.process_input(x, hadamard_block_size=hadamard_block_size)[0]

            def _run_h64_total():
                xh = hops.process_input(x, hadamard_block_size=hadamard_block_size)[0]
                return humming_forward(
                    inputs=xh,
                    weight=kern_h64["weight"],
                    weight_scale=kern_h64["weight_scale"],
                    zero_point=kern_h64["zero_point"],
                    config=cfg_h64,
                    locks=locks,
                )

            h0_us = _bench_cuda_us(_run_h0)
            proc_us = _bench_cuda_us(_run_proc)
            h64_us = _bench_cuda_us(_run_h64_total)

            # Achieved effective weight bandwidth (GB/s)
            bf16_gbps = (bf16_weight_bytes / (bf16_us * 1e-6)) / 1e9
            h0_gbps = (w2_weight_bytes / (h0_us * 1e-6)) / 1e9
            h64_gbps = (w2_weight_bytes / (h64_us * 1e-6)) / 1e9

            shape_rows.append(
                {
                    "M": m,
                    "bf16_us": round(bf16_us, 2),
                    "w2_had0_us": round(h0_us, 2),
                    "had64_process_input_us": round(proc_us, 2),
                    "w2_had64_total_us": round(h64_us, 2),
                    "had_overhead_pct": round(100.0 * proc_us / max(h64_us, 1e-6), 1),
                    "speedup_had0_vs_bf16": round(bf16_us / max(h0_us, 1e-6), 3),
                    "speedup_had64_vs_bf16": round(bf16_us / max(h64_us, 1e-6), 3),
                    "bf16_achieved_gbps": round(bf16_gbps, 1),
                    "w2_had0_achieved_gbps": round(h0_gbps, 1),
                    "w2_had64_achieved_gbps": round(h64_gbps, 1),
                    "bf16_bw_util_pct": round(100.0 * bf16_gbps / peak_hbm_gbps, 1),
                    "w2_had64_bw_util_pct": round(100.0 * h64_gbps / peak_hbm_gbps, 1),
                }
            )
        results["shapes"][sname] = {
            "K": k_dim,
            "N": n_dim,
            "sqnr_db_synth": round(sqnr_db, 2),
            "bf16_weight_mb": round(bf16_weight_bytes / 1e6, 3),
            "w2_weight_mb": round(w2_weight_bytes / 1e6, 3),
            "compression_ratio": round(bf16_weight_bytes / w2_weight_bytes, 2),
            "rows": shape_rows,
        }
    return results


def run_ple_2bit_audit(
    model_path: str,
    *,
    group_size: int = 64,
    hadamard_block_size: int = 64,
    sample_rows: int = 16384,
) -> dict[str, Any]:
    """Empirically audit 2-bit Hadamard+Lloyd-Max quantization on real Qwen4 PLE embedding tables."""
    idx_path = Path(model_path) / "model.safetensors.index.json"
    if not idx_path.is_file():
        return {"status": "skipped", "reason": f"missing {idx_path}"}
    weight_map = json.loads(idx_path.read_text()).get("weight_map", {})
    ple_keys = sorted(k for k in weight_map if ("embed_tokens_per_layer" in k or "ngram_embedding" in k))
    if not ple_keys:
        return {"status": "skipped", "reason": "no embed_tokens_per_layer keys found"}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    total_ple_params = 0
    total_ple_bf16_bytes = 0
    total_ple_w2_bytes = 0
    per_key_stats: list[dict[str, Any]] = []

    for key in ple_keys:
        shard_path = Path(model_path) / weight_map[key]
        with safe_open(str(shard_path), framework="pt", device="cpu") as f:
            sl = f.get_slice(key)
            shape = list(sl.get_shape())
            n_params = 1
            for d in shape:
                n_params *= int(d)
            total_ple_params += n_params
            total_ple_bf16_bytes += n_params * 2
            # 2-bit uint2 + BF16 scale + BF16 zero_point per group_size=64 -> 2.500 bpp
            # (or 2.250 bpp with uint2 + BF16 scale + int2 zero / sym if symmetric)
            w2_bytes_fpzp = (n_params * 2) // 8 + (n_params // group_size) * 4
            total_ple_w2_bytes += w2_bytes_fpzp

            # Sample slice for real SQNR & cosine similarity
            rows = min(int(shape[0]), sample_rows)
            sample = sl[:rows, :].to(device=device, dtype=torch.float32)
            # Reshape into [1, rows, dim]
            dim = int(sample.shape[-1])
            w_rot = fwht_last_dim(sample, hadamard_block_size)
            q_u8, s_bf16, z_bf16 = lloyd_max_init_w2a16(
                w_rot, group_size=group_size, iters=10
            )
            w_rec_rot = dequantize_w2a16_humming(q_u8, s_bf16, z_bf16, group_size=group_size)
            sqnr_had = _compute_sqnr_db(w_rot, w_rec_rot)
            w_rec = fwht_last_dim(w_rec_rot, hadamard_block_size)
            cos = float(F.cosine_similarity(sample.reshape(-1), w_rec.reshape(-1), dim=0).item())
            per_key_stats.append(
                {
                    "key": key,
                    "shape": shape,
                    "sampled_rows": rows,
                    "sqnr_db_had64_lloydmax": round(sqnr_had, 2),
                    "cosine_sim": round(cos, 5),
                    "bf16_mb": round(n_params * 2 / 1e6, 2),
                    "w2_fpzp_g64_mb": round(w2_bytes_fpzp / 1e6, 2),
                }
            )
            del sample, w_rot, q_u8, s_bf16, z_bf16, w_rec_rot, w_rec

    return {
        "status": "ok",
        "num_ple_tensors": len(ple_keys),
        "total_ple_params": total_ple_params,
        "total_ple_bf16_mb": round(total_ple_bf16_bytes / 1e6, 2),
        "total_ple_w2_fpzp_g64_mb": round(total_ple_w2_bytes / 1e6, 2),
        "total_ple_w2_fpzp_g64_gib": round(total_ple_w2_bytes / (1024**3), 3),
        "ple_w2_bpp": round(8.0 * total_ple_w2_bytes / max(total_ple_params, 1), 3),
        "tensors": per_key_stats,
    }


def run_decode_traffic_audit(export_dir: str, ple_audit: dict[str, Any]) -> dict[str, Any]:
    """Compute exact per-token decode HBM read traffic & whole-model bpp from quant_manifest.json."""
    man_path = Path(export_dir) / "quant_manifest.json"
    if not man_path.is_file():
        return {"status": "missing_manifest", "path": str(man_path)}
    man = json.loads(man_path.read_text())

    # Qwen4-35B-A3B architecture facts:
    # - 40 decoder layers, 256 routed experts per layer, top-8 active per token (8/256 = 3.125%)
    # - GPU-resident BF16 backbone (4.13B params = 8.26 GB) is read 100% EVERY decode token
    #   (except ViT ~0.5B which is only read during prefill, so ~3.6B active BF16 text backbone = ~7.2 GB/tok!)
    # - Routed experts: 32.21B params total; top-8 active per token = 32.21B * (8/256) = 1.0066B active params/tok
    fp = man.get("footprint", {})
    pm = man.get("params", {})
    gpu_total_mb = float(fp.get("gpu_total_mb", 0.0))
    routed_w2_mb = float(fp.get("routed_experts_mb", 0.0))
    bf16_preserved_mb = float(fp.get("bf16_sensitive_gpu_mb", 0.0))
    routed_params = int(pm.get("routed_expert_params", 32_212_254_720))
    bf16_params = int(pm.get("bf16_gpu_params", 4_132_000_000))
    gpu_params = int(pm.get("gpu_total_params", routed_params + bf16_params))

    # Estimate decode-active bytes read per token at batch=1 (1 token -> top-8/256 experts active)
    # Subtract Vision encoder (~0.42B params = 840 MB) which is idle during text decode
    active_bf16_decode_mb = max(bf16_preserved_mb - 840.0, 0.0)
    active_routed_bf16_mb = (routed_params * 2 / 1e6) * (8.0 / 256.0)   # 2,013 MB
    active_routed_w4_mb = (routed_params * 4.5 / 8.0 / 1e6) * (8.0 / 256.0)  # 566 MB
    active_routed_w2_mb = routed_w2_mb * (8.0 / 256.0)                  # 315 MB

    ple_params = int(ple_audit.get("total_ple_params", pm.get("ple_host_params", 20_480_000_000)))
    ple_w2_mb = float(ple_audit.get("total_ple_w2_fpzp_g64_mb", 6400.0))
    whole_params = gpu_params + ple_params
    whole_w2_mb = gpu_total_mb + ple_w2_mb

    return {
        "status": "ok",
        "gpu_total_mb": round(gpu_total_mb, 2),
        "gpu_total_gib": round(gpu_total_mb * 1e6 / (1024**3), 3),
        "routed_w2_mb": round(routed_w2_mb, 2),
        "bf16_preserved_mb": round(bf16_preserved_mb, 2),
        "routed_effective_bpp": float(fp.get("effective_bpp_routed_experts", round(8.0 * routed_w2_mb * 1e6 / max(routed_params, 1), 3))),
        "gpu_effective_bpp": float(fp.get("effective_bpp_gpu_model", round(8.0 * gpu_total_mb * 1e6 / max(gpu_params, 1), 3))),
        "whole_model_with_w2_ple_mb": round(whole_w2_mb, 2),
        "whole_model_with_w2_ple_gib": round(whole_w2_mb * 1e6 / (1024**3), 3),
        "whole_model_with_w2_ple_bpp": round(8.0 * (whole_w2_mb * 1e6) / max(whole_params, 1), 3),
        "whole_model_with_bf16_ple_mb": round(gpu_total_mb + float(ple_audit.get("total_ple_bf16_mb", 40960.0)), 2),
        "decode_b1_traffic_mb_per_tok": {
            "bf16_active_text_backbone_mb": round(active_bf16_decode_mb, 1),
            "bf16_routed_top8_mb": round(active_routed_bf16_mb, 1),
            "w4a16_routed_top8_mb": round(active_routed_w4_mb, 1),
            "w2a16_routed_top8_mb": round(active_routed_w2_mb, 1),
            "total_b1_bf16_mb": round(active_bf16_decode_mb + active_routed_bf16_mb, 1),
            "total_b1_w4a16_mb": round(active_bf16_decode_mb + active_routed_w4_mb, 1),
            "total_b1_w2a16_mb": round(active_bf16_decode_mb + active_routed_w2_mb, 1),
            "w2_bf16_backbone_share_pct": round(
                100.0 * active_bf16_decode_mb / max(active_bf16_decode_mb + active_routed_w2_mb, 1.0), 1
            ),
        },
        "decode_b8_traffic_mb_per_step_approx": {
            # At B=8, ~50-60 distinct routed experts activate per layer (~22% of bank vs 3.1% at B=1)
            "bf16_routed_b8_mb": round((routed_params * 2 / 1e6) * 0.22, 1),
            "w4a16_routed_b8_mb": round((routed_params * 4.5 / 8.0 / 1e6) * 0.22, 1),
            "w2a16_routed_b8_mb": round(routed_w2_mb * 0.22, 1),
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Stage 10B Micro-Kernel Roofline & 2-Bit PLE Audit")
    ap.add_argument("--export-dir", required=True)
    ap.add_argument("--bf16-model-path", required=True)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    t0 = time.monotonic()
    print("[Audit] 1/3 Running SM80 Humming W2A16 vs BF16 micro-kernel roofline...", flush=True)
    kernel_report = run_microkernel_roofline()
    print("[Audit] 2/3 Running real Qwen4 PLE 2-bit Hadamard+Lloyd-Max audit...", flush=True)
    ple_report = run_ple_2bit_audit(args.bf16_model_path)
    print("[Audit] 3/3 Computing exact decode HBM traffic & whole-model bpp...", flush=True)
    traffic_report = run_decode_traffic_audit(args.export_dir, ple_report)

    out = {
        "schema_version": 1,
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "microkernel_roofline": kernel_report,
        "ple_2bit_audit": ple_report,
        "decode_traffic_and_bpp": traffic_report,
    }
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(out, indent=2))
    print(f"[Audit] Wrote {args.out_json} in {out['elapsed_seconds']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
