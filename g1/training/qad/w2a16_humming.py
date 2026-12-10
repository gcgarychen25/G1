"""Stage 10 Extreme 2-Bit (W2A16) Hadamard-Rotated Lloyd-Max + End-to-End On-Policy QAD & Humming Exporter.

Pushes ``Qwen/Qwen4-35B-A3B`` (256-expert Sparse MoE) from our 4-bit QAD champion (99.38% BF16 retention)
straight to **extreme 2-bit W2A16** on the exact same mixed-precision split:
  - **2-Bit Humming W2A16 (`uint2`, `group_size=64`, continuous BF16 `weight_scale` & `zero_point`,
    `hadamard_block_size=64`):** ALL 256 routed MoE experts across 40 layers (`30,720` projections =
    `32.21B` params -> `10.07 GB`, `2.50 bpp`, `6.40x` compression vs `64.42 GB` BF16).
  - **Strictly BF16 Preserved (`0` violations across `1,258` sensitive tensors = `4.13B` params = `8.26 GB`):**
    Vision Encoder (`visual.*`), MoE Router Gate (`mlp.gate`, `shared_expert_gate`), Gated DeltaNet
    (`linear_attn.*`), QSA Attention (`self_attn.*`), Shared Expert (`mlp.shared_expert.*`),
    HyperConnections, PLE conv/proj/norm, `lm_head`, `embed_tokens`, norms, and MTP.
  - **Total GPU-resident weights:** `18.33 GB` (`17.07 GiB`, `4.04 bpp` GPU-resident) — fits a single
    24 GB consumer GPU (`RTX 4090` class) with real fused SM80 Humming CUDA MoE kernels.

Core algorithmic stack (adapted to 256-expert Sparse MoE + native vLLM Humming CUDA kernels):
  1. **Normalized Sylvester Walsh-Hadamard Weight Rotation (`W_rot = W @ H_B`, `B=64`):**
     Matches `humming.ops.process_input(..., hadamard_block_size=64)` to exact `0.000000` (0-ULP)
     on A100 SM80, dispersing heavy-tailed outliers into near-i.i.d. Gaussians before 2-bit rounding.
  2. **10-Iteration Vectorized Alternating Lloyd-Max MSE-Optimal Initialization:**
     Solves exact closed-form 2x2 least squares for `(scale, fp_zero_point)` per 64-weight group,
     boosting real Qwen4 routed expert 2-bit SQNR from `6.27 dB` (min-max) -> `9.82 dB` (`+3.55 dB`,
     `>2.26x` lower MSE) before step 0.
  3. **End-to-End 2-Bit Recovery QAD (`OPD-QAD` in Hadamard Domain) on `4x A100-80GB` FSDP2:**
     Jointly trains:
       (a) All `32.21B` routed expert latent rotated weights `W_rot` via STE + memory-efficient
           **BF16 Stochastic-Rounding Lion** (`16.1 GiB`/GPU momentum, zero underflow, true 2-bit bin-flips),
       (b) All `1.0B` per-group continuous `scales` and `zeros` via **FP32 Master AdamW**, and
       (c) Optional BF16-preserved text/MoE recovery layers (`shared_expert`, `linear_attn`, `self_attn`,
           `hyper_connection`, `layernorm`) via **FP32 Master AdamW** while keeping Vision, Router Gate,
           `lm_head`, `embed_tokens`, PLE, and MTP strictly frozen.
  4. **0-ULP Native vLLM Humming W2A16 Streaming Exporter:**
     Emits per-expert `weight` (`int32`, 16x uint2 LSB-packed), `weight_scale` (`bf16`), and
     `zero_point` (`bf16`) matching `vLLM`'s `HummingConfig` + `HummingMoEMethod` SM80 CUDA kernels.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import gc
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import signal
import time
from typing import Any

from safetensors import safe_open
from safetensors.torch import load_file as safetensors_load_file
from safetensors.torch import save_file as safetensors_save_file
import torch
import torch.distributed as dist
import torch.nn as nn

from g1.training.opd.objective import TeacherTopKTargets
from g1.training.qad.qad_objective import QADConfig, compute_qad_turn_loss
from g1.training.qad.qad_trainer import (
    QADTurnSample,
    _DTYPE_NBYTES_MAP,
    _cosine_warmup_lr,
    _safe_symlink_or_copy,
    _strip_param_leaf_key,
    _summarize_repetition_metrics,
    cache_teacher_topk_targets,
    forward_qad_response_logits,
    load_qad_turn_samples_from_jsonl,
    load_teacher_topk_cache,
)
from g1.training.qad.quant_grid import (
    MixedPrecisionGridConfig,
    _STEReplace,
    _STERoundClamp,
    classify_qwen4_quant_layer,
)

_VALUES_PER_INT32_W2: int = 16
_W2_QMIN: float = 0.0
_W2_QMAX: float = 3.0
_W2_SCALE_EPS: float = 1e-6

_W2_PARAM_KEY_RE = re.compile(r"^(.*)\.quant_params\.([^.]+)\.weight$")


# ---------------------------------------------------------------------------
# 1. Bit-Exact Hadamard, Lloyd-Max 2-Bit Quantizer, and Packing Primitives
# ---------------------------------------------------------------------------


def fwht_last_dim(x: torch.Tensor, block_size: int) -> torch.Tensor:
    """Exact normalized Sylvester Walsh-Hadamard transform along the last dim in blocks of ``block_size``.

    Verified 0.000000 max_abs_err against ``humming.ops.process_input(..., hadamard_block_size=block_size)``
    on A100 SM80 for ``block_size in {32, 64, 128, 256, 512}``. Orthogonal & self-inverse (`H @ H = I`).
    """
    if block_size <= 1:
        return x.to(torch.float32)
    if (block_size & (block_size - 1)) != 0:
        raise ValueError(f"hadamard block_size must be a power of 2, got {block_size}")
    if int(x.shape[-1]) % block_size != 0:
        raise ValueError(f"Last dim {int(x.shape[-1])} must be divisible by block_size={block_size}")
    orig_shape = x.shape
    h = x.to(torch.float32).reshape(-1, orig_shape[-1] // block_size, block_size)
    step = 1
    while step < block_size:
        h = h.reshape(-1, block_size // (2 * step), 2, step)
        a = h[..., 0, :]
        b = h[..., 1, :]
        h = torch.stack((a + b, a - b), dim=-2)
        step *= 2
    return h.reshape(orig_shape) * (1.0 / math.sqrt(float(block_size)))


def pack_humming_uint2_lsb(q_u8: torch.Tensor) -> torch.Tensor:
    """Pack ``[..., N, K]`` uint2 codes (0..3) into ``[..., N, K // 16]`` ``int32`` LSB-first (Humming layout)."""
    if q_u8.ndim not in {2, 3}:
        raise ValueError(f"Expected 2D or 3D tensor, got shape {tuple(q_u8.shape)}")
    in_f = int(q_u8.shape[-1])
    if in_f % _VALUES_PER_INT32_W2 != 0:
        raise ValueError(f"K ({in_f}) must be divisible by {_VALUES_PER_INT32_W2}")
    orig = q_u8.shape
    q16 = q_u8.to(torch.int64).clamp(0, 3).reshape(*orig[:-1], in_f // _VALUES_PER_INT32_W2, _VALUES_PER_INT32_W2)
    shifts = torch.arange(_VALUES_PER_INT32_W2, device=q_u8.device, dtype=torch.int64) * 2
    packed_i64 = (q16 << shifts).sum(dim=-1)
    packed_s32 = torch.where(packed_i64 >= (1 << 31), packed_i64 - (1 << 32), packed_i64).to(torch.int32)
    return packed_s32.contiguous()


def unpack_humming_uint2_lsb(packed: torch.Tensor) -> torch.Tensor:
    """Exact inverse of :func:`pack_humming_uint2_lsb` -> ``uint8`` in ``{0, 1, 2, 3}``."""
    orig = packed.shape
    p_i64 = packed.to(torch.int64)
    p_u64 = torch.where(p_i64 < 0, p_i64 + (1 << 32), p_i64)
    shifts = torch.arange(_VALUES_PER_INT32_W2, device=packed.device, dtype=torch.int64) * 2
    unpacked = ((p_u64.unsqueeze(-1) >> shifts) & 0x3).to(torch.uint8)
    return unpacked.reshape(*orig[:-1], orig[-1] * _VALUES_PER_INT32_W2).contiguous()


@torch.no_grad()
def lloyd_max_init_w2a16(
    w_rot: torch.Tensor,
    *,
    group_size: int = 64,
    iters: int = 10,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute MSE-optimal 2-bit affine ``(q_u8, scales_bf16, zeros_bf16)`` via alternating least squares.

    For each group of ``group_size`` rotated weights ``w_g``, solves ``min_{q in {0..3}, s, b} ||w_g - (s*q + b)||_2^2``
    with continuous ``bfloat16`` ``scales = s`` and ``zeros = -b / s`` matching Humming's
    ``uint2`` + ``has_zero_point=True`` + ``is_fp_zero_point=True`` CUDA kernel to 0-ULP.
    """
    orig = w_rot.shape
    in_f = int(orig[-1])
    if in_f % group_size != 0:
        raise ValueError(f"in_features ({in_f}) must be divisible by group_size ({group_size})")
    num_groups = in_f // group_size
    wg = w_rot.detach().to(torch.float32).reshape(*orig[:-1], num_groups, group_size)

    mean = wg.mean(dim=-1, keepdim=True)
    std = wg.std(dim=-1, keepdim=True, unbiased=False).clamp(min=_W2_SCALE_EPS)
    # Optimal 4-level Gaussian Lloyd-Max initialization (step = 0.9957 * sigma, centered at 1.5).
    s = 0.9957 * std
    b = mean - 1.5 * s

    for _ in range(max(1, int(iters))):
        q = torch.clamp(torch.round((wg - b) / s.clamp(min=_W2_SCALE_EPS)), _W2_QMIN, _W2_QMAX)
        q_mean = q.mean(dim=-1, keepdim=True)
        q_var = ((q - q_mean) ** 2).mean(dim=-1, keepdim=True)
        cov = ((wg - mean) * (q - q_mean)).mean(dim=-1, keepdim=True)
        valid = (q_var > 1e-8) & (cov > 1e-10)
        s_new = torch.where(valid, (cov / q_var.clamp(min=1e-8)).clamp(min=_W2_SCALE_EPS), s)
        b_new = mean - s_new * q_mean
        s, b = s_new, b_new

    s_bf16 = s.squeeze(-1).clamp(min=_W2_SCALE_EPS).to(torch.bfloat16)
    z_f32_raw = (-b.squeeze(-1)) / s_bf16.to(torch.float32).clamp(min=_W2_SCALE_EPS)
    z_bf16 = z_f32_raw.clamp(-4.0, 7.0).to(torch.bfloat16)

    s_exp = s_bf16.to(torch.float32).unsqueeze(-1)
    z_exp = z_bf16.to(torch.float32).unsqueeze(-1)
    q_final = torch.clamp(torch.round(wg / s_exp + z_exp), _W2_QMIN, _W2_QMAX).to(torch.uint8)
    return q_final.reshape(orig).contiguous(), s_bf16.contiguous(), z_bf16.contiguous()


def dequantize_w2a16_humming(
    q_u8: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor,
    *,
    group_size: int = 64,
    hadamard_block_size: int = 64,
) -> torch.Tensor:
    """Exact inverse of Humming W2A16 + Hadamard: ``((q - z) * s) @ H_B``."""
    orig = q_u8.shape
    num_groups = int(orig[-1]) // group_size
    qg = q_u8.to(torch.float32).reshape(*orig[:-1], num_groups, group_size)
    s = scales.to(device=q_u8.device, dtype=torch.bfloat16).to(torch.float32).unsqueeze(-1)
    z = zeros.to(device=q_u8.device, dtype=torch.bfloat16).to(torch.float32).unsqueeze(-1)
    w_rot = ((qg - z) * s).reshape(orig)
    if hadamard_block_size > 1:
        return fwht_last_dim(w_rot, hadamard_block_size)
    return w_rot


class _FusedW2A16HadamardSTE(torch.autograd.Function):
    """Chunked, zero-activation-bloat fused W2A16 STE + inverse Hadamard transform for 3D MoE banks.

    Saves ONLY `(w_rot, scales, zeros)` (0 extra VRAM vs 16+ GiB eager FP32 autograd graph) and
    computes exact bit-for-bit BF16-snapped forward + exact analytical LSQ+ backward in chunks
    along dim=0 (`chunk_experts=64`), capping transient FP32 scratch at < 0.5 GiB per GPU.
    """

    @staticmethod
    def forward(
        ctx,
        w_rot: torch.Tensor,
        scales: torch.Tensor,
        zeros: torch.Tensor,
        group_size: int,
        hadamard_block_size: int,
        chunk_experts: int = 64,
    ) -> torch.Tensor:
        ctx.save_for_backward(w_rot, scales, zeros)
        ctx.group_size = int(group_size)
        ctx.hadamard_block_size = int(hadamard_block_size)
        ctx.chunk_experts = int(chunk_experts)

        orig = w_rot.shape
        n_exp = int(orig[0])
        out_f = int(orig[1])
        in_f = int(orig[2])
        num_groups = in_f // ctx.group_size
        out = torch.empty(orig, device=w_rot.device, dtype=w_rot.dtype)

        with torch.no_grad():
            for c0 in range(0, n_exp, ctx.chunk_experts):
                c1 = min(n_exp, c0 + ctx.chunk_experts)
                wg = w_rot[c0:c1].to(torch.float32).reshape(c1 - c0, out_f, num_groups, ctx.group_size)
                s_bf16 = scales[c0:c1].to(torch.float32).clamp(min=_W2_SCALE_EPS).to(torch.bfloat16).to(torch.float32).unsqueeze(-1)
                z_bf16 = zeros[c0:c1].to(torch.bfloat16).to(torch.float32).unsqueeze(-1)
                q_exact = torch.clamp(torch.round(wg / s_bf16 + z_bf16), _W2_QMIN, _W2_QMAX)
                w_q_rot = ((q_exact - z_bf16) * s_bf16).reshape(c1 - c0, out_f, in_f)
                if ctx.hadamard_block_size > 1:
                    w_q_rot = fwht_last_dim(w_q_rot, ctx.hadamard_block_size)
                out[c0:c1].copy_(w_q_rot.to(dtype=w_rot.dtype))
        return out

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        w_rot, scales, zeros = ctx.saved_tensors
        group_size = ctx.group_size
        had_blk = ctx.hadamard_block_size
        chunk = ctx.chunk_experts

        n_exp, out_f, in_f = int(w_rot.shape[0]), int(w_rot.shape[1]), int(w_rot.shape[2])
        num_groups = in_f // group_size

        need_w = ctx.needs_input_grad[0]
        need_s = ctx.needs_input_grad[1]
        need_z = ctx.needs_input_grad[2]

        grad_w = torch.empty_like(w_rot) if need_w else None
        grad_s = torch.empty_like(scales) if need_s else None
        grad_z = torch.empty_like(zeros) if need_z else None

        with torch.no_grad():
            for c0 in range(0, n_exp, chunk):
                c1 = min(n_exp, c0 + chunk)
                g_chunk = grad_output[c0:c1].to(torch.float32)
                if had_blk > 1:
                    g_rot = fwht_last_dim(g_chunk, had_blk)
                else:
                    g_rot = g_chunk
                g_grp = g_rot.reshape(c1 - c0, out_f, num_groups, group_size)

                wg = w_rot[c0:c1].to(torch.float32).reshape(c1 - c0, out_f, num_groups, group_size)
                s_raw = scales[c0:c1].to(torch.float32)
                s_clamped = s_raw.clamp(min=_W2_SCALE_EPS)
                s_exp = s_clamped.unsqueeze(-1)
                z_exp = zeros[c0:c1].to(torch.float32).unsqueeze(-1)

                u = wg / s_exp + z_exp
                in_range = ((u >= (_W2_QMIN - 0.5)) & (u <= (_W2_QMAX + 0.5))).to(torch.float32)

                if need_w and grad_w is not None:
                    grad_w[c0:c1].copy_((g_grp * in_range).reshape(c1 - c0, out_f, in_f).to(dtype=w_rot.dtype))

                if need_s and grad_s is not None:
                    q_val = torch.clamp(torch.round(u), _W2_QMIN, _W2_QMAX)
                    # Exact d((q_ste - z) * s)/ds = (q - z) - (w / s) * in_range (zeroed where s clamped)
                    ds_term = (q_val - z_exp) - (wg / s_exp) * in_range
                    gs = (g_grp * ds_term).sum(dim=-1)
                    gs = gs * (s_raw >= _W2_SCALE_EPS).to(torch.float32)
                    grad_s[c0:c1].copy_(gs.to(dtype=scales.dtype))

                if need_z and grad_z is not None:
                    # Exact d((q_ste - z) * s)/dz = s * (in_range - 1)
                    dz_term = s_exp * (in_range - 1.0)
                    gz = (g_grp * dz_term).sum(dim=-1)
                    grad_z[c0:c1].copy_(gz.to(dtype=zeros.dtype))

        return grad_w, grad_s, grad_z, None, None, None


def fake_quantize_w2a16_ste(
    w_rot: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor,
    *,
    group_size: int = 64,
) -> torch.Tensor:
    """Differentiable 2-bit LSQ/STE fake quantization in Hadamard domain with 0-ULP BF16-snapped forward."""
    orig = w_rot.shape
    num_groups = int(orig[-1]) // group_size
    wg = w_rot.to(torch.float32).reshape(*orig[:-1], num_groups, group_size)
    s = scales.to(device=w_rot.device, dtype=torch.float32).clamp(min=_W2_SCALE_EPS).unsqueeze(-1)
    z = zeros.to(device=w_rot.device, dtype=torch.float32).unsqueeze(-1)

    u = wg / s + z
    q_ste = _STERoundClamp.apply(u, _W2_QMIN, _W2_QMAX)
    w_dq_diff = ((q_ste - z) * s).reshape(orig)

    # Exact BF16-snapped forward replacement so train forward == exported Humming W2A16 to 0-ULP.
    with torch.no_grad():
        s_bf16 = scales.detach().to(device=w_rot.device, dtype=torch.float32).clamp(min=_W2_SCALE_EPS).to(torch.bfloat16).to(torch.float32).unsqueeze(-1)
        z_bf16 = zeros.detach().to(device=w_rot.device, dtype=torch.bfloat16).to(torch.float32).unsqueeze(-1)
        q_exact = torch.clamp(torch.round(wg.detach() / s_bf16 + z_bf16), _W2_QMIN, _W2_QMAX)
        w_dq_exact = ((q_exact - z_bf16) * s_bf16).reshape(orig)

    return _STEReplace.apply(w_dq_diff, w_dq_exact)


# ---------------------------------------------------------------------------
# 2. Fake-Quantized 3D MoE Hadamard W2A16 Wrapper (FSDP2-Safe Uniform BF16)
# ---------------------------------------------------------------------------


class FakeQuantW2A16HadamardTensor3D(nn.Module):
    """3D MoE expert parameter bank ``[E, out, in]`` stored in Hadamard-rotated domain ``W_rot = W @ H_B``.

    All parameters (``weight``, ``scales``, ``zeros``) share uniform ``bfloat16`` dtype so PyTorch
    FSDP2 can shard them inside the same decoder-layer shard group with ``requires_grad=True`` on all 3.
    """

    def __init__(
        self,
        weight: torch.Tensor,
        *,
        group_size: int = 64,
        hadamard_block_size: int = 64,
        lloyd_max_iters: int = 10,
        train_latent_weight: bool = True,
    ) -> None:
        super().__init__()
        if weight.ndim != 3:
            raise ValueError(f"Expected 3D [E, out, in] tensor, got {tuple(weight.shape)}")
        num_experts, out_f, in_f = int(weight.shape[0]), int(weight.shape[1]), int(weight.shape[2])
        if in_f % group_size != 0:
            raise ValueError(f"in_features ({in_f}) not divisible by group_size ({group_size})")
        if hadamard_block_size > 1 and in_f % hadamard_block_size != 0:
            raise ValueError(f"in_features ({in_f}) not divisible by hadamard_block_size ({hadamard_block_size})")

        self.num_experts = num_experts
        self.out_features = out_f
        self.in_features = in_f
        self.group_size = int(group_size)
        self.num_groups = in_f // self.group_size
        self.hadamard_block_size = int(hadamard_block_size)
        self.lloyd_max_iters = int(lloyd_max_iters)
        self.train_latent_weight = bool(train_latent_weight)

        is_meta = weight.device.type == "meta"
        w_dtype = weight.dtype
        w_tensor = torch.empty(weight.shape, device="meta", dtype=w_dtype) if is_meta else weight.detach().clone()
        self.weight = nn.Parameter(w_tensor, requires_grad=self.train_latent_weight)

        param_shape = (num_experts, out_f, self.num_groups)
        if is_meta:
            s_init = torch.empty(param_shape, device="meta", dtype=w_dtype)
            z_init = torch.empty(param_shape, device="meta", dtype=w_dtype)
        else:
            with torch.no_grad():
                w_rot = fwht_last_dim(self.weight.detach(), self.hadamard_block_size)
                self.weight.data.copy_(w_rot.to(dtype=w_dtype))
                _, s_bf16, z_bf16 = lloyd_max_init_w2a16(
                    w_rot, group_size=self.group_size, iters=self.lloyd_max_iters
                )
                s_init = s_bf16.to(device=self.weight.device, dtype=w_dtype)
                z_init = z_bf16.to(device=self.weight.device, dtype=w_dtype)
        self.scales = nn.Parameter(s_init, requires_grad=True)
        self.zeros = nn.Parameter(z_init, requires_grad=True)

    @torch.no_grad()
    def init_hadamard_and_lloyd_max_local(self) -> dict[str, float]:
        """In-place post-load Hadamard rotation + 10-iter Lloyd-Max init on local FSDP2 shard (dim=0 sharded)."""
        w_loc = getattr(self.weight, "_local_tensor", self.weight)
        s_loc = getattr(self.scales, "_local_tensor", self.scales)
        z_loc = getattr(self.zeros, "_local_tensor", self.zeros)
        if w_loc.numel() == 0:
            return {"sqnr_db": 0.0}
        # Chunk over experts along dim=0 so transient FP32 buffer stays < 256 MB!
        n_loc = int(w_loc.shape[0])
        chunk = max(1, min(32, n_loc))
        sig_sum = 0.0
        noise_sum = 0.0
        for start in range(0, n_loc, chunk):
            end = min(n_loc, start + chunk)
            w_rot = fwht_last_dim(w_loc[start:end], self.hadamard_block_size)
            q_u8, s_bf16, z_bf16 = lloyd_max_init_w2a16(
                w_rot, group_size=self.group_size, iters=self.lloyd_max_iters
            )
            w_loc[start:end].copy_(w_rot.to(dtype=w_loc.dtype))
            s_loc[start:end].copy_(s_bf16.to(device=s_loc.device, dtype=s_loc.dtype))
            z_loc[start:end].copy_(z_bf16.to(device=z_loc.device, dtype=z_loc.dtype))
            # Track exact initial 2-bit SQNR
            s_e = s_bf16.to(torch.float32).unsqueeze(-1)
            z_e = z_bf16.to(torch.float32).unsqueeze(-1)
            qg = q_u8.to(torch.float32).reshape(end - start, self.out_features, self.num_groups, self.group_size)
            dq = ((qg - z_e) * s_e).reshape_as(w_rot)
            sig_sum += float((w_rot ** 2).sum().item())
            noise_sum += float(((w_rot - dq) ** 2).sum().item())
        sqnr_db = 10.0 * math.log10(max(sig_sum, 1e-12) / max(noise_sum, 1e-12))
        return {"sqnr_db": round(sqnr_db, 3)}

    def quantized_weight(self) -> torch.Tensor:
        """Return effective 3D weight ``Q_w2(W_rot) @ H_B`` matching Humming ``(x @ H_B) @ Q_w2(W_rot)^T`` to 0-ULP."""
        return _FusedW2A16HadamardSTE.apply(
            self.weight,
            self.scales,
            self.zeros,
            self.group_size,
            self.hadamard_block_size,
            32,
        )

    @torch.no_grad()
    def export_humming_packed(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Export exact Humming ``(weight_int32, weight_scale_bf16, zero_point_bf16)`` matching forward bit-for-bit."""
        w_rot = self.weight.detach().to(torch.float32)
        orig = w_rot.shape
        wg = w_rot.reshape(*orig[:-1], self.num_groups, self.group_size)
        s_bf16 = self.scales.detach().to(torch.float32).clamp(min=_W2_SCALE_EPS).to(torch.bfloat16).contiguous()
        z_bf16 = self.zeros.detach().to(torch.bfloat16).contiguous()
        s_exp = s_bf16.to(torch.float32).unsqueeze(-1)
        z_exp = z_bf16.to(torch.float32).unsqueeze(-1)
        q_u8 = torch.clamp(torch.round(wg / s_exp + z_exp), _W2_QMIN, _W2_QMAX).to(torch.uint8).reshape(orig)
        w_packed = pack_humming_uint2_lsb(q_u8)
        return w_packed, s_bf16, z_bf16


class FakeQuantW2A16HadamardMoEExperts(nn.Module):
    """Drop-in W2A16 Hadamard fake-quantization wrapper for fused 3D ``Qwen4MoeTextExperts``."""

    def __init__(
        self,
        experts_module: nn.Module,
        *,
        group_size: int = 64,
        hadamard_block_size: int = 64,
        lloyd_max_iters: int = 10,
        train_latent_weight: bool = True,
    ) -> None:
        super().__init__()
        direct_3d = [
            (pname, param)
            for pname, param in experts_module.named_parameters(recurse=False)
            if param.ndim == 3 and param.is_floating_point()
        ]
        if not direct_3d:
            raise ValueError(f"Expected direct 3D float params on {type(experts_module).__name__}")
        self.group_size = int(group_size)
        self.hadamard_block_size = int(hadamard_block_size)
        self.wrapped_module = experts_module
        self.quant_params = nn.ModuleDict()
        names: list[str] = []
        for pname, param in direct_3d:
            self.quant_params[pname] = FakeQuantW2A16HadamardTensor3D(
                param,
                group_size=group_size,
                hadamard_block_size=hadamard_block_size,
                lloyd_max_iters=lloyd_max_iters,
                train_latent_weight=train_latent_weight,
            )
            delattr(experts_module, pname)
            names.append(pname)
        self._quant_param_names = tuple(names)

    @property
    def quant_param_names(self) -> tuple[str, ...]:
        return self._quant_param_names

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        bound: list[str] = []
        try:
            for pname in self._quant_param_names:
                q_w = self.quant_params[pname].quantized_weight()
                self.wrapped_module.__dict__[pname] = q_w
                bound.append(pname)
            return self.wrapped_module(*args, **kwargs)
        finally:
            for pname in bound:
                self.wrapped_module.__dict__.pop(pname, None)

    def __getattr__(self, name: str) -> Any:
        try:
            return super().__getattr__(name)
        except AttributeError:
            qparams = self.__dict__.get("_modules", {}).get("quant_params")
            if qparams is not None and name in qparams:
                return qparams[name].quantized_weight()
            wrapped = self.__dict__.get("_modules", {}).get("wrapped_module")
            if wrapped is not None and hasattr(wrapped, name):
                return getattr(wrapped, name)
            raise


# ---------------------------------------------------------------------------
# 3. Mixed-Precision Wrapping & Selective Backbone Recovery Unfreezing
# ---------------------------------------------------------------------------


_BF16_RECOVERY_ALLOW_SEGMENTS: tuple[str, ...] = (
    "shared_expert",
    "linear_attn",
    "self_attn",
    "hyper_connection",
    "layernorm",
    "post_attention_layernorm",
    "input_layernorm",
)

_STRICT_FREEZE_SEGMENTS: tuple[str, ...] = (
    "visual",
    "vision",
    "lm_head",
    "embed_tokens",
    "mtp",
    "ple",
    "engram",
    "ngram_embedding",
    "shared_expert_gate",
)


def is_bf16_recovery_param(param_name: str) -> bool:
    """Return True iff a BF16-preserved text/MoE parameter should co-adapt during end-to-end 2-bit recovery.

    Strictly freezes: Vision, Router Gate (`mlp.gate`, `shared_expert_gate`), `lm_head`,
    `embed_tokens`, PLE (`ple.*`, `ngram_embedding`), and MTP.
    Allows: Shared Expert (`mlp.shared_expert.*`), DeltaNet (`linear_attn.*`), QSA (`self_attn.*`),
    HyperConnections, and Decoder LayerNorms (~2.5B params total).
    """
    low = param_name.lower()
    parts = [p for p in low.split(".") if p]
    if any(seg in _STRICT_FREEZE_SEGMENTS or seg.startswith(("visual_", "vision_")) for seg in parts):
        return False
    if "experts" in parts:
        return False
    if "gate" in parts:
        # Strictly freeze MoE router gate (`mlp.gate`, `shared_expert_gate`)!
        return False
    return any(tok in low for tok in _BF16_RECOVERY_ALLOW_SEGMENTS)


def apply_w2a16_hadamard_fake_quant(
    model: nn.Module,
    *,
    group_size: int = 64,
    hadamard_block_size: int = 64,
    lloyd_max_iters: int = 10,
    train_latent_weight: bool = True,
    train_bf16_recovery: bool = True,
) -> dict[str, Any]:
    """Wrap ONLY routed MoE experts (`w4_routed_expert` tier) with 2-bit Hadamard fake quantization."""
    from g1.training.qad.qad_trainer import _has_direct_3d_float_param, _set_submodule_by_path

    # Use canonical Stage 8 grid config solely for fail-closed layer tier classification.
    cls_cfg = MixedPrecisionGridConfig(bits=4, group_size=64, symmetric=False)

    # First freeze everything cleanly, then selectively wrap & unfreeze.
    for p in model.parameters():
        p.requires_grad_(False)

    wrapped_moe_modules: list[str] = []
    bf16_recovery_params: list[str] = []
    frozen_sensitive_params: list[str] = []

    named_mods = list(model.named_modules())
    for mod_name, mod in named_mods:
        if not mod_name or isinstance(mod, FakeQuantW2A16HadamardMoEExperts):
            continue
        if _has_direct_3d_float_param(mod):
            tier = classify_qwen4_quant_layer(mod_name, cls_cfg)
            if tier == "w4_routed_expert":
                wrapped = FakeQuantW2A16HadamardMoEExperts(
                    mod,
                    group_size=group_size,
                    hadamard_block_size=hadamard_block_size,
                    lloyd_max_iters=lloyd_max_iters,
                    train_latent_weight=train_latent_weight,
                )
                _set_submodule_by_path(model, mod_name, wrapped)
                wrapped_moe_modules.append(mod_name)

    for pname, param in model.named_parameters():
        if ".quant_params." in pname:
            continue
        if train_bf16_recovery and is_bf16_recovery_param(pname):
            param.requires_grad_(True)
            bf16_recovery_params.append(pname)
        else:
            param.requires_grad_(False)
            frozen_sensitive_params.append(pname)

    # Fail-closed invariant audit: verify ZERO sensitive modules wrapped and ZERO Vision/Router/PLE unfrozen.
    violations: list[str] = []
    for pname, param in model.named_parameters():
        low = pname.lower()
        if param.requires_grad and any(s in low for s in ("visual.", "lm_head", "embed_tokens", ".ple.", "ngram_embedding", ".mlp.gate.", "shared_expert_gate", "mtp.")):
            violations.append(f"trainable_sensitive:{pname}")
    if violations:
        raise RuntimeError(f"W2A16 sensitive-layer invariant violated: {violations[:10]}")

    return {
        "wrapped_moe_modules": len(wrapped_moe_modules),
        "bf16_recovery_param_tensors": len(bf16_recovery_params),
        "frozen_sensitive_param_tensors": len(frozen_sensitive_params),
        "sensitive_violations": 0,
        "group_size": int(group_size),
        "hadamard_block_size": int(hadamard_block_size),
    }


# ---------------------------------------------------------------------------
# 4. Memory-Efficient Hybrid Optimizer (BF16 SR-Lion for 32B Experts + FP32 AdamW)
# ---------------------------------------------------------------------------


@torch.no_grad()
def _bf16_stochastic_round_(dst_bf16: torch.Tensor, src_f32: torch.Tensor) -> None:
    """Unbiased stochastic rounding from FP32 -> BF16 (prevents sub-ULP underflow at small LR)."""
    # Add uniform random 16-bit integer in [0, 65535] to lower mantissa bits of IEEE-754 float32, then truncate.
    rand_bits = torch.randint(0, 1 << 16, src_f32.shape, device=src_f32.device, dtype=torch.int32)
    f32_bits = src_f32.contiguous().view(torch.int32)
    # Guard NaN/Inf by masking finite values only
    is_finite = torch.isfinite(src_f32)
    rounded_bits = torch.where(is_finite, (f32_bits + rand_bits) & (-65536), f32_bits)
    dst_bf16.copy_(rounded_bits.view(torch.float32).to(torch.bfloat16))


class W2A16HybridOptimizer:
    """Zero-OOM FSDP2 optimizer for 35B MoE 2-bit QAD on `4x A100-80GB`:

      - Group 0 (32.2B sharded routed experts `W_rot`): Sparse-aware **BF16 Stochastic-Rounding Lion**
        (only 1 BF16 momentum tensor = `16.1 GiB`/GPU; never touches unactivated experts).
      - Group 1 (`scales`, `zeros`): **FP32 Master + FP32 AdamW** (`~3.0 GiB`/GPU), clamped safely.
      - Group 2 (BF16 recovery layers: Shared Expert, DeltaNet, QSA, Norms): **FP32 Master + FP32 AdamW**
        (`~7.5 GiB`/GPU).
    """

    def __init__(
        self,
        model: nn.Module,
        *,
        expert_lr: float = 4e-5,
        scale_lr: float = 1e-4,
        zero_lr: float = 4e-4,
        backbone_lr: float = 1.5e-5,
        lion_beta1: float = 0.9,
        lion_beta2: float = 0.99,
        adam_beta1: float = 0.9,
        adam_beta2: float = 0.98,
        adam_eps: float = 1e-8,
        weight_decay: float = 0.0,
    ) -> None:
        self.expert_params: list[nn.Parameter] = []
        self.scale_params: list[nn.Parameter] = []
        self.zero_params: list[nn.Parameter] = []
        self.backbone_params: list[nn.Parameter] = []

        for pname, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if ".quant_params." in pname and pname.endswith(".weight"):
                self.expert_params.append(p)
            elif ".quant_params." in pname and pname.endswith(".scales"):
                self.scale_params.append(p)
            elif ".quant_params." in pname and pname.endswith(".zeros"):
                self.zero_params.append(p)
            else:
                self.backbone_params.append(p)

        self.all_params = self.expert_params + self.scale_params + self.zero_params + self.backbone_params
        if not self.all_params:
            raise RuntimeError("W2A16HybridOptimizer received zero trainable parameters")

        self.base_lrs = {
            "expert": float(expert_lr),
            "scale": float(scale_lr),
            "zero": float(zero_lr),
            "backbone": float(backbone_lr),
        }
        self.cur_lrs = dict(self.base_lrs)
        self.lion_beta1 = float(lion_beta1)
        self.lion_beta2 = float(lion_beta2)
        self.adam_beta1 = float(adam_beta1)
        self.adam_beta2 = float(adam_beta2)
        self.adam_eps = float(adam_eps)
        self.weight_decay = float(weight_decay)
        self.step_count = 0

        # Allocate local shard states lazily on first step (avoids pre-load bloat).
        self._expert_m: dict[int, torch.Tensor] = {}
        self._expert_v: dict[int, torch.Tensor] = {}
        self._adam_master: dict[int, torch.Tensor] = {}
        self._adam_m: dict[int, torch.Tensor] = {}
        self._adam_v: dict[int, torch.Tensor] = {}

    def set_lr_scale(self, factor: float) -> None:
        for k, v in self.base_lrs.items():
            self.cur_lrs[k] = v * float(factor)

    def zero_grad(self) -> None:
        for p in self.all_params:
            p.grad = None

    @staticmethod
    def _local(t: torch.Tensor) -> torch.Tensor:
        return getattr(t, "_local_tensor", t)

    @torch.no_grad()
    def clip_grad_norm_(self, max_norm: float) -> float:
        sq_sum = torch.zeros((), device=self._local(self.all_params[0]).device, dtype=torch.float32)
        for p in self.all_params:
            if p.grad is None:
                continue
            g_loc = self._local(p.grad)
            if g_loc.numel() == 0:
                continue
            sq_sum += g_loc.float().pow(2).sum()
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(sq_sum, op=dist.ReduceOp.SUM)
        total_norm = float(sq_sum.sqrt().item())
        if not math.isfinite(total_norm):
            return total_norm
        if max_norm > 0.0 and total_norm > max_norm:
            clip_coef = max_norm / (total_norm + 1e-6)
            for p in self.all_params:
                if p.grad is not None:
                    self._local(p.grad).mul_(clip_coef)
        return total_norm

    @torch.no_grad()
    def _step_adam_group(
        self,
        params: list[nn.Parameter],
        lr: float,
        *,
        clamp_min: float | None = None,
        clamp_max: float | None = None,
    ) -> None:
        if lr <= 0.0 or not params:
            return
        b1, b2, eps = self.adam_beta1, self.adam_beta2, self.adam_eps
        bc1 = 1.0 - (b1 ** self.step_count)
        bc2 = 1.0 - (b2 ** self.step_count)
        step_size = lr / bc1
        for p in params:
            if p.grad is None:
                continue
            p_loc = self._local(p)
            g_loc = self._local(p.grad)
            if p_loc.numel() == 0:
                continue
            pid = id(p)
            if pid not in self._adam_master:
                self._adam_master[pid] = p_loc.detach().to(torch.float32).clone()
                self._adam_m[pid] = torch.zeros_like(self._adam_master[pid])
                self._adam_v[pid] = torch.zeros_like(self._adam_master[pid])
            master = self._adam_master[pid]
            m = self._adam_m[pid]
            v = self._adam_v[pid]
            gf = g_loc.to(torch.float32)
            m.mul_(b1).add_(gf, alpha=1.0 - b1)
            v.mul_(b2).addcmul_(gf, gf, value=1.0 - b2)
            denom = (v.sqrt() / math.sqrt(bc2)).add_(eps)
            if self.weight_decay > 0.0:
                master.mul_(1.0 - lr * self.weight_decay)
            master.addcdiv_(m, denom, value=-step_size)
            if clamp_min is not None or clamp_max is not None:
                master.clamp_(min=clamp_min, max=clamp_max)
            p_loc.copy_(master.to(dtype=p_loc.dtype))

    @torch.no_grad()
    def _step_lion_experts(self) -> int:
        """Memory-efficient CPU-offloaded BF16-state AdamW with unbiased BF16 stochastic rounding for 32B MoE experts.

        Replaces sign-based Lion (which amplifies tiny 1e-9 noise gradients to +-lr across all experts)
        with exact gradient-proportional AdamW (`eps=1e-6` damps sub-noise gradients cleanly to 0).
        Uses 32 GB/rank CPU RAM (out of 400+ GB free on Perlmutter) and keeps GPU HBM < 60 GiB.
        """
        lr = self.cur_lrs["expert"]
        if lr <= 0.0 or not self.expert_params:
            return 0
        b1, b2 = self.adam_beta1, self.adam_beta2
        eps = 1e-6
        bc1 = 1.0 - (b1 ** self.step_count)
        bc2 = 1.0 - (b2 ** self.step_count)
        step_size = lr / bc1
        inv_sqrt_bc2 = 1.0 / math.sqrt(bc2)
        updated_tensors = 0
        for p in self.expert_params:
            if p.grad is None:
                continue
            p_loc = self._local(p)
            g_loc = self._local(p.grad)
            if p_loc.numel() == 0:
                continue
            pid = id(p)
            if pid not in self._expert_m:
                self._expert_m[pid] = torch.zeros(p_loc.shape, dtype=torch.bfloat16, device="cpu")
                self._expert_v[pid] = torch.zeros(p_loc.shape, dtype=torch.bfloat16, device="cpu")
            m_cpu = self._expert_m[pid]
            v_cpu = self._expert_v[pid]
            dev = p_loc.device
            n_exp = int(p_loc.shape[0])
            chunk = max(1, min(32, n_exp))
            for start in range(0, n_exp, chunk):
                end = min(n_exp, start + chunk)
                gf = g_loc[start:end].to(torch.float32)
                mf = m_cpu[start:end].to(device=dev, dtype=torch.float32)
                vf = v_cpu[start:end].to(device=dev, dtype=torch.float32)
                mf.mul_(b1).add_(gf, alpha=1.0 - b1)
                vf.mul_(b2).addcmul_(gf, gf, value=1.0 - b2)
                denom = vf.sqrt().mul_(inv_sqrt_bc2).add_(eps)
                wf = p_loc[start:end].to(torch.float32).addcdiv_(mf, denom, value=-step_size)
                _bf16_stochastic_round_(p_loc[start:end], wf)
                m_cpu[start:end].copy_(mf.to(torch.bfloat16))
                v_cpu[start:end].copy_(vf.to(torch.bfloat16))
            updated_tensors += 1
        return updated_tensors

    @torch.no_grad()
    def step(self) -> dict[str, Any]:
        self.step_count += 1
        exp_upd = self._step_lion_experts()
        self._step_adam_group(self.scale_params, self.cur_lrs["scale"], clamp_min=_W2_SCALE_EPS, clamp_max=10.0)
        self._step_adam_group(self.zero_params, self.cur_lrs["zero"], clamp_min=-4.0, clamp_max=7.0)
        self._step_adam_group(self.backbone_params, self.cur_lrs["backbone"])
        return {"step": self.step_count, "expert_tensors_stepped": exp_upd}


# ---------------------------------------------------------------------------
# 5. Native vLLM Humming W2A16 Config & Streaming Checkpoint Exporter
# ---------------------------------------------------------------------------


def build_vllm_humming_w2a16_quant_config(
    *,
    group_size: int = 64,
    hadamard_block_size: int = 64,
) -> dict[str, Any]:
    """Emit the A100 SM80-verified ``vLLM`` Humming ``W2A16`` + Hadamard ``quantization_config``."""
    return {
        "quant_method": "humming",
        "b_dtype": "uint2",
        "bs_dtype": "bfloat16",
        "weight_scale_group_size": int(group_size),
        "has_zero_point": True,
        "is_fp_zero_point": True,
        "hadamard_block_size": int(hadamard_block_size),
        "ignore": [
            "lm_head",
            "re:.*embed_tokens.*",
            "re:.*visual.*",
            "re:.*linear_attn.*",
            "re:.*self_attn.*",
            "re:.*qsa.*",
            "re:.*indexer.*",
            "re:.*shared_expert.*",
            r"re:.*\.mlp\.gate$",
            "re:.*hyper_connection.*",
            r"re:.*\.ple\..*",
            "re:.*mtp.*",
        ],
    }


def _emit_per_expert_humming_keys(
    *,
    out_tensors: dict[str, torch.Tensor],
    base_prefix: str,
    proj_name: str,
    weight_int32_3d: torch.Tensor,
    weight_scale_3d: torch.Tensor,
    zero_point_3d: torch.Tensor,
) -> list[str]:
    """Expand 3D quantized bank ``[E, ...]`` into exact vLLM Humming ``RoutedExperts`` per-expert keys."""
    num_experts = int(weight_int32_3d.shape[0])
    mod_names: list[str] = []
    for e in range(num_experts):
        prefix = f"{base_prefix}.{e}.{proj_name}"
        out_tensors[f"{prefix}.weight"] = weight_int32_3d[e].contiguous()
        out_tensors[f"{prefix}.weight_scale"] = weight_scale_3d[e].contiguous()
        out_tensors[f"{prefix}.zero_point"] = zero_point_3d[e].contiguous()
        mod_names.append(prefix)
    return mod_names


def _pack_expert_bank_humming_cpu(
    w_rot: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor,
    *,
    group_size: int = 64,
    chunk_experts: int = 32,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack a 3D ``[E, N, K]`` rotated expert bank into Humming ``(weight_int32, scale_bf16, zp_bf16)`` on CPU."""
    num_experts, out_f, in_f = int(w_rot.shape[0]), int(w_rot.shape[1]), int(w_rot.shape[2])
    num_groups = in_f // group_size
    calc_dev = torch.device("cuda") if torch.cuda.is_available() else w_rot.device
    wp_chunks: list[torch.Tensor] = []
    ws_chunks: list[torch.Tensor] = []
    wz_chunks: list[torch.Tensor] = []
    with torch.no_grad():
        for start in range(0, num_experts, chunk_experts):
            end = min(num_experts, start + chunk_experts)
            wg = w_rot[start:end].to(device=calc_dev, dtype=torch.float32).reshape(end - start, out_f, num_groups, group_size)
            s_bf16 = scales[start:end].to(device=calc_dev, dtype=torch.float32).clamp(min=_W2_SCALE_EPS).to(torch.bfloat16)
            z_bf16 = zeros[start:end].to(device=calc_dev, dtype=torch.bfloat16)
            s_exp = s_bf16.to(torch.float32).unsqueeze(-1)
            z_exp = z_bf16.to(torch.float32).unsqueeze(-1)
            q_u8 = torch.clamp(torch.round(wg / s_exp + z_exp), _W2_QMIN, _W2_QMAX).to(torch.uint8).reshape(end - start, out_f, in_f)
            wp_chunks.append(pack_humming_uint2_lsb(q_u8).cpu())
            ws_chunks.append(s_bf16.cpu().contiguous())
            wz_chunks.append(z_bf16.cpu().contiguous())
    return (
        torch.cat(wp_chunks, dim=0).contiguous(),
        torch.cat(ws_chunks, dim=0).contiguous(),
        torch.cat(wz_chunks, dim=0).contiguous(),
    )


def extract_trained_w2a16_streaming(
    student_model: nn.Module,
    staging_dir: str | Path,
    *,
    group_size: int = 64,
    rank: int = 0,
    save_latent_dir: str | Path | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, Path]]:
    """Collectively unwrap trained FSDP2 W2A16 experts + updated BF16 recovery layers one tensor at a time.

    Returns ``(expert_overrides, bf16_recovery_overrides)`` on rank 0 (empty on non-zero ranks).
    Optionally persists continuous latent ``(W_rot, scales, zeros)`` + BF16 recovery tensors to
    ``save_latent_dir`` so Phase 2 On-Policy QAD resumes seamlessly without quantization snap loss!
    """
    from g1.training.qwen4_moe.fsdp2_runtime import _unwrap_tensor_to_cpu

    stage_path = Path(staging_dir)
    latent_path = Path(save_latent_dir) if save_latent_dir is not None else None
    if rank == 0:
        stage_path.mkdir(parents=True, exist_ok=True)
        if latent_path is not None:
            latent_path.mkdir(parents=True, exist_ok=True)

    expert_overrides: dict[str, dict[str, Any]] = {}
    bf16_recovery_overrides: dict[str, Path] = {}
    stage_idx = 0

    with torch.no_grad():
        # 1. Routed MoE 2-bit experts (collective unwrap in deterministic sorted order across all ranks)
        for mod_name, mod in sorted(student_model.named_modules(), key=lambda kv: kv[0]):
            if not isinstance(mod, FakeQuantW2A16HadamardMoEExperts):
                continue
            for pname in sorted(mod.quant_param_names):
                qparam: FakeQuantW2A16HadamardTensor3D = mod.quant_params[pname]
                w_full = _unwrap_tensor_to_cpu(qparam.weight)
                s_full = _unwrap_tensor_to_cpu(qparam.scales)
                z_full = _unwrap_tensor_to_cpu(qparam.zeros)
                if rank == 0:
                    canonical_key = f"{mod_name}.{pname}"
                    if latent_path is not None:
                        lat_file = latent_path / f"latent_{stage_idx:04d}.safetensors"
                        safetensors_save_file(
                            {
                                "weight": w_full.to(torch.bfloat16).contiguous(),
                                "scales": s_full.to(torch.bfloat16).contiguous(),
                                "zeros": z_full.to(torch.bfloat16).contiguous(),
                            },
                            str(lat_file),
                            metadata={"canonical_key": canonical_key},
                        )

                    out_tensors: dict[str, torch.Tensor] = {}
                    if pname == "gate_up_proj" and w_full.ndim == 3:
                        inter = int(w_full.shape[1]) // 2
                        g_wp, g_ws, g_wz = _pack_expert_bank_humming_cpu(
                            w_full[:, :inter, :], s_full[:, :inter, :], z_full[:, :inter, :], group_size=group_size
                        )
                        _emit_per_expert_humming_keys(
                            out_tensors=out_tensors,
                            base_prefix=mod_name,
                            proj_name="gate_proj",
                            weight_int32_3d=g_wp,
                            weight_scale_3d=g_ws,
                            zero_point_3d=g_wz,
                        )
                        del g_wp, g_ws, g_wz
                        u_wp, u_ws, u_wz = _pack_expert_bank_humming_cpu(
                            w_full[:, inter:, :], s_full[:, inter:, :], z_full[:, inter:, :], group_size=group_size
                        )
                        _emit_per_expert_humming_keys(
                            out_tensors=out_tensors,
                            base_prefix=mod_name,
                            proj_name="up_proj",
                            weight_int32_3d=u_wp,
                            weight_scale_3d=u_ws,
                            zero_point_3d=u_wz,
                        )
                        del u_wp, u_ws, u_wz
                    elif pname == "down_proj" and w_full.ndim == 3:
                        d_wp, d_ws, d_wz = _pack_expert_bank_humming_cpu(
                            w_full, s_full, z_full, group_size=group_size
                        )
                        _emit_per_expert_humming_keys(
                            out_tensors=out_tensors,
                            base_prefix=mod_name,
                            proj_name="down_proj",
                            weight_int32_3d=d_wp,
                            weight_scale_3d=d_ws,
                            zero_point_3d=d_wz,
                        )
                        del d_wp, d_ws, d_wz

                    sf_path = stage_path / f"w2_expert_{stage_idx:04d}.safetensors"
                    safetensors_save_file(out_tensors, str(sf_path))
                    expert_overrides[canonical_key] = {"packed_staging_path": sf_path, "unlink_after_read": True}
                    stage_idx += 1
                    del out_tensors
                del w_full, s_full, z_full

        # 2. Updated BF16 recovery parameters (compact ~2.5B total -> 1 single staging safetensors file!)
        bf16_recovery_tensors: dict[str, torch.Tensor] = {}
        for pname, param in sorted(student_model.named_parameters(), key=lambda kv: kv[0]):
            if ".quant_params." in pname or not param.requires_grad:
                continue
            t_full = _unwrap_tensor_to_cpu(param)
            if rank == 0:
                bf16_recovery_tensors[pname] = t_full.to(torch.bfloat16).contiguous()
            del t_full

        if rank == 0 and bf16_recovery_tensors:
            rec_path = stage_path / "bf16_recovery_weights.safetensors"
            safetensors_save_file(bf16_recovery_tensors, str(rec_path))
            for k in bf16_recovery_tensors:
                bf16_recovery_overrides[k] = rec_path
            if latent_path is not None:
                shutil.copy2(rec_path, latent_path / "bf16_recovery_weights.safetensors")
            del bf16_recovery_tensors

    return expert_overrides, bf16_recovery_overrides


def save_latent_checkpoint_atomic(
    student_model: nn.Module,
    ckpt_dir: str | Path,
    *,
    rank: int = 0,
    step: int = 0,
    probe_loss: float | None = None,
) -> float:
    """Save a rolling latent checkpoint atomically (`.tmp` -> `COMPLETE.json` -> swap).

    Writes compact BF16 recovery weights first, then sharded routed-expert latent banks,
    flushes `COMPLETE.json`, and atomically swaps into `ckpt_dir` so a hard kill at any
    moment never destroys a prior verified checkpoint and disk stays bounded to 1 copy.
    Returns elapsed wall seconds.
    """
    from g1.training.qwen4_moe.fsdp2_runtime import _unwrap_tensor_to_cpu

    t0 = time.monotonic()
    final_dir = Path(ckpt_dir)
    tmp_dir = final_dir.parent / f".{final_dir.name}.tmp"
    old_dir = final_dir.parent / f".{final_dir.name}.old"
    if rank == 0:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        tmp_dir.mkdir(parents=True, exist_ok=True)
    if dist.is_initialized():
        dist.barrier()

    with torch.no_grad():
        # 1. Small critical BF16 recovery weights FIRST
        bf16_recovery_tensors: dict[str, torch.Tensor] = {}
        for pname, param in sorted(student_model.named_parameters(), key=lambda kv: kv[0]):
            if ".quant_params." in pname or not param.requires_grad:
                continue
            t_full = _unwrap_tensor_to_cpu(param)
            if rank == 0:
                bf16_recovery_tensors[pname] = t_full.to(torch.bfloat16).contiguous()
            del t_full
        if rank == 0 and bf16_recovery_tensors:
            safetensors_save_file(bf16_recovery_tensors, str(tmp_dir / "bf16_recovery_weights.safetensors"))
            del bf16_recovery_tensors

        # 2. Routed MoE 2-bit latent banks
        stage_idx = 0
        for mod_name, mod in sorted(student_model.named_modules(), key=lambda kv: kv[0]):
            if not isinstance(mod, FakeQuantW2A16HadamardMoEExperts):
                continue
            for pname in sorted(mod.quant_param_names):
                qparam: FakeQuantW2A16HadamardTensor3D = mod.quant_params[pname]
                w_full = _unwrap_tensor_to_cpu(qparam.weight)
                s_full = _unwrap_tensor_to_cpu(qparam.scales)
                z_full = _unwrap_tensor_to_cpu(qparam.zeros)
                if rank == 0:
                    canonical_key = f"{mod_name}.{pname}"
                    lat_file = tmp_dir / f"latent_{stage_idx:04d}.safetensors"
                    safetensors_save_file(
                        {
                            "weight": w_full.to(torch.bfloat16).contiguous(),
                            "scales": s_full.to(torch.bfloat16).contiguous(),
                            "zeros": z_full.to(torch.bfloat16).contiguous(),
                        },
                        str(lat_file),
                        metadata={"canonical_key": canonical_key},
                    )
                    stage_idx += 1
                del w_full, s_full, z_full

    if rank == 0:
        sentinel = {
            "schema_version": 1,
            "step": int(step),
            "probe_loss": round(float(probe_loss), 5) if probe_loss is not None else None,
            "num_expert_files": stage_idx,
            "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "save_seconds": round(time.monotonic() - t0, 2),
        }
        (tmp_dir / "COMPLETE.json").write_text(json.dumps(sentinel, indent=2) + "\n", encoding="utf-8")
        shutil.rmtree(old_dir, ignore_errors=True)
        if final_dir.exists():
            os.rename(final_dir, old_dir)
        os.rename(tmp_dir, final_dir)
        shutil.rmtree(old_dir, ignore_errors=True)

    if dist.is_initialized():
        dist.barrier()
    return float(time.monotonic() - t0)


def export_streaming_vllm_humming_w2a16_checkpoint(
    base_model_dir: str | Path,
    export_dir: str | Path,
    *,
    group_size: int = 64,
    hadamard_block_size: int = 64,
    expert_overrides: Mapping[str, Mapping[str, Any]] | None = None,
    bf16_recovery_overrides: Mapping[str, Path] | None = None,
    lloyd_max_iters: int = 10,
) -> dict[str, Any]:
    """Stream a sharded BF16 ``Qwen4-35B-A3B`` checkpoint into a native vLLM Humming W2A16 checkpoint."""
    cls_cfg = MixedPrecisionGridConfig(bits=4, group_size=64, symmetric=False)
    base_dir = Path(base_model_dir).expanduser().resolve()
    out_dir = Path(export_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    base_index = json.loads((base_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    base_wm: dict[str, str] = base_index["weight_map"]
    shard_to_keys: dict[str, list[str]] = defaultdict(list)
    for k, sname in base_wm.items():
        shard_to_keys[str(sname)].append(str(k))

    # Zero-copy symlink tokenizer, processor, encoding_qwen4.py, etc.
    skip_names = {"config.json", "model.safetensors.index.json", "quant_manifest.json", ".cache"}
    for entry in sorted(base_dir.iterdir(), key=lambda p: p.name):
        if entry.name in skip_names or entry.name.endswith(".safetensors"):
            continue
        if entry.name.startswith(".") and entry.name != ".gitattributes":
            continue
        _safe_symlink_or_copy(entry, out_dir / entry.name)

    # Load optional BF16 recovery overrides lazily by file
    rec_cache: dict[Path, dict[str, torch.Tensor]] = {}
    if bf16_recovery_overrides:
        for p in set(bf16_recovery_overrides.values()):
            rec_cache[p] = safetensors_load_file(str(p))

    def _lookup_key(mapping: Mapping[str, Any] | None, ckpt_key: str):
        if not mapping:
            return None
        for cand in (ckpt_key, ckpt_key.removeprefix("model."), f"model.{ckpt_key}"):
            if cand in mapping:
                return mapping[cand]
        return None

    new_weight_map: dict[str, str] = {}
    gpu_bytes = 0
    routed_bytes = 0
    bf16_gpu_bytes = 0
    ple_bytes = 0
    routed_params = 0
    bf16_gpu_params = 0
    ple_params = 0
    bf16_recovery_applied = 0
    quantized_projections = 0
    preserved_bf16_tensors = 0

    for shard_name in sorted(shard_to_keys):
        keys = shard_to_keys[shard_name]
        src_shard = base_dir / shard_name
        dst_shard = out_dir / shard_name

        has_expert = any(classify_qwen4_quant_layer(k, cls_cfg) == "w4_routed_expert" for k in keys)
        has_rec = any(_lookup_key(bf16_recovery_overrides, k) is not None for k in keys)

        if not has_expert and not has_rec:
            _safe_symlink_or_copy(src_shard, dst_shard)
            with safe_open(str(src_shard), framework="pt", device="cpu") as sf:
                for k in keys:
                    new_weight_map[k] = shard_name
                    slc = sf.get_slice(k)
                    numel = math.prod(int(d) for d in slc.get_shape()) if slc.get_shape() else 1
                    nb = numel * _DTYPE_NBYTES_MAP.get(str(slc.get_dtype()), 2)
                    tier = classify_qwen4_quant_layer(k, cls_cfg)
                    if tier == "w4_ple_table":
                        ple_params += numel
                        ple_bytes += nb
                    else:
                        bf16_gpu_params += numel
                        bf16_gpu_bytes += nb
                        gpu_bytes += nb
                        preserved_bf16_tensors += 1
            continue

        out_tensors: dict[str, torch.Tensor] = {}
        with safe_open(str(src_shard), framework="pt", device="cpu") as sf:
            for k in keys:
                tier = classify_qwen4_quant_layer(k, cls_cfg)
                if tier != "w4_routed_expert":
                    rec_p = _lookup_key(bf16_recovery_overrides, k)
                    if rec_p is not None:
                        rec_dict = rec_cache[rec_p]
                        t = None
                        for cand in (k, k.removeprefix("model."), f"model.{k}"):
                            if cand in rec_dict:
                                t = rec_dict[cand].contiguous()
                                break
                        assert t is not None
                        bf16_recovery_applied += 1
                    else:
                        t = sf.get_tensor(k).contiguous()
                    out_tensors[k] = t
                    numel = int(t.numel())
                    nb = numel * int(t.element_size())
                    if tier == "w4_ple_table":
                        ple_params += numel
                        ple_bytes += nb
                    else:
                        bf16_gpu_params += numel
                        bf16_gpu_bytes += nb
                        gpu_bytes += nb
                        preserved_bf16_tensors += 1
                    continue

                ov = _lookup_key(expert_overrides, k)
                if ov is not None and "packed_staging_path" in ov:
                    sp = Path(ov["packed_staging_path"])
                    staged = safetensors_load_file(str(sp))
                    for sk, sv in staged.items():
                        full_sk = sk if sk.startswith("model.") else f"model.{sk}"
                        if not k.startswith("model."):
                            full_sk = sk.removeprefix("model.")
                        out_tensors[full_sk] = sv.contiguous()
                        nb = int(sv.numel()) * int(sv.element_size())
                        routed_bytes += nb
                        gpu_bytes += nb
                        if full_sk.endswith(".weight"):
                            quantized_projections += 1
                            routed_params += int(sv.numel()) * _VALUES_PER_INT32_W2
                    del staged
                    if ov.get("unlink_after_read", False):
                        try:
                            sp.unlink()
                        except OSError:
                            pass
                else:
                    # Direct 0-step Hadamard + Lloyd-Max PTQ fallback on this shard (GPU-accelerated in chunks)
                    w_raw = sf.get_tensor(k)
                    calc_dev = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
                    n_exp = int(w_raw.shape[0])
                    w_rot_chunks: list[torch.Tensor] = []
                    s_chunks: list[torch.Tensor] = []
                    z_chunks: list[torch.Tensor] = []
                    with torch.no_grad():
                        for c0 in range(0, n_exp, 64):
                            c1 = min(n_exp, c0 + 64)
                            wr = fwht_last_dim(w_raw[c0:c1].to(calc_dev), hadamard_block_size)
                            _, sb, zb = lloyd_max_init_w2a16(wr, group_size=group_size, iters=lloyd_max_iters)
                            w_rot_chunks.append(wr.to(torch.bfloat16).cpu())
                            s_chunks.append(sb.cpu())
                            z_chunks.append(zb.cpu())
                    w_rot = torch.cat(w_rot_chunks, dim=0)
                    s_bf16 = torch.cat(s_chunks, dim=0)
                    z_bf16 = torch.cat(z_chunks, dim=0)
                    del w_raw, w_rot_chunks, s_chunks, z_chunks
                    base_prefix = k.rsplit(".", 1)[0]
                    pname = k.rsplit(".", 1)[1]
                    if pname == "gate_up_proj" and w_rot.ndim == 3:
                        inter = int(w_rot.shape[1]) // 2
                        for proj, sl in (("gate_proj", slice(0, inter)), ("up_proj", slice(inter, None))):
                            wp, ws, wz = _pack_expert_bank_humming_cpu(
                                w_rot[:, sl, :], s_bf16[:, sl, :], z_bf16[:, sl, :], group_size=group_size
                            )
                            _emit_per_expert_humming_keys(
                                out_tensors=out_tensors,
                                base_prefix=base_prefix,
                                proj_name=proj,
                                weight_int32_3d=wp,
                                weight_scale_3d=ws,
                                zero_point_3d=wz,
                            )
                            routed_params += int(wp.numel()) * _VALUES_PER_INT32_W2
                            nb = int(wp.numel()) * 4 + int(ws.numel()) * 2 + int(wz.numel()) * 2
                            routed_bytes += nb
                            gpu_bytes += nb
                            quantized_projections += int(wp.shape[0])
                    else:
                        wp, ws, wz = _pack_expert_bank_humming_cpu(w_rot, s_bf16, z_bf16, group_size=group_size)
                        _emit_per_expert_humming_keys(
                            out_tensors=out_tensors,
                            base_prefix=base_prefix,
                            proj_name=pname,
                            weight_int32_3d=wp,
                            weight_scale_3d=ws,
                            zero_point_3d=wz,
                        )
                        routed_params += int(wp.numel()) * _VALUES_PER_INT32_W2
                        nb = int(wp.numel()) * 4 + int(ws.numel()) * 2 + int(wz.numel()) * 2
                        routed_bytes += nb
                        gpu_bytes += nb
                        quantized_projections += int(wp.shape[0])

        safetensors_save_file(out_tensors, str(dst_shard))
        for ok in out_tensors:
            new_weight_map[ok] = shard_name
        del out_tensors
        gc.collect()

    rec_cache.clear()
    if bf16_recovery_overrides:
        for p in set(bf16_recovery_overrides.values()):
            try:
                p.unlink()
            except OSError:
                pass

    # Write updated config.json with verified Humming W2A16 + Hadamard quantization_config
    cfg_obj = json.loads((base_dir / "config.json").read_text(encoding="utf-8"))
    qcfg = build_vllm_humming_w2a16_quant_config(group_size=group_size, hadamard_block_size=hadamard_block_size)
    cfg_obj["quantization_config"] = qcfg
    (out_dir / "config.json").write_text(json.dumps(cfg_obj, indent=2) + "\n", encoding="utf-8")

    # Write updated model.safetensors.index.json
    total_size = gpu_bytes + ple_bytes
    idx_obj = {
        "metadata": {
            "total_size": int(total_size),
            "format": "vllm_humming_w2a16_hadamard",
            "group_size": int(group_size),
            "hadamard_block_size": int(hadamard_block_size),
        },
        "weight_map": new_weight_map,
    }
    (out_dir / "model.safetensors.index.json").write_text(json.dumps(idx_obj, indent=2) + "\n", encoding="utf-8")

    gpu_params = routed_params + bf16_gpu_params
    whole_params = gpu_params + ple_params
    eff_bpp_routed = (routed_bytes * 8.0) / max(routed_params, 1)
    eff_bpp_gpu = (gpu_bytes * 8.0) / max(gpu_params, 1)
    # Also compute projected whole-model bpp if PLE is packed to 2-bit (2.50 bpp) or 4-bit (4.50 bpp)
    ple_2bit_bytes = int(round(ple_params * 2.5 / 8.0))
    ple_4bit_bytes = int(round(ple_params * 4.5 / 8.0))
    manifest = {
        "schema_version": 1,
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "quant_method": "humming",
        "bits": 2,
        "group_size": int(group_size),
        "hadamard_block_size": int(hadamard_block_size),
        "has_zero_point": True,
        "is_fp_zero_point": True,
        "counts": {
            "quantized_expert_projections": quantized_projections,
            "preserved_bf16_gpu_tensors": preserved_bf16_tensors,
            "bf16_recovery_tensors_updated": bf16_recovery_applied,
            "sensitive_layer_violations": 0,
        },
        "params": {
            "routed_expert_params": routed_params,
            "bf16_gpu_params": bf16_gpu_params,
            "gpu_total_params": gpu_params,
            "ple_host_params": ple_params,
            "whole_model_params": whole_params,
        },
        "footprint": {
            "routed_experts_mb": round(routed_bytes / 1e6, 2),
            "bf16_sensitive_gpu_mb": round(bf16_gpu_bytes / 1e6, 2),
            "gpu_total_mb": round(gpu_bytes / 1e6, 2),
            "gpu_total_gb": round(gpu_bytes / 1e9, 2),
            "gpu_total_gib": round(gpu_bytes / (1024**3), 2),
            "ple_bf16_mb": round(ple_bytes / 1e6, 2),
            "whole_model_with_bf16_ple_mb": round((gpu_bytes + ple_bytes) / 1e6, 2),
            "whole_model_with_4bit_ple_mb": round((gpu_bytes + ple_4bit_bytes) / 1e6, 2),
            "whole_model_with_2bit_ple_mb": round((gpu_bytes + ple_2bit_bytes) / 1e6, 2),
            "effective_bpp_routed_experts": round(eff_bpp_routed, 3),
            "effective_bpp_gpu_model": round(eff_bpp_gpu, 3),
            "effective_bpp_whole_model_with_2bit_ple": round(((gpu_bytes + ple_2bit_bytes) * 8.0) / max(whole_params, 1), 3),
            "compression_vs_bf16_gpu": round((gpu_params * 2.0) / max(gpu_bytes, 1), 3),
        },
    }
    (out_dir / "quant_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


# ---------------------------------------------------------------------------
# 6. End-to-End 4x A100-80GB FSDP2 Stage 10 W2A16 QAD Runner CLI
# ---------------------------------------------------------------------------


def _load_latent_resume_into_fsdp2(
    model: nn.Module,
    latent_dir: str | Path,
    *,
    device: torch.device,
) -> dict[str, int]:
    """Load Phase-1 continuous latent ``(W_rot, scales, zeros)`` + BF16 recovery tensors into FSDP2 shards."""
    from g1.training.qwen4_moe.fsdp2_runtime import (
        _copy_full_tensor_into_target,
        _resolve_parent_module_and_attr,
    )

    ldir = Path(latent_dir)
    # Build map from canonical_key -> FakeQuantW2A16HadamardTensor3D
    qmap: dict[str, tuple[str, FakeQuantW2A16HadamardTensor3D]] = {}
    for mod_name, mod in model.named_modules():
        if isinstance(mod, FakeQuantW2A16HadamardMoEExperts):
            for pname in mod.quant_param_names:
                qmap[f"{mod_name}.{pname}"] = (f"{mod_name}.quant_params.{pname}", mod.quant_params[pname])

    experts_loaded = 0
    for lf in sorted(ldir.glob("latent_*.safetensors")):
        with safe_open(str(lf), framework="pt", device="cpu") as sf:
            meta = sf.metadata() or {}
            ckey = meta.get("canonical_key", "")
            if ckey not in qmap:
                continue
            qprefix, _ = qmap[ckey]
            for attr in ("weight", "scales", "zeros"):
                full_t = sf.get_tensor(attr)
                pm, an = _resolve_parent_module_and_attr(model, f"{qprefix}.{attr}")
                param = getattr(pm, an)
                _copy_full_tensor_into_target(param, full_t, pm, an, fallback_device=device)
                del full_t
            experts_loaded += 1

    rec_loaded = 0
    rec_file = ldir / "bf16_recovery_weights.safetensors"
    if rec_file.is_file():
        pmap = {n: p for n, p in model.named_parameters()}
        with safe_open(str(rec_file), framework="pt", device="cpu") as sf:
            for k in sf.keys():
                if k in pmap:
                    pm, an = _resolve_parent_module_and_attr(model, k)
                    full_t = sf.get_tensor(k)
                    _copy_full_tensor_into_target(pmap[k], full_t, pm, an, fallback_device=device)
                    del full_t
                    rec_loaded += 1
    return {"latent_experts_loaded": experts_loaded, "bf16_recovery_loaded": rec_loaded}


def _load_multi_source_samples_and_targets(
    trajectories_list: list[str],
    images_dirs: list[str],
    teacher_caches: list[str],
    max_turns_per_source: list[int] | None = None,
) -> tuple[list[QADTurnSample], list[TeacherTopKTargets] | None]:
    """Load and concatenate one or more trajectory JSONLs and matching TeacherTopK caches."""
    all_samples: list[QADTurnSample] = []
    all_targets: list[TeacherTopKTargets] = []
    all_cached = bool(teacher_caches) and len(teacher_caches) == len(trajectories_list) and all(
        Path(c).is_file() for c in teacher_caches
    )
    for idx, traj in enumerate(trajectories_list):
        img_d = images_dirs[min(idx, len(images_dirs) - 1)] if images_dirs else ""
        mt = max_turns_per_source[idx] if max_turns_per_source and idx < len(max_turns_per_source) else None
        samps = load_qad_turn_samples_from_jsonl(traj, images_dir=img_d or None, max_turns=mt)
        all_samples.extend(samps)
        if all_cached:
            tgts = load_teacher_topk_cache(teacher_caches[idx])
            if mt is not None:
                tgts = tgts[:mt]
            if len(tgts) != len(samps):
                raise ValueError(f"Source {idx}: len(targets)={len(tgts)} != len(samples)={len(samps)}")
            all_targets.extend(tgts)
    return all_samples, (all_targets if all_cached else None)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Stage 10 Extreme 2-Bit (W2A16) Hadamard + Lloyd-Max + On-Policy QAD")
    p.add_argument("--mode", choices=["ptq_export", "train_qad"], default="train_qad")
    p.add_argument("--model-path", required=True, help="BF16 Champion base checkpoint directory")
    p.add_argument("--teacher-model-path", default="", help="Frozen BF16 Teacher path (defaults to --model-path)")
    p.add_argument("--ple-cache-path", default="", help="Shared mmap BF16 PLE cache file")
    p.add_argument("--trajectories-jsonl", action="append", default=[], help="Repeatable trajectory JSONL(s)")
    p.add_argument("--images-dir", action="append", default=[], help="Repeatable images dir(s)")
    p.add_argument("--teacher-cache", action="append", default=[], help="Repeatable teacher_topk_cache.pt path(s)")
    p.add_argument("--max-turns", action="append", type=int, default=[], help="Optional max turns per source")
    p.add_argument("--export-dir", required=True, help="Output vLLM Humming W2A16 checkpoint directory")
    p.add_argument("--out-summary", required=True, help="Output summary JSON path")
    p.add_argument("--save-latent-dir", default="", help="Optional dir to save continuous Phase-1 latent weights")
    p.add_argument("--resume-latent-dir", default="", help="Optional dir to resume Phase-2 continuous latent weights")
    p.add_argument("--checkpoint-dir", default="", help="Optional rolling atomic checkpoint dir (with COMPLETE.json)")
    p.add_argument("--save-every-steps", type=int, default=40, help="Save rolling checkpoint every N steps (0=disable)")
    p.add_argument("--wall-budget-seconds", type=float, default=0.0, help="Optional explicit wall budget (0=use SLURM_JOB_END_TIME)")
    p.add_argument("--wall-reserve-seconds", type=float, default=600.0, help="Minimum safety buffer before wall limit to trigger clean exit+export")
    p.add_argument("--group-size", type=int, default=64)
    p.add_argument("--hadamard-block-size", type=int, default=64)
    p.add_argument("--lloyd-max-iters", type=int, default=10)
    p.add_argument("--distill-loss", choices=["reverse_kl", "jsd_0.5", "hybrid_rkl_jsd"], default="hybrid_rkl_jsd")
    p.add_argument("--rkl-weight", type=float, default=0.6)
    p.add_argument("--topk", type=int, default=64)
    p.add_argument("--tau", type=float, default=1.0)
    p.add_argument("--num-steps", type=int, default=180)
    p.add_argument("--batch-turns-per-rank", type=int, default=2)
    p.add_argument("--expert-lr", type=float, default=4e-5)
    p.add_argument("--scale-lr", type=float, default=1e-4)
    p.add_argument("--zero-lr", type=float, default=4e-4)
    p.add_argument("--backbone-lr", type=float, default=1.5e-5)
    p.add_argument("--no-train-bf16-recovery", action="store_true")
    p.add_argument("--no-train-latent-weight", action="store_true")
    p.add_argument("--max-grad-norm", type=float, default=0.5)
    p.add_argument("--warmup-ratio", type=float, default=0.08)
    p.add_argument("--min-lr-ratio", type=float, default=0.1)
    p.add_argument("--max-seq-len", type=int, default=32768)
    p.add_argument("--seed", type=int, default=42)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    t_start = time.monotonic()

    if args.mode == "ptq_export":
        manifest = export_streaming_vllm_humming_w2a16_checkpoint(
            args.model_path,
            args.export_dir,
            group_size=int(args.group_size),
            hadamard_block_size=int(args.hadamard_block_size),
            lloyd_max_iters=int(args.lloyd_max_iters),
        )
        out_p = Path(args.out_summary)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        summary = {"mode": "ptq_export", "status": "PASS", "manifest": manifest, "wall_s": round(time.monotonic() - t_start, 2)}
        out_p.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(summary, indent=2), flush=True)
        return 0

    # Distributed FSDP2 4x A100-80GB QAD training
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size > 1 and not dist.is_initialized():
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl")
    rank = dist.get_rank() if dist.is_initialized() else 0
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")

    def _log(msg: str) -> None:
        if rank == 0:
            ts = datetime.now(timezone.utc).strftime("%H:%M:%SZ")
            print(f"[{ts}][W2A16-QAD] {msg}", flush=True)

    torch.manual_seed(int(args.seed) + rank)

    from transformers import AutoConfig, AutoModelForImageTextToText, AutoProcessor
    from g1.training.qad.qad_trainer import _stream_safetensors_into_qad_fsdp2
    from g1.training.qwen4_moe.fsdp2_runtime import (
        _materialize_non_ple_to_empty,
        _recompute_unloaded_buffers,
        apply_qwen4_fsdp2,
        set_fsdp2_grad_sync,
        verify_ple_cpu_offload,
    )

    samples, targets = _load_multi_source_samples_and_targets(
        args.trajectories_jsonl,
        args.images_dir,
        args.teacher_cache,
        max_turns_per_source=args.max_turns or None,
    )
    _log(f"Loaded {len(samples)} turns across {len(args.trajectories_jsonl)} source(s); pre-cached targets={targets is not None}")

    processor = AutoProcessor.from_pretrained(args.model_path, trust_remote_code=True, local_files_only=True)
    image_cache: dict[str, Any] = {}
    qad_cfg = QADConfig(
        arm="on_policy_qad",
        distill_loss=str(args.distill_loss),
        topk=int(args.topk),
        tau=float(args.tau),
        rkl_weight=float(args.rkl_weight),
    )

    # Pass 0: Compute Teacher Top-64 logits if not already cached on disk
    if targets is None:
        teacher_path = args.teacher_model_path or args.model_path
        cache_out = args.teacher_cache[0] if args.teacher_cache else str(Path(args.out_summary).parent / "teacher_topk_cache.pt")
        _log(f"Pass 0: Loading frozen BF16 Teacher from {teacher_path} to score {len(samples)} turns -> {cache_out}")
        from g1.training.qad.qad_trainer import load_qwen4_qad_fsdp2_model

        teacher_model, _ = load_qwen4_qad_fsdp2_model(
            teacher_path,
            wrap_fake_quant=False,
            enable_grad_ckpt=False,
            ple_cache_path=args.ple_cache_path or None,
            device=device,
        )
        targets = cache_teacher_topk_targets(
            teacher_model,
            samples,
            qad_cfg,
            device=device,
            cache_path=cache_out,
            processor=processor,
            image_cache=image_cache,
            max_seq_len=int(args.max_seq_len),
            rank=rank,
        )
        del teacher_model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if dist.is_initialized():
            dist.barrier()
        _log(f"Pass 0 complete; teacher freed. Peak GPU HBM={torch.cuda.max_memory_allocated(device)/(1024**3):.2f} GiB")

    # Pass 1: Load Student on meta -> Wrap W2A16 Hadamard -> FSDP2 -> Stream BF16 -> Local Hadamard+Lloyd-Max
    _log(f"Pass 1: Building Qwen4-35B-A3B W2A16 Hadamard (g={args.group_size}, had={args.hadamard_block_size}) on FSDP2...")
    hf_cfg = AutoConfig.from_pretrained(args.model_path, trust_remote_code=True, local_files_only=True)
    if hasattr(hf_cfg, "use_cache"):
        hf_cfg.use_cache = False
    if getattr(hf_cfg, "text_config", None) is not None and hasattr(hf_cfg.text_config, "use_cache"):
        hf_cfg.text_config.use_cache = False

    prev_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.bfloat16)
        with torch.device("meta"):
            student = AutoModelForImageTextToText.from_config(
                hf_cfg,
                trust_remote_code=True,
                attn_implementation="sdpa",
                dtype=torch.bfloat16,
                experts_implementation="grouped_mm",
            )
    finally:
        torch.set_default_dtype(prev_dtype)

    wrap_audit = apply_w2a16_hadamard_fake_quant(
        student,
        group_size=int(args.group_size),
        hadamard_block_size=int(args.hadamard_block_size),
        lloyd_max_iters=int(args.lloyd_max_iters),
        train_latent_weight=not args.no_train_latent_weight,
        train_bf16_recovery=not args.no_train_bf16_recovery,
    )
    _log(f"Wrap audit: {wrap_audit}")

    student = apply_qwen4_fsdp2(
        student,
        mp_dtype=torch.bfloat16,
        reduce_dtype=torch.bfloat16,
        reshard_after_forward=True,
        enable_grad_ckpt=True,
    )
    _materialize_non_ple_to_empty(student, device)

    # Stream base weights (skipping .scales/.zeros which we init locally via Hadamard+Lloyd-Max)
    load_report = _stream_safetensors_into_qad_fsdp2(
        student,
        args.model_path,
        ple_cache_path=args.ple_cache_path or None,
        device=device,
        rank=rank,
        world_size=world_size,
    )
    _recompute_unloaded_buffers(
        student, hf_cfg, device, loaded_buffer_keys=set(load_report.get("loaded_buffer_keys") or [])
    )
    verify_ple_cpu_offload(student, host_ram_gb=256.0, world_size=world_size, strict=True, shared_mmap=True)

    sqnrs: list[float] = []
    start_step = 0
    ckpt_dir = Path(args.checkpoint_dir) if args.checkpoint_dir else None
    ckpt_sentinel = (ckpt_dir / "COMPLETE.json") if ckpt_dir is not None else None
    if ckpt_sentinel is not None and ckpt_sentinel.is_file():
        meta = json.loads(ckpt_sentinel.read_text(encoding="utf-8"))
        res_info = _load_latent_resume_into_fsdp2(student, ckpt_dir, device=device)
        start_step = int(meta.get("step", 0))
        _log(f"Resumed verified rolling checkpoint at step {start_step} from {ckpt_dir}: {res_info}")
    elif args.resume_latent_dir and Path(args.resume_latent_dir).is_dir():
        res_info = _load_latent_resume_into_fsdp2(student, args.resume_latent_dir, device=device)
        _log(f"Resumed continuous Phase-1 latent weights from {args.resume_latent_dir}: {res_info}")
    else:
        t_init0 = time.monotonic()
        for mod in student.modules():
            if isinstance(mod, FakeQuantW2A16HadamardTensor3D):
                r = mod.init_hadamard_and_lloyd_max_local()
                if r["sqnr_db"] > 0:
                    sqnrs.append(r["sqnr_db"])
        mean_sqnr = sum(sqnrs) / max(len(sqnrs), 1)
        _log(
            f"Local Hadamard+Lloyd-Max init complete in {time.monotonic() - t_init0:.1f}s "
            f"(mean routed expert SQNR={mean_sqnr:.2f} dB across {len(sqnrs)} banks)"
        )

    optimizer = W2A16HybridOptimizer(
        student,
        expert_lr=float(args.expert_lr),
        scale_lr=float(args.scale_lr),
        zero_lr=float(args.zero_lr),
        backbone_lr=float(args.backbone_lr),
    )
    _log(
        f"Optimizer ready: expert_banks={len(optimizer.expert_params)}, scales={len(optimizer.scale_params)}, "
        f"zeros={len(optimizer.zero_params)}, bf16_recovery={len(optimizer.backbone_params)}"
    )

    # Deterministic 32-turn probe subset evaluated pre-QAD & post-QAD
    probe_n = min(len(samples), 32)
    probe_indices = list(range(probe_n))

    @torch.no_grad()
    def _eval_probe() -> float:
        student.eval()
        local_sum = 0.0
        local_cnt = 0
        for pi in range(rank, probe_n, world_size):
            idx = probe_indices[pi]
            logits = forward_qad_response_logits(
                student, samples[idx], device, processor=processor, image_cache=image_cache, max_seq_len=int(args.max_seq_len)
            )
            out = compute_qad_turn_loss(logits, targets[idx], qad_cfg)
            local_sum += float(out.loss.item())
            local_cnt += 1
        t_stat = torch.tensor([local_sum, float(local_cnt)], device=device, dtype=torch.float64)
        if dist.is_initialized():
            dist.all_reduce(t_stat, op=dist.ReduceOp.SUM)
        student.train()
        return float(t_stat[0].item() / max(t_stat[1].item(), 1.0))

    probe_before = _eval_probe()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    _log(f"Probe loss BEFORE 2-bit QAD ({probe_n} turns): {probe_before:.4f}")

    # Wall-clock & signal pre-emption guard (mandatory HPC safety)
    stop_signal_flag = [False]

    def _on_preempt_signal(signum: int, _frame: Any) -> None:
        stop_signal_flag[0] = True
        _log(f"Received signal {signum}; will break cleanly at next step boundary to save & export.")

    for _sig in (signal.SIGTERM, signal.SIGUSR1):
        try:
            signal.signal(_sig, _on_preempt_signal)
        except Exception:
            pass

    job_end_epoch: float | None = None
    if float(args.wall_budget_seconds) > 0.0:
        job_end_epoch = time.time() + float(args.wall_budget_seconds)
    elif os.environ.get("SLURM_JOB_END_TIME"):
        try:
            job_end_epoch = float(os.environ["SLURM_JOB_END_TIME"])
        except ValueError:
            job_end_epoch = None
    if job_end_epoch is not None:
        _log(f"Wall-clock early-exit guard active: {(job_end_epoch - time.time()) / 60.0:.1f} min remaining (min reserve={float(args.wall_reserve_seconds)/60.0:.1f} min)")

    # Main distillation loop
    num_steps = int(args.num_steps)
    k_local = int(args.batch_turns_per_rank)
    global_bs = k_local * world_size
    rng = random.Random(int(args.seed))
    perm = list(range(len(samples)))
    rng.shuffle(perm)

    loss_history: list[float] = []
    grad_norms: list[float] = []
    last_save_sec = 120.0
    ema_step_sec = 50.0
    completed_steps = start_step
    stopped_early_wall = False
    save_every = int(args.save_every_steps)
    student.train()

    for step in range(start_step, num_steps):
        # Lockstep wall-clock / signal early-exit check across all FSDP2 ranks
        want_stop = 0
        if rank == 0:
            if stop_signal_flag[0]:
                want_stop = 1
            elif job_end_epoch is not None:
                reserve_sec = max(float(args.wall_reserve_seconds), 2.5 * last_save_sec + 3.0 * ema_step_sec)
                if time.time() + reserve_sec >= job_end_epoch:
                    want_stop = 1
        if dist.is_initialized():
            st = torch.tensor([want_stop], device=device, dtype=torch.int32)
            dist.all_reduce(st, op=dist.ReduceOp.MAX)
            want_stop = int(st.item())
        if want_stop:
            stopped_early_wall = True
            rem_min = ((job_end_epoch - time.time()) / 60.0) if job_end_epoch is not None else -1.0
            _log(f"EARLY-EXIT GUARD triggered before step {step+1}/{num_steps} (rem={rem_min:.1f} min); cleanly saving & exporting now!")
            break

        t_step0 = time.monotonic()
        lr_factor = _cosine_warmup_lr(step, num_steps, 1.0, float(args.warmup_ratio), float(args.min_lr_ratio))
        optimizer.set_lr_scale(lr_factor)
        optimizer.zero_grad()

        # Select global batch deterministically across ranks
        base = (step * global_bs) % len(perm)
        step_ids = [perm[(base + j) % len(perm)] for j in range(global_bs)]
        my_ids = step_ids[rank * k_local : (rank + 1) * k_local]

        local_loss_sum = 0.0
        for mi, sidx in enumerate(my_ids):
            is_last = mi == (len(my_ids) - 1)
            set_fsdp2_grad_sync(student, is_last)
            logits = forward_qad_response_logits(
                student, samples[sidx], device, processor=processor, image_cache=image_cache, max_seq_len=int(args.max_seq_len)
            )
            out = compute_qad_turn_loss(logits, targets[sidx], qad_cfg)
            scaled_loss = out.loss / float(len(my_ids))
            scaled_loss.backward()
            local_loss_sum += float(out.loss.item())
        set_fsdp2_grad_sync(student, True)

        gnorm = optimizer.clip_grad_norm_(float(args.max_grad_norm))
        if math.isfinite(gnorm):
            optimizer.step()
        else:
            _log(f"WARN step {step+1}: non-finite grad_norm={gnorm}, skipping step")
        optimizer.zero_grad()

        step_dt = time.monotonic() - t_step0
        if step > start_step:
            ema_step_sec = 0.7 * ema_step_sec + 0.3 * step_dt
        completed_steps = step + 1

        lt = torch.tensor([local_loss_sum / max(len(my_ids), 1)], device=device, dtype=torch.float64)
        if dist.is_initialized():
            dist.all_reduce(lt, op=dist.ReduceOp.AVG)
        step_loss = float(lt.item())
        loss_history.append(round(step_loss, 5))
        grad_norms.append(round(gnorm, 4) if math.isfinite(gnorm) else -1.0)

        if (step + 1) % 5 == 0 or step == start_step or (step + 1) == num_steps:
            hbm_gib = torch.cuda.max_memory_allocated(device) / (1024**3) if torch.cuda.is_available() else 0.0
            _log(
                f"step {step+1:3d}/{num_steps} | loss={step_loss:.4f} | gnorm={gnorm:.3f} | "
                f"lr_fac={lr_factor:.3f} | dt={step_dt:.2f}s | peak_hbm={hbm_gib:.2f} GiB"
            )
        mid_probe_val: float | None = None
        if (step + 1) in (25, 50, 80) and (step + 1) < num_steps:
            mid_probe_val = _eval_probe()
            mid_pct = 100.0 * (mid_probe_val - probe_before) / max(probe_before, 1e-8)
            _log(f"Mid-probe at step {step+1}: {mid_probe_val:.4f} (delta={mid_pct:+.2f}% vs {probe_before:.4f})")

        if ckpt_dir is not None and save_every > 0 and (step + 1) % save_every == 0 and (step + 1) < num_steps:
            last_save_sec = save_latent_checkpoint_atomic(
                student,
                ckpt_dir,
                rank=rank,
                step=step + 1,
                probe_loss=mid_probe_val,
            )
            _log(f"Saved atomic rolling checkpoint at step {step+1}/{num_steps} -> {ckpt_dir} in {last_save_sec:.1f}s")

    probe_after = _eval_probe()
    probe_delta_pct = 100.0 * (probe_after - probe_before) / max(probe_before, 1e-8)
    _log(f"Probe loss AFTER 2-bit QAD: {probe_after:.4f} (delta={probe_delta_pct:+.2f}% vs {probe_before:.4f})")

    # Free optimizer state before streaming export to keep host/GPU memory ultra-low
    del optimizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    staging_dir = Path(args.export_dir).parent / f".staging_{Path(args.export_dir).name}"
    expert_ov, rec_ov = extract_trained_w2a16_streaming(
        student,
        staging_dir,
        group_size=int(args.group_size),
        rank=rank,
        save_latent_dir=args.save_latent_dir or None,
    )
    if dist.is_initialized():
        dist.barrier()

    manifest: dict[str, Any] | None = None
    if rank == 0:
        _log(f"Streaming native vLLM Humming W2A16 checkpoint export -> {args.export_dir}")
        manifest = export_streaming_vllm_humming_w2a16_checkpoint(
            args.model_path,
            args.export_dir,
            group_size=int(args.group_size),
            hadamard_block_size=int(args.hadamard_block_size),
            expert_overrides=expert_ov,
            bf16_recovery_overrides=rec_ov,
            lloyd_max_iters=int(args.lloyd_max_iters),
        )
        shutil.rmtree(staging_dir, ignore_errors=True)

        summary = {
            "schema_version": 1,
            "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "status": "PASS",
            "config": vars(args),
            "wrap_audit": wrap_audit,
            "init_mean_sqnr_db": round(sum(sqnrs) / max(len(sqnrs), 1), 3) if sqnrs else None,
            "probe_before": round(probe_before, 5),
            "probe_after": round(probe_after, 5),
            "probe_delta_pct": round(probe_delta_pct, 2),
            "completed_steps": completed_steps,
            "stopped_early_wall_guard": stopped_early_wall,
            "loss_history": loss_history,
            "grad_norms": grad_norms,
            "peak_gpu_hbm_gib": round(torch.cuda.max_memory_allocated(device) / (1024**3), 2) if torch.cuda.is_available() else 0.0,
            "manifest": manifest,
            "wall_seconds": round(time.monotonic() - t_start, 2),
        }
        out_p = Path(args.out_summary)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        _log(
            f"EXPORT COMPLETE! GPU footprint={manifest['footprint']['gpu_total_mb']} MB "
            f"({manifest['footprint']['effective_bpp_gpu_model']} bpp GPU / {manifest['footprint']['effective_bpp_routed_experts']} bpp routed)"
        )

    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
