"""Mixed-precision W4A16 affine/symmetric quantization grid for Stage 8 QAD <-> Stage 9 Marlin/MLX parity.

Locks the exact 4-bit group quantization grid (``group_size in {64, 128}``) used by
``vLLM Marlin / compressed-tensors`` and ``MLX mx.quantize`` so Stage 8 fake-quantized
on-policy QAD matches Stage 9 deployment bit-for-bit in the forward pass.

Mixed-precision policy for ``Qwen/Qwen4-35B-A3B``:
  - Quantize to W4A16 (``group_size=64`` or ``128``):
      * 256 routed MoE experts (``mlp.experts.*``)
      * Layer-2 PLE / Engram table (``engram*``, ``ple*``)
  - Preserve strictly in BF16 (fail-closed):
      * Vision Encoder / projector (``visual.*``, HARD invariant)
      * MoE Router Gate (``mlp.gate``, ``*.router``, HARD invariant)
      * Shared Expert (``mlp.shared_expert.*``), Gated DeltaNet (``linear_attn.*``),
        Attention (``self_attn.*``), ``lm_head``, ``embed_tokens``, norms, and MTP.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

QuantLayerClass = Literal["bf16_preserved", "w4_routed_expert", "w4_ple_table"]

ALLOWED_GROUP_SIZES: frozenset[int] = frozenset({64, 128})
_SCALE_EPS: float = 1e-8
_AFFINE_QMIN: float = 0.0
_AFFINE_QMAX: float = 15.0
_SYMMETRIC_QMIN: float = -8.0
_SYMMETRIC_QMAX: float = 7.0

_VISION_EXACT_SEGMENTS: frozenset[str] = frozenset(
    {
        "visual",
        "vision_tower",
        "vision_model",
        "vision_encoder",
        "mmproj",
        "multi_modal_projector",
        "patch_embed",
    }
)
_ROUTER_EXACT_SEGMENTS: frozenset[str] = frozenset(
    {
        "router",
        "routing_gate",
        "shared_expert_gate",
    }
)
_MOE_PARENT_SEGMENTS: frozenset[str] = frozenset(
    {
        "mlp",
        "moe",
        "block_sparse_moe",
        "sparse_moe",
    }
)
_SHARED_EXPERT_SEGMENTS: frozenset[str] = frozenset(
    {
        "shared_expert",
        "shared_experts",
    }
)
_DELTANET_SEGMENTS: frozenset[str] = frozenset(
    {
        "linear_attn",
        "deltanet",
        "gated_deltanet",
    }
)
_ATTENTION_SEGMENTS: frozenset[str] = frozenset(
    {
        "self_attn",
        "qsa",
        "attn",
        "attention",
    }
)
_LM_HEAD_SEGMENTS: frozenset[str] = frozenset(
    {
        "lm_head",
        "embed_tokens",
        "mtp",
    }
)
_HYPER_CONNECTION_SEGMENTS: frozenset[str] = frozenset(
    {
        "hc_norm",
        "input_mix_weight_down",
        "input_mix_weight_up",
        "block_inject_weight",
        "input_mix_weight_down_block_inject",
    }
)
_PLE_NON_TABLE_SUBSTRINGS: tuple[str, ...] = (
    "conv",
    "proj",
    "norm",
    "multiplier",
    "hashstats",
    "token_lookup",
    "offset",
    "vocab_size",
)


@dataclass(frozen=True)
class MixedPrecisionGridConfig:
    """Locked mixed-precision W4A16 grid specification for Stage 8 QAD and Stage 9 export."""

    bits: int = 4
    group_size: int = 64
    symmetric: bool = False
    integer_zero_point: bool = False
    quantize_routed_experts: bool = True
    quantize_ple_table: bool = True
    preserve_vision_bf16: bool = True
    preserve_router_gate_bf16: bool = True
    preserve_deltanet_bf16: bool = True
    preserve_attention_bf16: bool = True
    preserve_shared_expert_bf16: bool = True
    preserve_lm_head_bf16: bool = True

    def validate(self) -> None:
        if type(self.bits) is not int or self.bits != 4:
            raise ValueError(f"Only 4-bit quantization is supported (bits == 4), got bits={self.bits!r}")
        if type(self.group_size) is not int or self.group_size not in ALLOWED_GROUP_SIZES:
            raise ValueError(
                f"group_size must be in {sorted(ALLOWED_GROUP_SIZES)} to match MLX mx.quantize & "
                f"vLLM Marlin W4A16, got group_size={self.group_size!r}"
            )
        if type(self.symmetric) is not bool:
            raise ValueError(f"symmetric must be a bool, got {self.symmetric!r}")
        if type(self.integer_zero_point) is not bool:
            raise ValueError(f"integer_zero_point must be a bool, got {self.integer_zero_point!r}")
        if self.preserve_vision_bf16 is not True:
            raise ValueError(
                "HARD INVARIANT violated: preserve_vision_bf16 must be True "
                "(Vision Encoder / mmproj must remain in BF16)"
            )
        if self.preserve_router_gate_bf16 is not True:
            raise ValueError(
                "HARD INVARIANT violated: preserve_router_gate_bf16 must be True "
                "(MoE router gate must remain in BF16)"
            )
        for field_name in (
            "quantize_routed_experts",
            "quantize_ple_table",
            "preserve_deltanet_bf16",
            "preserve_attention_bf16",
            "preserve_shared_expert_bf16",
            "preserve_lm_head_bf16",
        ):
            val = getattr(self, field_name)
            if type(val) is not bool:
                raise ValueError(f"{field_name} must be a bool, got {val!r}")


def _is_ple_segment(seg: str) -> bool:
    return (
        "engram" in seg
        or "ngram_embedding" in seg
        or seg == "ple"
        or seg.startswith("ple_")
        or seg.endswith("_ple")
        or "per_layer_embed" in seg
    )


def _is_ple_non_table_segment(seg: str) -> bool:
    return any(tok in seg for tok in _PLE_NON_TABLE_SUBSTRINGS)


def _is_hyper_connection_segment(seg: str) -> bool:
    return "hyper_connection" in seg or seg in _HYPER_CONNECTION_SEGMENTS


def classify_qwen4_quant_layer(
    module_name: str,
    cfg: MixedPrecisionGridConfig,
) -> QuantLayerClass:
    """Classify a Qwen4-35B-A3B module into its Stage 8/9 quantization tier (fail-closed).

    Returns one of:
      - ``"bf16_preserved"``: Vision, MoE router gate, shared expert, shared_expert_gate,
        DeltaNet, attention, hyper-connections, PLE conv/proj/norm/multipliers, LM head,
        embeddings, norms, MTP, or any unrecognized module (fail-closed).
      - ``"w4_routed_expert"``: Routed MoE expert linear weights (e.g. ``mlp.experts.*.gate_proj``,
        ``mlp.experts.gate_up_proj``, ``mlp.experts.down_proj``).
      - ``"w4_ple_table"``: Layer-2 PLE / Engram lookup table (``ngram_embedding``, ``engram*``, ``ple.table``).
    """
    cfg.validate()
    if not isinstance(module_name, str) or not module_name.strip():
        raise ValueError(f"module_name must be a non-empty string, got {module_name!r}")

    parts = [p for p in module_name.strip().lower().split(".") if p]
    if not parts:
        raise ValueError(f"module_name must contain at least one path segment, got {module_name!r}")

    # 1. HARD BF16 INVARIANT: Vision encoder / mmproj (even if a vision block has an MLP).
    for seg in parts:
        if seg in _VISION_EXACT_SEGMENTS or seg.startswith(("visual_", "vision_")):
            return "bf16_preserved"

    # 2. HARD BF16 INVARIANT: MoE router gate (`mlp.gate`, `*.router`, `shared_expert_gate`).
    # Carefully distinguishes exact `gate` (router) from `gate_proj` / `gate_up_proj` (expert MLP).
    for idx, seg in enumerate(parts):
        if seg in _ROUTER_EXACT_SEGMENTS:
            return "bf16_preserved"
        if seg == "gate":
            # Any standalone `.gate` segment (e.g. `mlp.gate`, `moe.gate`, `mlp.gate.weight`)
            # is a router/gating layer rather than a routed expert projection (`gate_proj`).
            if idx > 0 and parts[idx - 1] in _MOE_PARENT_SEGMENTS:
                return "bf16_preserved"
            return "bf16_preserved"

    # 3. Norms, HyperConnections, MTP draft layers, shared expert, DeltaNet, Attention, and LM head / base embeddings.
    for seg in parts:
        if "norm" in seg:
            return "bf16_preserved"
        if _is_hyper_connection_segment(seg):
            return "bf16_preserved"
        if seg in _SHARED_EXPERT_SEGMENTS:
            return "bf16_preserved"
        if seg in _DELTANET_SEGMENTS:
            return "bf16_preserved"
        if seg in _ATTENTION_SEGMENTS:
            return "bf16_preserved"
        if seg in _LM_HEAD_SEGMENTS:
            return "bf16_preserved"

    # 4. Layer-2 PLE / Engram host-RAM table -> W4 if enabled; small PLE projections/conv/norms stay BF16.
    if any(_is_ple_segment(seg) for seg in parts):
        if any(_is_ple_non_table_segment(seg) for seg in parts):
            return "bf16_preserved"
        return "w4_ple_table" if cfg.quantize_ple_table else "bf16_preserved"

    # 5. Routed MoE experts (`mlp.experts.*.gate_proj`, `mlp.experts.gate_up_proj`, etc.) -> W4 if enabled.
    if "experts" in parts:
        return "w4_routed_expert" if cfg.quantize_routed_experts else "bf16_preserved"

    # 6. Fail-closed default: never accidentally quantize an unrecognized layer.
    return "bf16_preserved"


def _validate_weight_and_group(weight: torch.Tensor, group_size: int) -> tuple[tuple[int, ...], int]:
    if not isinstance(weight, torch.Tensor):
        raise TypeError(f"weight must be a torch.Tensor, got {type(weight).__name__}")
    if weight.ndim not in {2, 3}:
        raise ValueError(
            f"Expected 2D [out, in] or 3D [E, out, in] weight tensor, got shape {tuple(weight.shape)}"
        )
    if type(group_size) is not int or group_size not in ALLOWED_GROUP_SIZES:
        raise ValueError(
            f"group_size must be in {sorted(ALLOWED_GROUP_SIZES)}, got {group_size!r}"
        )
    in_features = int(weight.shape[-1])
    if in_features <= 0 or in_features % group_size != 0:
        raise ValueError(
            f"in_features ({in_features}) must be a positive multiple of group_size ({group_size})"
        )
    return tuple(weight.shape), in_features // group_size


def _compute_affine_params(
    w_grp: torch.Tensor,
    *,
    scales: torch.Tensor | None = None,
    integer_zero_point: bool = False,
    scale_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute affine (scales, zeros) in float32 for grouped weights [*leading, G, group_size].

    When ``integer_zero_point=True``, extends the quantization interval to include ``0.0`` and
    rounds zero-points to exact 4-bit integers ``z_int = clamp(round(-w_min / scale), 0, 15)``,
    matching ``vLLM`` Marlin ``compressed-tensors`` asymmetric ``uint4`` (``pack-quantized``)
    and ``MLX`` affine (``biases = -z_int * scale``) to 0-ULP.
    """
    if integer_zero_point:
        zeros_ref = torch.zeros_like(w_grp[..., 0])
        w_min = torch.minimum(w_grp.amin(dim=-1), zeros_ref)
        w_max = torch.maximum(w_grp.amax(dim=-1), zeros_ref)
        if scales is None:
            raw_scale = (w_max - w_min) / _AFFINE_QMAX
            eff_scales = torch.clamp(raw_scale, min=_SCALE_EPS)
        else:
            eff_scales = scales.to(device=w_grp.device, dtype=torch.float32).clamp(min=_SCALE_EPS)
        if scale_dtype is not None and scale_dtype != torch.float32:
            eff_scales = eff_scales.to(dtype=scale_dtype).to(torch.float32).clamp(min=_SCALE_EPS)
        zeros = torch.clamp(torch.round(-w_min / eff_scales), _AFFINE_QMIN, _AFFINE_QMAX)
        return eff_scales, zeros

    w_min = w_grp.amin(dim=-1)
    if scales is None:
        w_max = w_grp.amax(dim=-1)
        raw_scale = (w_max - w_min) / _AFFINE_QMAX
        degenerate = raw_scale < _SCALE_EPS
        fallback_scale = torch.clamp(w_min.abs(), min=_SCALE_EPS)
        eff_scales = torch.where(degenerate, fallback_scale, raw_scale)
    else:
        eff_scales = scales.to(device=w_grp.device, dtype=torch.float32).clamp(min=_SCALE_EPS)
    if scale_dtype is not None and scale_dtype != torch.float32:
        eff_scales = eff_scales.to(dtype=scale_dtype).to(torch.float32).clamp(min=_SCALE_EPS)
    zeros = -w_min / eff_scales
    return eff_scales, zeros


def _compute_symmetric_scales(
    w_grp: torch.Tensor,
    *,
    scales: torch.Tensor | None = None,
    scale_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Compute symmetric scales in float32 for signed 4-bit [-8, 7] grouped weights."""
    if scales is None:
        abs_max = w_grp.abs().amax(dim=-1)
        eff_scales = torch.clamp(abs_max / _SYMMETRIC_QMAX, min=_SCALE_EPS)
    else:
        eff_scales = scales.to(device=w_grp.device, dtype=torch.float32).clamp(min=_SCALE_EPS)
    if scale_dtype is not None and scale_dtype != torch.float32:
        eff_scales = eff_scales.to(dtype=scale_dtype).to(torch.float32).clamp(min=_SCALE_EPS)
    return eff_scales


def pack_w4a16_affine(
    weight: torch.Tensor,
    group_size: int = 64,
    *,
    symmetric: bool = False,
    scales: torch.Tensor | None = None,
    integer_zero_point: bool = False,
    scale_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize 2D ``[out, in]`` or 3D ``[E, out, in]`` weights along the last dim into W4A16.

    Returns ``(q_int, scales, zeros)``:
      - ``q_int``: ``uint8`` in ``[0, 15]`` (affine) or ``int8`` in ``[-8, 7]`` (symmetric),
        matching ``weight.shape``.
      - ``scales``: ``float32`` of shape ``(*weight.shape[:-1], in_features // group_size)``
        (optionally pre-rounded to ``scale_dtype``, e.g. ``torch.bfloat16`` for vLLM Marlin).
      - ``zeros``: ``float32`` of shape ``(*weight.shape[:-1], in_features // group_size)``
        (all zeros when ``symmetric=True``; exact integer values in ``[0, 15]`` when
        ``integer_zero_point=True``).
    """
    orig_shape, num_groups = _validate_weight_and_group(weight, group_size)
    expected_scale_shape = (*orig_shape[:-1], num_groups)
    if scales is not None and tuple(scales.shape) != expected_scale_shape:
        raise ValueError(
            f"Expected scales shape {expected_scale_shape}, got {tuple(scales.shape)}"
        )

    w_grp = weight.detach().to(torch.float32).reshape(*orig_shape[:-1], num_groups, group_size)

    if symmetric:
        eff_scales = _compute_symmetric_scales(w_grp, scales=scales, scale_dtype=scale_dtype)
        zeros = torch.zeros_like(eff_scales)
        u = w_grp / eff_scales.unsqueeze(-1)
        q_int = torch.clamp(torch.round(u), _SYMMETRIC_QMIN, _SYMMETRIC_QMAX).to(torch.int8)
    else:
        eff_scales, zeros = _compute_affine_params(
            w_grp,
            scales=scales,
            integer_zero_point=integer_zero_point,
            scale_dtype=scale_dtype,
        )
        if integer_zero_point:
            u = w_grp / eff_scales.unsqueeze(-1) + zeros.unsqueeze(-1)
        else:
            w_min_exp = w_grp.amin(dim=-1, keepdim=True)
            u = (w_grp - w_min_exp) / eff_scales.unsqueeze(-1)
        q_int = torch.clamp(torch.round(u), _AFFINE_QMIN, _AFFINE_QMAX).to(torch.uint8)

    return q_int.reshape(orig_shape), eff_scales, zeros


def dequantize_w4a16_affine(
    q_int: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor,
    *,
    symmetric: bool = False,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Exact inverse of :func:`pack_w4a16_affine`.

    Computes ``(q_int - zeros) * scales`` (affine) or ``q_int * scales`` (symmetric)
    per group in float32 (optionally cast to ``dtype``).
    """
    if q_int.ndim not in {2, 3}:
        raise ValueError(f"Expected 2D or 3D q_int tensor, got shape {tuple(q_int.shape)}")
    if scales.ndim != q_int.ndim or zeros.ndim != q_int.ndim:
        raise ValueError(
            f"Rank mismatch: q_int={tuple(q_int.shape)}, scales={tuple(scales.shape)}, zeros={tuple(zeros.shape)}"
        )
    if scales.shape != zeros.shape or scales.shape[:-1] != q_int.shape[:-1]:
        raise ValueError(
            f"Shape mismatch: q_int={tuple(q_int.shape)}, scales={tuple(scales.shape)}, zeros={tuple(zeros.shape)}"
        )
    in_features = int(q_int.shape[-1])
    num_groups = int(scales.shape[-1])
    if num_groups <= 0 or in_features % num_groups != 0:
        raise ValueError(
            f"in_features ({in_features}) is not divisible by num_groups ({num_groups})"
        )
    group_size = in_features // num_groups
    if group_size not in ALLOWED_GROUP_SIZES:
        raise ValueError(
            f"Inferred group_size ({group_size}) must be in {sorted(ALLOWED_GROUP_SIZES)}"
        )

    orig_shape = q_int.shape
    q_grp = q_int.to(torch.float32).reshape(*orig_shape[:-1], num_groups, group_size)
    s_exp = scales.to(device=q_grp.device, dtype=torch.float32).unsqueeze(-1)
    if symmetric:
        w_dq = q_grp * s_exp
    else:
        z_exp = zeros.to(device=q_grp.device, dtype=torch.float32).unsqueeze(-1)
        w_dq = (q_grp - z_exp) * s_exp

    out = w_dq.reshape(orig_shape)
    if dtype is not None and out.dtype != dtype:
        out = out.to(dtype=dtype)
    return out


class _STEReplace(torch.autograd.Function):
    """Bit-exact forward replacement with exact Straight-Through Estimator backward."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, x_quant: torch.Tensor) -> torch.Tensor:
        ctx.x_dtype = x.dtype
        return x_quant.clone()

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> tuple[torch.Tensor, None]:
        grad_x = grad_output if grad_output.dtype == ctx.x_dtype else grad_output.to(dtype=ctx.x_dtype)
        return grad_x, None


class _STERoundClamp(torch.autograd.Function):
    """Exact round-and-clamp in forward with LSQ/STE indicator gradient in backward."""

    @staticmethod
    def forward(ctx, u: torch.Tensor, q_min: float, q_max: float) -> torch.Tensor:
        in_range = (u >= (q_min - 0.5)) & (u <= (q_max + 0.5))
        ctx.save_for_backward(in_range)
        return torch.clamp(torch.round(u), q_min, q_max)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> tuple[torch.Tensor, None, None]:
        (in_range,) = ctx.saved_tensors
        return grad_output * in_range.to(dtype=grad_output.dtype), None, None


def fake_quantize_w4a16_ste(
    weight: torch.Tensor,
    group_size: int = 64,
    *,
    symmetric: bool = False,
    learnable_scales: torch.Tensor | None = None,
    integer_zero_point: bool = False,
    scale_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Fake-quantize 2D/3D weights on the exact W4A16 grid with STE gradients.

    - When ``learnable_scales is None``: computes scales on-the-fly and uses bit-exact
      forward replacement with exact identity STE backward (``dL/dw = dL/dw_dq``), matching
      ``dequantize_w4a16_affine(*pack_w4a16_affine(weight, ...))`` bit-for-bit in float32.
    - When ``learnable_scales`` is provided (shape ``(*weight.shape[:-1], in_features // group_size)``):
      uses LSQ-style smooth STE rounding so exact non-zero gradients flow into both
      ``weight`` and ``learnable_scales``, while still matching
      ``dequantize_w4a16_affine(*pack_w4a16_affine(weight, ..., scales=learnable_scales))``
      bit-for-bit in the forward pass.
    """
    orig_shape, num_groups = _validate_weight_and_group(weight, group_size)

    if learnable_scales is None:
        with torch.no_grad():
            q_int, scales, zeros = pack_w4a16_affine(
                weight.detach(),
                group_size=group_size,
                symmetric=symmetric,
                integer_zero_point=integer_zero_point,
                scale_dtype=scale_dtype,
            )
            w_dq = dequantize_w4a16_affine(
                q_int,
                scales,
                zeros,
                symmetric=symmetric,
                dtype=weight.dtype,
            )
        return _STEReplace.apply(weight, w_dq)

    expected_scale_shape = (*orig_shape[:-1], num_groups)
    if tuple(learnable_scales.shape) != expected_scale_shape:
        raise ValueError(
            f"Expected learnable_scales shape {expected_scale_shape}, got {tuple(learnable_scales.shape)}"
        )

    w_grp = weight.to(torch.float32).reshape(*orig_shape[:-1], num_groups, group_size)
    s = learnable_scales.to(device=weight.device, dtype=torch.float32).clamp(min=_SCALE_EPS)
    s_exp = s.unsqueeze(-1)

    if symmetric:
        u = w_grp / s_exp
        q_ste = _STERoundClamp.apply(u, _SYMMETRIC_QMIN, _SYMMETRIC_QMAX)
        w_dq_diff = (q_ste * s_exp).reshape(orig_shape)
        if scale_dtype is not None and scale_dtype != torch.float32:
            with torch.no_grad():
                q_exact, s_exact, z_exact = pack_w4a16_affine(
                    weight.detach(),
                    group_size=group_size,
                    symmetric=True,
                    scales=s.detach(),
                    scale_dtype=scale_dtype,
                )
                w_dq_exact = dequantize_w4a16_affine(
                    q_exact,
                    s_exact,
                    z_exact,
                    symmetric=True,
                    dtype=torch.float32,
                )
            w_dq = _STEReplace.apply(w_dq_diff, w_dq_exact)
        else:
            w_dq = w_dq_diff
    else:
        # Differentiable affine LSQ form, wrapped with _STEReplace so forward matches
        # dequantize_w4a16_affine(*pack_w4a16_affine(...)) with 0-ULP parity.
        if integer_zero_point:
            zeros_ref = torch.zeros_like(w_grp[..., :1])
            w_min_exp = torch.minimum(w_grp.detach().amin(dim=-1, keepdim=True), zeros_ref)
            z_int_exp = torch.clamp(torch.round(-w_min_exp / s_exp.detach()), _AFFINE_QMIN, _AFFINE_QMAX)
            u_diff = w_grp / s_exp + z_int_exp
            q_ste = _STERoundClamp.apply(u_diff, _AFFINE_QMIN, _AFFINE_QMAX)
            w_dq_diff = ((q_ste - z_int_exp) * s_exp).reshape(orig_shape)
        else:
            w_min_exp = w_grp.detach().amin(dim=-1, keepdim=True)
            u_diff = (w_grp - w_min_exp) / s_exp
            q_ste = _STERoundClamp.apply(u_diff, _AFFINE_QMIN, _AFFINE_QMAX)
            w_dq_diff = (q_ste * s_exp + w_min_exp).reshape(orig_shape)
        with torch.no_grad():
            q_exact, s_exact, z_exact = pack_w4a16_affine(
                weight.detach(),
                group_size=group_size,
                symmetric=False,
                scales=s.detach(),
                integer_zero_point=integer_zero_point,
                scale_dtype=scale_dtype,
            )
            w_dq_exact = dequantize_w4a16_affine(
                q_exact,
                s_exact,
                z_exact,
                symmetric=False,
                dtype=torch.float32,
            )
        w_dq = _STEReplace.apply(w_dq_diff, w_dq_exact)

    if w_dq.dtype != weight.dtype:
        w_dq = w_dq.to(dtype=weight.dtype)
    return w_dq


class FakeQuantW4A16Linear(nn.Module):
    """Drop-in W4A16 fake-quantized linear wrapper with optional QA-LoRA and learnable scales.

    Supports low-VRAM ``4x A100-80GB`` Stage 8 QAD:
      - Group-aligned **QA-LoRA** (``lora_A: [r, num_groups]``, ``lora_B: [out, r]``) folds
        cleanly into each quantization group's offset so merging into Stage 9 affine W4A16
        incurs zero extra quantization error.
      - Optional per-group ``learnable_scales`` (``float32``) initialized from the exact
        packed grid scales.
      - Optional ``freeze_base_weight=True`` to train only QA-LoRA + group scales.
    """

    def __init__(
        self,
        linear_or_in_features: nn.Linear | int,
        out_features: int | None = None,
        *,
        bias: bool = True,
        group_size: int = 64,
        symmetric: bool = False,
        integer_zero_point: bool = False,
        scale_dtype: torch.dtype | None = None,
        learnable_scales: bool = True,
        lora_rank: int = 0,
        lora_alpha: float | None = None,
        freeze_base_weight: bool = False,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        if type(group_size) is not int or group_size not in ALLOWED_GROUP_SIZES:
            raise ValueError(
                f"group_size must be in {sorted(ALLOWED_GROUP_SIZES)}, got {group_size!r}"
            )
        if type(lora_rank) is not int or lora_rank < 0:
            raise ValueError(f"lora_rank must be a non-negative integer, got {lora_rank!r}")

        if isinstance(linear_or_in_features, nn.Linear):
            base = linear_or_in_features
            in_f = int(base.in_features)
            out_f = int(base.out_features)
            w_tensor = base.weight.detach().clone()
            b_tensor = base.bias.detach().clone() if base.bias is not None else None
            if device is not None or dtype is not None:
                w_tensor = w_tensor.to(device=device, dtype=dtype)
                if b_tensor is not None:
                    b_tensor = b_tensor.to(device=device, dtype=dtype)
        else:
            if type(linear_or_in_features) is not int or type(out_features) is not int:
                raise TypeError(
                    "Provide either an nn.Linear instance or integer (in_features, out_features)"
                )
            in_f = linear_or_in_features
            out_f = out_features
            if in_f <= 0 or out_f <= 0:
                raise ValueError(f"in_features ({in_f}) and out_features ({out_f}) must be positive")
            factory_kwargs = {"device": device, "dtype": dtype}
            w_tensor = torch.empty((out_f, in_f), **factory_kwargs)
            if w_tensor.device.type != "meta":
                nn.init.kaiming_uniform_(w_tensor, a=math.sqrt(5))
            if bias:
                bound = 1.0 / math.sqrt(in_f)
                b_tensor = torch.empty((out_f,), **factory_kwargs)
                if b_tensor.device.type != "meta":
                    nn.init.uniform_(b_tensor, -bound, bound)
            else:
                b_tensor = None

        if in_f % group_size != 0:
            raise ValueError(
                f"in_features ({in_f}) must be divisible by group_size ({group_size})"
            )

        self.in_features = in_f
        self.out_features = out_f
        self.group_size = group_size
        self.num_groups = in_f // group_size
        self.symmetric = bool(symmetric)
        self.integer_zero_point = bool(integer_zero_point)
        self.scale_dtype = (
            torch.bfloat16
            if (scale_dtype is None and self.integer_zero_point and w_tensor.dtype == torch.bfloat16)
            else scale_dtype
        )
        self.lora_rank = lora_rank
        self.freeze_base_weight = bool(freeze_base_weight)

        self.weight = nn.Parameter(w_tensor, requires_grad=not self.freeze_base_weight)
        if b_tensor is not None:
            self.bias = nn.Parameter(b_tensor, requires_grad=not self.freeze_base_weight)
        else:
            self.register_parameter("bias", None)

        # FSDP2 requires uniform original dtype across all trainable parameters in a shard group.
        trainable_dtype = torch.float32 if self.freeze_base_weight else self.weight.dtype

        if learnable_scales:
            if self.weight.device.type == "meta":
                init_scales = torch.empty((out_f, self.num_groups), device="meta", dtype=trainable_dtype)
            else:
                _, init_scales, _ = pack_w4a16_affine(
                    self.weight.detach(),
                    group_size=self.group_size,
                    symmetric=self.symmetric,
                    integer_zero_point=self.integer_zero_point,
                    scale_dtype=self.scale_dtype,
                )
                init_scales = init_scales.to(dtype=trainable_dtype)
            self.scales: nn.Parameter | None = nn.Parameter(init_scales.to(device=self.weight.device))
        else:
            self.register_parameter("scales", None)

        if lora_rank > 0:
            alpha = float(lora_alpha if lora_alpha is not None else lora_rank)
            if not math.isfinite(alpha) or alpha <= 0.0:
                raise ValueError(f"lora_alpha must be positive and finite, got {alpha!r}")
            self.lora_alpha = alpha
            self.lora_scaling = alpha / float(lora_rank)
            lora_a = torch.empty((lora_rank, self.num_groups), device=self.weight.device, dtype=trainable_dtype)
            if lora_a.device.type != "meta":
                nn.init.kaiming_uniform_(lora_a, a=math.sqrt(5))
            self.lora_A: nn.Parameter | None = nn.Parameter(lora_a)
            lora_b = torch.empty((out_f, lora_rank), device=self.weight.device, dtype=trainable_dtype)
            if lora_b.device.type != "meta":
                lora_b.zero_()
            self.lora_B: nn.Parameter | None = nn.Parameter(lora_b)
        else:
            self.lora_alpha = 0.0
            self.lora_scaling = 0.0
            self.register_parameter("lora_A", None)
            self.register_parameter("lora_B", None)

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        *,
        group_size: int = 64,
        symmetric: bool = False,
        integer_zero_point: bool = False,
        scale_dtype: torch.dtype | None = None,
        learnable_scales: bool = True,
        lora_rank: int = 0,
        lora_alpha: float | None = None,
        freeze_base_weight: bool = False,
    ) -> "FakeQuantW4A16Linear":
        """Wrap an existing ``nn.Linear`` module in-place-compatible W4A16 fake quantization."""
        return cls(
            linear,
            group_size=group_size,
            symmetric=symmetric,
            integer_zero_point=integer_zero_point,
            scale_dtype=scale_dtype,
            learnable_scales=learnable_scales,
            lora_rank=lora_rank,
            lora_alpha=lora_alpha,
            freeze_base_weight=freeze_base_weight,
        )

    def qa_lora_group_delta(self) -> torch.Tensor | None:
        """Return group-aligned QA-LoRA compensation ``[out_features, num_groups]`` or ``None``."""
        if self.lora_rank == 0 or self.lora_A is None or self.lora_B is None:
            return None
        delta = (self.lora_B.float() @ self.lora_A.float()) * self.lora_scaling
        return delta.to(dtype=self.weight.dtype)

    def effective_weight(self) -> torch.Tensor:
        """Return base weight with optional group-aligned QA-LoRA delta folded in."""
        delta_group = self.qa_lora_group_delta()
        if delta_group is None:
            return self.weight
        delta_w = (
            delta_group.unsqueeze(-1)
            .expand(self.out_features, self.num_groups, self.group_size)
            .reshape(self.out_features, self.in_features)
        )
        return self.weight + delta_w

    def quantized_weight(self) -> torch.Tensor:
        """Return fake-quantized W4A16 weight tensor with STE gradients."""
        return fake_quantize_w4a16_ste(
            self.effective_weight(),
            group_size=self.group_size,
            symmetric=self.symmetric,
            learnable_scales=self.scales,
            integer_zero_point=self.integer_zero_point,
            scale_dtype=self.scale_dtype,
        )

    def export_packed(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Export exact Stage 9 packed ``(q_int, scales, zeros)`` matching forward bit-for-bit."""
        with torch.no_grad():
            return pack_w4a16_affine(
                self.effective_weight().detach(),
                group_size=self.group_size,
                symmetric=self.symmetric,
                scales=self.scales.detach() if self.scales is not None else None,
                integer_zero_point=self.integer_zero_point,
                scale_dtype=self.scale_dtype,
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w_q = self.quantized_weight()
        if w_q.dtype != x.dtype:
            w_q = w_q.to(dtype=x.dtype)
        bias = self.bias
        if bias is not None and bias.dtype != x.dtype:
            bias = bias.to(dtype=x.dtype)
        return F.linear(x, w_q, bias)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bias={self.bias is not None}, group_size={self.group_size}, "
            f"symmetric={self.symmetric}, learnable_scales={self.scales is not None}, "
            f"lora_rank={self.lora_rank}, freeze_base_weight={self.freeze_base_weight}"
        )


def estimate_mixed_precision_footprint(
    routed_expert_params: int = 32_200_000_000,
    sensitive_gpu_params: int = 4_150_000_000,
    ple_params: int = 20_500_000_000,
    *,
    group_size: int = 64,
) -> dict[str, float]:
    """Compute exact BF16 vs. mixed-precision W4A16 GPU & host-RAM footprint in GB (and GiB).

    Quantized tensors account for 4-bit weights plus per-group FP16 scale + FP16 zero
    metadata: ``effective_bits = 4 + 32 / group_size`` bits per parameter.
    Sensitive GPU parameters (Vision, router gate, DeltaNet, QSA, shared expert, LM head)
    remain in BF16 (16 bits/param).
    """
    if type(group_size) is not int or group_size not in ALLOWED_GROUP_SIZES:
        raise ValueError(
            f"group_size must be in {sorted(ALLOWED_GROUP_SIZES)}, got {group_size!r}"
        )
    for name, val in (
        ("routed_expert_params", routed_expert_params),
        ("sensitive_gpu_params", sensitive_gpu_params),
        ("ple_params", ple_params),
    ):
        if type(val) is not int or val < 0:
            raise ValueError(f"{name} must be a non-negative integer, got {val!r}")

    bytes_per_gb = 1e9
    bytes_per_gib = float(1024**3)
    bf16_bytes_per_param = 2.0
    eff_bits = 4.0 + 32.0 / float(group_size)
    w4_bytes_per_param = eff_bits / 8.0

    bf16_routed_bytes = routed_expert_params * bf16_bytes_per_param
    bf16_sensitive_bytes = sensitive_gpu_params * bf16_bytes_per_param
    bf16_gpu_bytes = bf16_routed_bytes + bf16_sensitive_bytes
    bf16_ram_bytes = ple_params * bf16_bytes_per_param
    bf16_total_bytes = bf16_gpu_bytes + bf16_ram_bytes

    w4_routed_bytes = routed_expert_params * w4_bytes_per_param
    w4_sensitive_bytes = sensitive_gpu_params * bf16_bytes_per_param
    w4_gpu_bytes = w4_routed_bytes + w4_sensitive_bytes
    w4_ram_bytes = ple_params * w4_bytes_per_param
    w4_total_bytes = w4_gpu_bytes + w4_ram_bytes

    return {
        "effective_bits_per_quant_param": float(eff_bits),
        "bf16_routed_expert_gb": float(bf16_routed_bytes / bytes_per_gb),
        "bf16_sensitive_gpu_gb": float(bf16_sensitive_bytes / bytes_per_gb),
        "bf16_gpu_gb": float(bf16_gpu_bytes / bytes_per_gb),
        "bf16_ram_gb": float(bf16_ram_bytes / bytes_per_gb),
        "bf16_total_gb": float(bf16_total_bytes / bytes_per_gb),
        "w4_routed_expert_gb": float(w4_routed_bytes / bytes_per_gb),
        "w4_sensitive_gpu_gb": float(w4_sensitive_bytes / bytes_per_gb),
        "w4_gpu_gb": float(w4_gpu_bytes / bytes_per_gb),
        "w4_ram_gb": float(w4_ram_bytes / bytes_per_gb),
        "w4_total_gb": float(w4_total_bytes / bytes_per_gb),
        "w4_gpu_gib": float(w4_gpu_bytes / bytes_per_gib),
        "w4_ram_gib": float(w4_ram_bytes / bytes_per_gib),
        "gpu_compression_ratio": float(bf16_gpu_bytes / w4_gpu_bytes) if w4_gpu_bytes > 0 else 0.0,
        "ram_compression_ratio": float(bf16_ram_bytes / w4_ram_bytes) if w4_ram_bytes > 0 else 0.0,
        "total_compression_ratio": float(bf16_total_bytes / w4_total_bytes) if w4_total_bytes > 0 else 0.0,
    }
