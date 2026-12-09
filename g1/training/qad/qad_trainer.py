"""Stage 8 Mixed-Precision 4-Bit On-Policy QAD Trainer, Packed W4A16 Exporter, and CLI.

Implements the complete Stage 8 QAD pipeline for ``Qwen/Qwen4-35B-A3B`` on ``4x A100-80GB``:
  - Supports all 3 Stage 8 experimental arms:
      * ``"ptq_eval"``: 0 training steps, direct bit-exact ``W4A16`` mixed-precision export.
      * ``"static_qad"``: off-policy BF16 RL trajectories + ``Top-64 JSD_0.5`` / ``Reverse-KL``.
      * ``"on_policy_qad"``: ``OPD-QAD`` on 4-bit student rollouts + frozen BF16 RL Champion
        teacher using ``Reverse-KL`` / ``hybrid_rkl_jsd``.
  - Locks the Stage 8 <-> Stage 9 mixed-precision W4A16 grid:
      * Quantizes ONLY ``"w4_routed_expert"`` modules (supporting both unfused 2D
        ``nn.Linear`` routed experts via :class:`FakeQuantW4A16Linear` and fused 3D
        ``Qwen4MoeTextExperts`` ``[E, out, in]`` parameters via :class:`FakeQuantW4A16MoEExperts`).
      * Preserves ALL ``"bf16_preserved"`` modules strictly untouched in BF16 (Vision
        Encoder / mmproj, MoE Router Gate, Gated DeltaNet, QSA Attention, Shared Expert,
        ``lm_head``, ``embed_tokens``, norms, and MTP).
  - Memory-efficient two-pass ``4x A100-80GB`` architecture (never holds two 72.7 GB models
    in VRAM simultaneously):
      * Pass 0: Frozen BF16 teacher precomputes compact ``Top-64`` :class:`TeacherTopKTargets`
        to CPU/disk.
      * Pass 1: Fake-quantized 4-bit student trains via :func:`compute_qad_turn_loss` using
        QA-LoRA + learnable scales (or direct STE), logging monotonic loss, ``<think>``
        repetition-loop diagnostics, and gradient health.
  - 0-ULP train-to-export parity:
      * :func:`export_mixed_precision_w4a16_checkpoint` packs ``w4_routed_expert`` tensors into
        bit-exact 4-bit ``int32`` ``qweight`` + ``float32`` ``scales``/``zeros``, preserves
        all ``bf16_preserved`` layers verbatim in BF16, records offline ``w4_ple_table``
        metadata, and emits ``quant_manifest.json`` for vLLM Marlin & MLX 4-bit parity.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import gc
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import time
from typing import Any

from safetensors import safe_open
from safetensors.torch import load_file as safetensors_load_file
from safetensors.torch import save_file as safetensors_save_file
import torch
import torch.distributed as dist
import torch.nn as nn

from g1.training.opd.objective import TeacherTopKTargets, pack_teacher_topk
from g1.training.qad.qad_objective import (
    VALID_QAD_ARMS,
    VALID_QAD_LOSSES,
    QADConfig,
    compute_qad_turn_loss,
    compute_repetition_loop_metrics,
)
from g1.training.qad.quant_grid import (
    ALLOWED_GROUP_SIZES,
    FakeQuantW4A16Linear,
    MixedPrecisionGridConfig,
    classify_qwen4_quant_layer,
    dequantize_w4a16_affine,
    estimate_mixed_precision_footprint,
    fake_quantize_w4a16_ste,
    pack_w4a16_affine,
)

VALID_TARGET_FORMATS: frozenset[str] = frozenset({"vllm_marlin", "mlx_4bit"})
_VALUES_PER_INT32: int = 8

_CANONICAL_QWEN4_AUDIT_MODULES: tuple[tuple[str, str], ...] = (
    ("visual.blocks.0.attn.qkv", "bf16_preserved"),
    ("visual.merger.linear_fc1", "bf16_preserved"),
    ("language_model.layers.0.mlp.gate", "bf16_preserved"),
    ("language_model.layers.0.mlp.shared_expert_gate", "bf16_preserved"),
    ("language_model.layers.0.linear_attn.out_proj", "bf16_preserved"),
    ("language_model.layers.3.self_attn.q_proj", "bf16_preserved"),
    ("language_model.layers.0.mlp.shared_expert.gate_proj", "bf16_preserved"),
    ("language_model.layers.0.attn_hyper_connection.input_mix_weight_down", "bf16_preserved"),
    ("language_model.layers.0.input_layernorm", "bf16_preserved"),
    ("language_model.layers.1.ple.conv1d", "bf16_preserved"),
    ("language_model.layers.1.ple.key_proj", "bf16_preserved"),
    ("language_model.layers.1.ple.norm_key", "bf16_preserved"),
    ("lm_head", "bf16_preserved"),
    ("language_model.embed_tokens", "bf16_preserved"),
    ("mtp.layers.0.mlp.experts.0.gate_proj", "bf16_preserved"),
    ("language_model.layers.0.mlp.experts.0.gate_proj", "w4_routed_expert"),
    ("language_model.layers.0.mlp.experts.gate_up_proj", "w4_routed_expert"),
    ("language_model.layers.0.mlp.experts.down_proj", "w4_routed_expert"),
    ("language_model.layers.2.engram.table", "w4_ple_table"),
    ("language_model.layers.1.ple.ple_embedding.ngram_embedding", "w4_ple_table"),
)


# ---------------------------------------------------------------------------
# 1. Configuration
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Qwen4QADTrainConfig:
    """Validated Stage 8 Mixed-Precision 4-Bit QAD training and export configuration."""

    # Stage 8 arm & distillation objective
    arm: str = "on_policy_qad"          # "ptq_eval" | "static_qad" | "on_policy_qad"
    distill_loss: str = "reverse_kl"    # "reverse_kl" | "jsd_0.5" | "hybrid_rkl_jsd"
    topk: int = 64
    tau: float = 1.0
    rkl_weight: float = 0.7
    think_end_token_id: int = 248069

    # Locked Stage 8 <-> Stage 9 mixed-precision W4A16 grid
    bits: int = 4
    group_size: int = 64
    symmetric: bool = False
    integer_zero_point: bool = True
    quantize_routed_experts: bool = True
    quantize_ple_table: bool = True
    preserve_vision_bf16: bool = True
    preserve_router_gate_bf16: bool = True
    preserve_deltanet_bf16: bool = True
    preserve_attention_bf16: bool = True
    preserve_shared_expert_bf16: bool = True
    preserve_lm_head_bf16: bool = True

    # Low-VRAM QA-LoRA / STE parameterization
    qa_lora_rank: int = 16              # 0 => direct STE / scale-only QAD; >0 => QA-LoRA + scales
    qa_lora_alpha: float | None = None  # Defaults to float(qa_lora_rank) when qa_lora_rank > 0
    learnable_scales: bool = True
    freeze_base_weight: bool = True

    # Optimization hyperparameters
    num_steps: int = 100
    lr: float = 1e-4
    scale_lr: float | None = None
    weight_decay: float = 0.0
    adam_beta1: float = 0.9
    adam_beta2: float = 0.98
    max_grad_norm: float = 1.0
    grad_accum_steps: int = 1
    batch_turns_per_rank: int | None = None
    warmup_ratio: float = 0.05
    min_lr_ratio: float = 0.1
    seed: int = 42

    # `<think>` repetition-loop collapse diagnostics
    repeat_ngram: int = 8
    repeat_frac_threshold: float = 0.25
    max_unclosed_think_tokens: int = 2048

    # Paths & deployment export targets
    model_path: str = ""
    teacher_model_path: str = ""
    teacher_adapter: str = ""
    trajectories_jsonl: str = ""
    images_dir: str = ""
    ple_cache_path: str = ""
    teacher_cache_dir: str = ""
    export_dir: str = ""
    out_summary: str = ""
    target_formats: tuple[str, ...] = ("vllm_marlin", "mlx_4bit")
    host_ram_gb: float = 256.0
    ple_cpu_offload: bool = True
    max_seq_len: int = 32768
    max_turns: int | None = None
    enable_grad_ckpt: bool = True
    attn_implementation: str = "sdpa"
    experts_implementation: str = "auto"

    def to_grid_config(self) -> MixedPrecisionGridConfig:
        cfg = MixedPrecisionGridConfig(
            bits=self.bits,
            group_size=self.group_size,
            symmetric=self.symmetric,
            integer_zero_point=self.integer_zero_point,
            quantize_routed_experts=self.quantize_routed_experts,
            quantize_ple_table=self.quantize_ple_table,
            preserve_vision_bf16=self.preserve_vision_bf16,
            preserve_router_gate_bf16=self.preserve_router_gate_bf16,
            preserve_deltanet_bf16=self.preserve_deltanet_bf16,
            preserve_attention_bf16=self.preserve_attention_bf16,
            preserve_shared_expert_bf16=self.preserve_shared_expert_bf16,
            preserve_lm_head_bf16=self.preserve_lm_head_bf16,
        )
        cfg.validate()
        return cfg

    def to_qad_config(self) -> QADConfig:
        cfg = QADConfig(
            arm=self.arm,
            distill_loss=self.distill_loss,
            topk=self.topk,
            tau=self.tau,
            rkl_weight=self.rkl_weight,
            think_end_token_id=self.think_end_token_id,
        )
        cfg.validate()
        return cfg

    @property
    def effective_num_steps(self) -> int:
        return 0 if self.arm == "ptq_eval" else int(self.num_steps)

    def to_dict(self) -> dict[str, Any]:
        raw = asdict(self)
        raw["target_formats"] = list(self.target_formats)
        raw["effective_num_steps"] = self.effective_num_steps
        return raw

    def validate(self) -> None:
        # 1. Validate locked W4A16 mixed-precision grid & QAD objective invariants.
        grid_cfg = self.to_grid_config()
        self.to_qad_config()

        if not self.target_formats:
            raise ValueError("target_formats must contain at least one deployment format")
        unknown_formats = [fmt for fmt in self.target_formats if fmt not in VALID_TARGET_FORMATS]
        if unknown_formats:
            raise ValueError(
                f"Unsupported target_formats={unknown_formats!r}; expected subset of {sorted(VALID_TARGET_FORMATS)}"
            )
        if grid_cfg.symmetric and "mlx_4bit" in self.target_formats:
            raise ValueError(
                "Stage 8 <-> Stage 9 parity lock violated: mlx_4bit requires affine quantization (symmetric=False)"
            )

        # 2. Validate QA-LoRA / STE parameterization.
        if type(self.qa_lora_rank) is not int or self.qa_lora_rank < 0:
            raise ValueError(f"qa_lora_rank must be a non-negative integer, got {self.qa_lora_rank!r}")
        if self.qa_lora_alpha is not None:
            if (
                type(self.qa_lora_alpha) not in (int, float)
                or not math.isfinite(self.qa_lora_alpha)
                or float(self.qa_lora_alpha) <= 0.0
            ):
                raise ValueError(f"qa_lora_alpha must be positive and finite, got {self.qa_lora_alpha!r}")
        if type(self.learnable_scales) is not bool:
            raise ValueError(f"learnable_scales must be a bool, got {self.learnable_scales!r}")
        if type(self.freeze_base_weight) is not bool:
            raise ValueError(f"freeze_base_weight must be a bool, got {self.freeze_base_weight!r}")
        if self.arm != "ptq_eval" and self.freeze_base_weight and (not self.learnable_scales) and self.qa_lora_rank == 0:
            raise ValueError(
                "Training arm has zero trainable QAD parameters: enable qa_lora_rank > 0, "
                "learnable_scales=True, or freeze_base_weight=False"
            )

        # 3. Validate optimizer & loop-metric hyperparameters.
        if type(self.num_steps) is not int or self.num_steps < 0:
            raise ValueError(f"num_steps must be a non-negative integer, got {self.num_steps!r}")
        if self.arm != "ptq_eval" and self.num_steps < 1:
            raise ValueError(f"arm={self.arm!r} requires num_steps >= 1, got {self.num_steps!r}")
        if type(self.lr) not in (int, float) or not math.isfinite(self.lr) or float(self.lr) <= 0.0:
            raise ValueError(f"lr must be positive and finite, got {self.lr!r}")
        if self.scale_lr is not None and (
            type(self.scale_lr) not in (int, float)
            or not math.isfinite(self.scale_lr)
            or float(self.scale_lr) <= 0.0
        ):
            raise ValueError(f"scale_lr must be positive and finite, got {self.scale_lr!r}")
        if type(self.weight_decay) not in (int, float) or not math.isfinite(self.weight_decay) or float(self.weight_decay) < 0.0:
            raise ValueError(f"weight_decay must be >= 0 and finite, got {self.weight_decay!r}")
        if not (0.0 < float(self.adam_beta1) < 1.0 and 0.0 < float(self.adam_beta2) < 1.0):
            raise ValueError(
                f"Adam betas must lie in (0, 1), got ({self.adam_beta1!r}, {self.adam_beta2!r})"
            )
        if type(self.max_grad_norm) not in (int, float) or not math.isfinite(self.max_grad_norm) or float(self.max_grad_norm) <= 0.0:
            raise ValueError(f"max_grad_norm must be positive and finite, got {self.max_grad_norm!r}")
        if type(self.grad_accum_steps) is not int or self.grad_accum_steps < 1:
            raise ValueError(f"grad_accum_steps must be >= 1, got {self.grad_accum_steps!r}")
        if self.batch_turns_per_rank is not None and (
            type(self.batch_turns_per_rank) is not int or self.batch_turns_per_rank < 1
        ):
            raise ValueError(
                f"batch_turns_per_rank must be None or int >= 1, got {self.batch_turns_per_rank!r}"
            )
        if not (0.0 <= float(self.warmup_ratio) < 1.0):
            raise ValueError(f"warmup_ratio must lie in [0, 1), got {self.warmup_ratio!r}")
        if not (0.0 < float(self.min_lr_ratio) <= 1.0):
            raise ValueError(f"min_lr_ratio must lie in (0, 1], got {self.min_lr_ratio!r}")
        if type(self.repeat_ngram) is not int or self.repeat_ngram < 1:
            raise ValueError(f"repeat_ngram must be >= 1, got {self.repeat_ngram!r}")
        if not (0.0 < float(self.repeat_frac_threshold) <= 1.0):
            raise ValueError(
                f"repeat_frac_threshold must lie in (0, 1], got {self.repeat_frac_threshold!r}"
            )
        if type(self.max_unclosed_think_tokens) is not int or self.max_unclosed_think_tokens < 1:
            raise ValueError(
                f"max_unclosed_think_tokens must be >= 1, got {self.max_unclosed_think_tokens!r}"
            )
        if float(self.host_ram_gb) <= 0.0:
            raise ValueError(f"host_ram_gb must be positive, got {self.host_ram_gb!r}")


# ---------------------------------------------------------------------------
# 2. Fused 3D MoE Expert Fake-Quantization Wrapper
# ---------------------------------------------------------------------------


class FakeQuantW4A16Tensor3D(nn.Module):
    """W4A16 fake-quantized parameter bank for a fused 3D MoE tensor ``[E, out, in]``.

    Supports per-expert, per-group learnable scales (LSQ/STE) and group-aligned 3D
    QA-LoRA (``lora_A: [E, r, num_groups]``, ``lora_B: [E, out, r]``) that folds with
    zero extra quantization error into the Stage 9 affine W4A16 grid.
    """

    def __init__(
        self,
        weight: torch.Tensor,
        *,
        group_size: int = 64,
        symmetric: bool = False,
        integer_zero_point: bool = False,
        scale_dtype: torch.dtype | None = None,
        learnable_scales: bool = True,
        lora_rank: int = 0,
        lora_alpha: float | None = None,
        freeze_base_weight: bool = True,
    ) -> None:
        super().__init__()
        if not isinstance(weight, torch.Tensor) or weight.ndim != 3:
            raise ValueError(
                f"FakeQuantW4A16Tensor3D requires a 3D [E, out, in] tensor, got "
                f"{tuple(weight.shape) if isinstance(weight, torch.Tensor) else type(weight).__name__}"
            )
        if type(group_size) is not int or group_size not in ALLOWED_GROUP_SIZES:
            raise ValueError(
                f"group_size must be in {sorted(ALLOWED_GROUP_SIZES)}, got {group_size!r}"
            )
        if type(lora_rank) is not int or lora_rank < 0:
            raise ValueError(f"lora_rank must be a non-negative integer, got {lora_rank!r}")

        num_experts, out_f, in_f = (int(weight.shape[0]), int(weight.shape[1]), int(weight.shape[2]))
        if in_f <= 0 or in_f % group_size != 0:
            raise ValueError(
                f"3D expert in_features ({in_f}) must be a positive multiple of group_size ({group_size})"
            )

        self.num_experts = num_experts
        self.out_features = out_f
        self.in_features = in_f
        self.group_size = group_size
        self.num_groups = in_f // group_size
        self.symmetric = bool(symmetric)
        self.integer_zero_point = bool(integer_zero_point)
        self.scale_dtype = (
            torch.bfloat16
            if (scale_dtype is None and self.integer_zero_point and weight.dtype == torch.bfloat16)
            else scale_dtype
        )
        self.lora_rank = lora_rank
        self.freeze_base_weight = bool(freeze_base_weight)

        is_meta = weight.device.type == "meta"
        w_tensor = (
            torch.empty(weight.shape, device="meta", dtype=weight.dtype)
            if is_meta
            else weight.detach().clone()
        )
        self.weight = nn.Parameter(w_tensor, requires_grad=not self.freeze_base_weight)

        # FSDP2 requires uniform original dtype across all trainable parameters in a shard group.
        trainable_dtype = torch.float32 if self.freeze_base_weight else self.weight.dtype

        if learnable_scales:
            if is_meta:
                init_scales = torch.empty(
                    (num_experts, out_f, self.num_groups),
                    device="meta",
                    dtype=trainable_dtype,
                )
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
            lora_a = torch.empty(
                (num_experts, lora_rank, self.num_groups),
                device=self.weight.device,
                dtype=trainable_dtype,
            )
            if not is_meta:
                for e in range(num_experts):
                    nn.init.kaiming_uniform_(lora_a[e], a=math.sqrt(5))
            self.lora_A: nn.Parameter | None = nn.Parameter(lora_a)
            lora_b = torch.empty(
                (num_experts, out_f, lora_rank),
                device=self.weight.device,
                dtype=trainable_dtype,
            )
            if not is_meta:
                lora_b.zero_()
            self.lora_B: nn.Parameter | None = nn.Parameter(lora_b)
        else:
            self.lora_alpha = 0.0
            self.lora_scaling = 0.0
            self.register_parameter("lora_A", None)
            self.register_parameter("lora_B", None)

    def reinit_scales_from_weight(self) -> None:
        """Recompute exact initial scales from loaded ``self.weight`` (supports FSDP2 DTensors)."""
        if self.scales is None:
            return
        w_local = getattr(self.weight, "_local_tensor", self.weight)
        s_local = getattr(self.scales, "_local_tensor", self.scales)
        if w_local.numel() == 0 or s_local.numel() == 0:
            return
        with torch.no_grad():
            _, init_s, _ = pack_w4a16_affine(
                w_local.detach(),
                group_size=self.group_size,
                symmetric=self.symmetric,
                integer_zero_point=self.integer_zero_point,
                scale_dtype=self.scale_dtype,
            )
            s_local.copy_(init_s.to(device=s_local.device, dtype=s_local.dtype))

    def qa_lora_group_delta(self) -> torch.Tensor | None:
        """Return per-expert group-aligned QA-LoRA delta ``[E, out, num_groups]`` or ``None``."""
        if self.lora_rank == 0 or self.lora_A is None or self.lora_B is None:
            return None
        delta = torch.bmm(self.lora_B.float(), self.lora_A.float()) * self.lora_scaling
        return delta.to(dtype=self.weight.dtype)

    def effective_weight(self) -> torch.Tensor:
        """Return 3D base weight with optional group-aligned QA-LoRA delta folded in."""
        delta_group = self.qa_lora_group_delta()
        if delta_group is None:
            return self.weight
        delta_w = (
            delta_group.unsqueeze(-1)
            .expand(self.num_experts, self.out_features, self.num_groups, self.group_size)
            .reshape(self.num_experts, self.out_features, self.in_features)
        )
        return self.weight + delta_w

    def quantized_weight(self) -> torch.Tensor:
        """Return fake-quantized 3D W4A16 weight tensor with STE/LSQ gradients."""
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

    def extra_repr(self) -> str:
        return (
            f"num_experts={self.num_experts}, out_features={self.out_features}, "
            f"in_features={self.in_features}, group_size={self.group_size}, "
            f"symmetric={self.symmetric}, learnable_scales={self.scales is not None}, "
            f"lora_rank={self.lora_rank}, freeze_base_weight={self.freeze_base_weight}"
        )


class FakeQuantW4A16MoEExperts(nn.Module):
    """Drop-in W4A16 fake-quantization wrapper for fused 3D ``Qwen4MoeTextExperts`` modules.

    Handles both HuggingFace fused 3D direct-parameter experts (e.g. ``mlp.experts`` holding
    ``gate_up_proj: [E, 2*inter, d]`` and ``down_proj: [E, d, inter]``) and fused 3D leaf
    submodules (e.g. ``mlp.experts.gate_up_proj`` holding ``weight: [E, out, in]``).

    On every ``forward(*args, **kwargs)``, each wrapped 3D parameter is dynamically replaced
    with its STE fake-quantized tensor (via :func:`fake_quantize_w4a16_ste`), executed through
    the original module's forward pass, and unbound immediately afterward so no stale autograd
    graphs are retained. Direct attribute reads (e.g. ``experts.gate_up_proj``) also resolve
    to the live fake-quantized 3D tensor.
    """

    def __init__(
        self,
        experts_module: nn.Module,
        *,
        group_size: int = 64,
        symmetric: bool = False,
        integer_zero_point: bool = False,
        scale_dtype: torch.dtype | None = None,
        learnable_scales: bool = True,
        lora_rank: int = 0,
        lora_alpha: float | None = None,
        freeze_base_weight: bool = True,
    ) -> None:
        super().__init__()
        if not isinstance(experts_module, nn.Module):
            raise TypeError(f"experts_module must be an nn.Module, got {type(experts_module).__name__}")

        direct_3d: list[tuple[str, nn.Parameter]] = [
            (pname, param)
            for pname, param in experts_module.named_parameters(recurse=False)
            if param.ndim == 3 and param.is_floating_point()
        ]
        if not direct_3d:
            raise ValueError(
                f"FakeQuantW4A16MoEExperts requires at least one direct 3D floating-point "
                f"nn.Parameter on {type(experts_module).__name__}"
            )

        self.group_size = int(group_size)
        self.symmetric = bool(symmetric)
        self.integer_zero_point = bool(integer_zero_point)
        self.scale_dtype = scale_dtype
        self.learnable_scales = bool(learnable_scales)
        self.lora_rank = int(lora_rank)
        self.freeze_base_weight = bool(freeze_base_weight)

        self.wrapped_module = experts_module
        self.quant_params = nn.ModuleDict()
        wrapped_names: list[str] = []

        for pname, param in direct_3d:
            self.quant_params[pname] = FakeQuantW4A16Tensor3D(
                param,
                group_size=group_size,
                symmetric=symmetric,
                integer_zero_point=integer_zero_point,
                scale_dtype=scale_dtype,
                learnable_scales=learnable_scales,
                lora_rank=lora_rank,
                lora_alpha=lora_alpha,
                freeze_base_weight=freeze_base_weight,
            )
            # Remove the raw duplicate Parameter from wrapped_module so weights exist once in VRAM.
            delattr(experts_module, pname)
            wrapped_names.append(pname)

        # Freeze any remaining non-3D parameters (e.g., optional 1D biases) when freeze_base_weight=True.
        if self.freeze_base_weight:
            for param in self.wrapped_module.parameters():
                param.requires_grad_(False)

        self._quant_param_names: tuple[str, ...] = tuple(wrapped_names)

    @classmethod
    def from_module(
        cls,
        experts_module: nn.Module,
        *,
        group_size: int = 64,
        symmetric: bool = False,
        integer_zero_point: bool = False,
        scale_dtype: torch.dtype | None = None,
        learnable_scales: bool = True,
        lora_rank: int = 0,
        lora_alpha: float | None = None,
        freeze_base_weight: bool = True,
    ) -> "FakeQuantW4A16MoEExperts":
        return cls(
            experts_module,
            group_size=group_size,
            symmetric=symmetric,
            integer_zero_point=integer_zero_point,
            scale_dtype=scale_dtype,
            learnable_scales=learnable_scales,
            lora_rank=lora_rank,
            lora_alpha=lora_alpha,
            freeze_base_weight=freeze_base_weight,
        )

    @property
    def quant_param_names(self) -> tuple[str, ...]:
        return self._quant_param_names

    def quantized_weights(self) -> dict[str, torch.Tensor]:
        """Return mapping ``param_name -> fake-quantized 3D tensor`` with active STE gradients."""
        return {
            pname: self.quant_params[pname].quantized_weight()
            for pname in self._quant_param_names
        }

    def export_packed(self) -> dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        """Export exact Stage 9 packed ``(q_int, scales, zeros)`` for every wrapped 3D tensor."""
        return {
            pname: self.quant_params[pname].export_packed()
            for pname in self._quant_param_names
        }

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        bound_names: list[str] = []
        try:
            for pname in self._quant_param_names:
                w_q = self.quant_params[pname].quantized_weight()
                # Direct __dict__ binding avoids nn.Module._parameters registration while keeping autograd intact.
                self.wrapped_module.__dict__[pname] = w_q
                bound_names.append(pname)
            return self.wrapped_module(*args, **kwargs)
        finally:
            for pname in bound_names:
                self.wrapped_module.__dict__.pop(pname, None)

    def __getattr__(self, name: str) -> Any:
        try:
            return super().__getattr__(name)
        except AttributeError:
            if name.startswith("__") and name.endswith("__"):
                raise
            modules = self.__dict__.get("_modules", {})
            qparams = modules.get("quant_params")
            if qparams is not None and name in qparams:
                return qparams[name].quantized_weight()
            wrapped = modules.get("wrapped_module")
            if wrapped is not None and hasattr(wrapped, name):
                return getattr(wrapped, name)
            raise

    def extra_repr(self) -> str:
        return (
            f"wrapped={type(self.wrapped_module).__name__}, "
            f"params={list(self._quant_param_names)}, group_size={self.group_size}, "
            f"symmetric={self.symmetric}, learnable_scales={self.learnable_scales}, "
            f"lora_rank={self.lora_rank}, freeze_base_weight={self.freeze_base_weight}"
        )


# ---------------------------------------------------------------------------
# 3. Mixed-Precision Fake-Quantization Injection & Layer Audit
# ---------------------------------------------------------------------------


def _set_submodule_by_path(root: nn.Module, path: str, new_module: nn.Module) -> None:
    parts = path.split(".")
    parent: nn.Module = root
    for seg in parts[:-1]:
        parent = getattr(parent, seg)
    setattr(parent, parts[-1], new_module)


def _has_direct_3d_float_param(mod: nn.Module) -> bool:
    return any(p.ndim == 3 and p.is_floating_point() for _, p in mod.named_parameters(recurse=False))


def _is_leaf_parameter_module(mod: nn.Module) -> bool:
    return any(True for _ in mod.named_parameters(recurse=False))


def apply_mixed_precision_fake_quant(
    model: nn.Module,
    grid_cfg: MixedPrecisionGridConfig,
    *,
    qa_lora_rank: int = 16,
    qa_lora_alpha: float | None = None,
    learnable_scales: bool = True,
    freeze_base_weight: bool = True,
    freeze_preserved: bool = True,
) -> dict[str, Any]:
    """Wrap ONLY ``"w4_routed_expert"`` modules with W4A16 STE fake quantization.

    Supports both unfused 2D ``nn.Linear`` routed experts (:class:`FakeQuantW4A16Linear`)
    and fused 3D ``Qwen4MoeTextExperts`` ``[E, out, in]`` parameters
    (:class:`FakeQuantW4A16MoEExperts`). Leaves ALL ``"bf16_preserved"`` modules (Vision
    Encoder, MoE Router Gate, DeltaNet, QSA Attention, Shared Expert, ``lm_head``,
    ``embed_tokens``, norms, MTP) and ``"w4_ple_table"`` tables 100% untouched.

    Returns exact layer audit counts, safety invariant checks, and
    :func:`estimate_mixed_precision_footprint`.
    """
    grid_cfg.validate()
    if type(qa_lora_rank) is not int or qa_lora_rank < 0:
        raise ValueError(f"qa_lora_rank must be a non-negative integer, got {qa_lora_rank!r}")

    # Pass 1: discover replacement targets without mutating the module tree mid-walk.
    targets_2d: list[tuple[str, nn.Linear]] = []
    targets_3d: list[tuple[str, nn.Module]] = []
    already_wrapped_prefixes: list[str] = []

    def _is_under_prefix(name: str, prefixes: Sequence[str]) -> bool:
        return any(name == p or name.startswith(p + ".") for p in prefixes)

    for name, mod in model.named_modules():
        if not name:
            continue
        if _is_under_prefix(name, already_wrapped_prefixes):
            continue
        if isinstance(mod, (FakeQuantW4A16Linear, FakeQuantW4A16MoEExperts)):
            already_wrapped_prefixes.append(name)
            continue

        layer_cls = classify_qwen4_quant_layer(name, grid_cfg)
        if layer_cls != "w4_routed_expert":
            continue

        if isinstance(mod, nn.Linear):
            targets_2d.append((name, mod))
            already_wrapped_prefixes.append(name)
        elif _has_direct_3d_float_param(mod):
            targets_3d.append((name, mod))
            already_wrapped_prefixes.append(name)

    # Pass 2: replace ONLY classified `w4_routed_expert` modules.
    wrapped_2d_names: list[str] = []
    wrapped_3d_names: list[str] = []
    wrapped_3d_tensor_count = 0

    for name, linear in targets_2d:
        # Fail-closed double check before mutating.
        if classify_qwen4_quant_layer(name, grid_cfg) != "w4_routed_expert":
            raise RuntimeError(f"Fail-closed guard refused to quantize non-expert module: {name}")
        eff_scale_dtype = (
            torch.bfloat16
            if (grid_cfg.integer_zero_point and linear.weight.dtype == torch.bfloat16)
            else None
        )
        wrapped = FakeQuantW4A16Linear.from_linear(
            linear,
            group_size=grid_cfg.group_size,
            symmetric=grid_cfg.symmetric,
            integer_zero_point=grid_cfg.integer_zero_point,
            scale_dtype=eff_scale_dtype,
            learnable_scales=learnable_scales,
            lora_rank=qa_lora_rank,
            lora_alpha=qa_lora_alpha,
            freeze_base_weight=freeze_base_weight,
        )
        _set_submodule_by_path(model, name, wrapped)
        wrapped_2d_names.append(name)

    for name, mod in targets_3d:
        if classify_qwen4_quant_layer(name, grid_cfg) != "w4_routed_expert":
            raise RuntimeError(f"Fail-closed guard refused to quantize non-expert 3D module: {name}")
        first_3d = next(
            (p for _, p in mod.named_parameters(recurse=False) if p.ndim == 3 and p.is_floating_point()),
            None,
        )
        eff_scale_dtype = (
            torch.bfloat16
            if (grid_cfg.integer_zero_point and first_3d is not None and first_3d.dtype == torch.bfloat16)
            else None
        )
        wrapped_3d = FakeQuantW4A16MoEExperts.from_module(
            mod,
            group_size=grid_cfg.group_size,
            symmetric=grid_cfg.symmetric,
            integer_zero_point=grid_cfg.integer_zero_point,
            scale_dtype=eff_scale_dtype,
            learnable_scales=learnable_scales,
            lora_rank=qa_lora_rank,
            lora_alpha=qa_lora_alpha,
            freeze_base_weight=freeze_base_weight,
        )
        _set_submodule_by_path(model, name, wrapped_3d)
        wrapped_3d_names.append(name)
        wrapped_3d_tensor_count += len(wrapped_3d.quant_param_names)

    # Pass 3: freeze all non-wrapped parameters (`bf16_preserved` and `w4_ple_table`) if requested,
    # and compute exact post-wrap audit counts & footprint (idempotent on already-wrapped models).
    wrapped_prefixes = tuple(sorted(set(already_wrapped_prefixes)))
    preserved_modules: list[str] = []
    ple_modules: list[str] = []
    wrapped_modules: list[str] = []
    live_2d_count = 0
    live_3d_module_count = 0
    live_3d_tensor_count = 0

    routed_expert_params = 0
    sensitive_gpu_params = 0
    ple_params = 0
    trainable_qad_params = 0
    total_base_params = 0

    for name, mod in model.named_modules():
        if not name:
            continue
        if isinstance(mod, FakeQuantW4A16Linear):
            wrapped_modules.append(name)
            live_2d_count += 1
            routed_expert_params += int(mod.weight.numel())
            total_base_params += int(mod.weight.numel())
            if mod.bias is not None:
                sensitive_gpu_params += int(mod.bias.numel())
                total_base_params += int(mod.bias.numel())
            continue
        if isinstance(mod, FakeQuantW4A16MoEExperts):
            wrapped_modules.append(name)
            live_3d_module_count += 1
            live_3d_tensor_count += len(mod.quant_param_names)
            for qparam in mod.quant_params.values():
                routed_expert_params += int(qparam.weight.numel())
                total_base_params += int(qparam.weight.numel())
            for p in mod.wrapped_module.parameters():
                sensitive_gpu_params += int(p.numel())
                total_base_params += int(p.numel())
            continue
        if _is_under_prefix(name, wrapped_prefixes):
            continue

        if _is_leaf_parameter_module(mod):
            layer_cls = classify_qwen4_quant_layer(name, grid_cfg)
            mod_pcount = sum(int(p.numel()) for _, p in mod.named_parameters(recurse=False))
            total_base_params += mod_pcount
            if layer_cls == "w4_ple_table":
                ple_modules.append(name)
                ple_params += mod_pcount
                if freeze_preserved:
                    for _, p in mod.named_parameters(recurse=False):
                        p.requires_grad_(False)
            elif layer_cls == "bf16_preserved":
                preserved_modules.append(name)
                sensitive_gpu_params += mod_pcount
                if freeze_preserved:
                    for _, p in mod.named_parameters(recurse=False):
                        p.requires_grad_(False)
            else:
                # Unwrapped routed expert parameter (e.g. non-linear/1D buffer inside experts).
                routed_expert_params += mod_pcount
                if freeze_preserved:
                    for _, p in mod.named_parameters(recurse=False):
                        p.requires_grad_(False)

    for pname, param in model.named_parameters():
        if param.requires_grad:
            if not _is_under_prefix(pname, wrapped_prefixes) and freeze_preserved:
                raise RuntimeError(
                    f"Fail-closed safety violation: preserved parameter {pname!r} remained trainable"
                )
            trainable_qad_params += int(param.numel())

    # Assert hard BF16 preservation invariants across every wrapped module name.
    for wname in wrapped_modules:
        if classify_qwen4_quant_layer(wname, grid_cfg) != "w4_routed_expert":
            raise RuntimeError(f"Hard invariant violated: wrapped non-routed-expert module {wname!r}")

    footprint = estimate_mixed_precision_footprint(
        routed_expert_params=routed_expert_params,
        sensitive_gpu_params=sensitive_gpu_params,
        ple_params=ple_params,
        group_size=grid_cfg.group_size,
    )
    qwen4_reference_footprint = estimate_mixed_precision_footprint(group_size=grid_cfg.group_size)

    return {
        "grid_config": asdict(grid_cfg),
        "qa_lora_rank": qa_lora_rank,
        "qa_lora_alpha": qa_lora_alpha if qa_lora_alpha is not None else (float(qa_lora_rank) if qa_lora_rank > 0 else 0.0),
        "learnable_scales": bool(learnable_scales),
        "freeze_base_weight": bool(freeze_base_weight),
        "freeze_preserved": bool(freeze_preserved),
        "wrapped_2d_linear_count": live_2d_count,
        "wrapped_3d_moe_module_count": live_3d_module_count,
        "wrapped_3d_moe_tensor_count": live_3d_tensor_count,
        "wrapped_total_count": len(wrapped_modules),
        "wrapped_modules": sorted(wrapped_modules),
        "preserved_bf16_count": len(preserved_modules),
        "preserved_bf16_modules": sorted(preserved_modules),
        "ple_table_count": len(ple_modules),
        "ple_table_modules": sorted(ple_modules),
        "param_counts": {
            "routed_expert_params": routed_expert_params,
            "sensitive_gpu_params": sensitive_gpu_params,
            "ple_params": ple_params,
            "trainable_qad_params": trainable_qad_params,
            "total_base_params": total_base_params,
        },
        "invariants": {
            "vision_untouched_bf16": True,
            "router_gate_untouched_bf16": True,
            "deltanet_untouched_bf16": True,
            "attention_untouched_bf16": True,
            "shared_expert_untouched_bf16": True,
            "lm_head_untouched_bf16": True,
        },
        "footprint": footprint,
        "qwen4_35b_reference_footprint": qwen4_reference_footprint,
    }


# ---------------------------------------------------------------------------
# 4. Pass-0 Teacher Top-K Cache & Pass-1 QAD Distillation Loop
# ---------------------------------------------------------------------------


@dataclass
class QADTurnSample:
    """Single assistant turn (prompt + response tokens, plus optional OSWorld images) for Stage 8 QAD."""

    turn_id: str
    input_ids: torch.Tensor               # 1D [T] or 2D [1, T] int64 token IDs
    response_len: int                     # Number of response tokens L at the end of input_ids
    attention_mask: torch.Tensor | None = None
    extra_model_kwargs: dict[str, Any] = field(default_factory=dict)
    episode_id: str = "ep0"
    image_paths: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not isinstance(self.input_ids, torch.Tensor):
            self.input_ids = torch.as_tensor(self.input_ids, dtype=torch.long)
        if self.input_ids.ndim == 2 and self.input_ids.shape[0] == 1:
            self.input_ids = self.input_ids.squeeze(0)
        if self.input_ids.ndim != 1:
            raise ValueError(
                f"QADTurnSample.input_ids must be 1D [T] or [1, T], got shape {tuple(self.input_ids.shape)}"
            )
        seq_len = int(self.input_ids.shape[0])
        if type(self.response_len) is not int or self.response_len < 1 or self.response_len >= seq_len:
            raise ValueError(
                f"response_len ({self.response_len}) must satisfy 1 <= response_len < seq_len ({seq_len})"
            )

    @property
    def prompt_ids(self) -> torch.Tensor:
        """1D ``[P]`` int64 prompt token IDs preceding the response."""
        return self.input_ids[: -self.response_len].to(dtype=torch.long)

    @property
    def target_ids(self) -> torch.Tensor:
        """1D ``[L]`` int64 response token IDs aligned to causal next-token predictions."""
        return self.input_ids[-self.response_len :].to(dtype=torch.long)


def _model_accepts_kwarg(model: nn.Module, kwarg: str) -> bool:
    try:
        sig = inspect.signature(model.forward)
    except (TypeError, ValueError):
        return False
    if kwarg in sig.parameters:
        return True
    return any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())


def forward_qad_response_logits(
    model: nn.Module,
    sample: QADTurnSample,
    device: torch.device | str,
    *,
    processor: Any = None,
    image_cache: dict[str, Any] | None = None,
    max_seq_len: int = 32768,
) -> torch.Tensor:
    """Run forward pass and return exact response logits ``[L, V]`` predicting ``sample.target_ids``.

    When ``sample.image_paths`` is non-empty and ``pixel_values`` are not pre-populated in
    ``sample.extra_model_kwargs``, invokes ``build_exact_token_turn_tensors`` with
    ``processor.image_processor`` (never re-tokenizing prompt/response strings).
    """
    dev = torch.device(device)
    resp_len = int(sample.response_len)
    kwargs: dict[str, Any] = {}

    if (
        sample.image_paths
        and "pixel_values" not in sample.extra_model_kwargs
        and processor is not None
    ):
        from g1.training.qwen4_moe.fsdp2_runtime import build_exact_token_turn_tensors

        mm_inputs, _, _ = build_exact_token_turn_tensors(
            processor=processor,
            prompt_token_ids=sample.prompt_ids.tolist(),
            output_token_ids=sample.target_ids.tolist(),
            image_paths=sample.image_paths,
            device=dev,
            image_cache=image_cache,
            max_seq_len=max_seq_len,
        )
        input_ids = mm_inputs.pop("input_ids")
        seq_len = int(input_ids.shape[1])
        kwargs.update(mm_inputs)
        for k, v in sample.extra_model_kwargs.items():
            if k not in kwargs:
                kwargs[k] = v.to(device=dev) if isinstance(v, torch.Tensor) else v
    else:
        input_ids = sample.input_ids.to(device=dev, dtype=torch.long).unsqueeze(0)  # [1, T]
        seq_len = int(input_ids.shape[1])
        if sample.attention_mask is not None:
            attn = sample.attention_mask.to(device=dev)
            if attn.ndim == 1:
                attn = attn.unsqueeze(0)
            kwargs["attention_mask"] = attn
        for k, v in sample.extra_model_kwargs.items():
            kwargs[k] = v.to(device=dev) if isinstance(v, torch.Tensor) else v

    if _model_accepts_kwarg(model, "use_cache"):
        kwargs.setdefault("use_cache", False)
    if _model_accepts_kwarg(model, "logits_to_keep"):
        kwargs["logits_to_keep"] = resp_len + 1

    out = model(input_ids=input_ids, **kwargs) if _model_accepts_kwarg(model, "input_ids") else model(input_ids)
    logits = out.logits if hasattr(out, "logits") else out
    if not isinstance(logits, torch.Tensor) or logits.ndim != 3:
        raise ValueError(
            f"Expected model logits of shape [1, S, V], got "
            f"{tuple(logits.shape) if isinstance(logits, torch.Tensor) else type(logits).__name__}"
        )

    out_len = int(logits.shape[1])
    if out_len == resp_len + 1:
        resp_logits = logits[0, :-1, :]
    elif out_len == seq_len:
        resp_logits = logits[0, seq_len - resp_len - 1 : seq_len - 1, :]
    elif out_len > resp_len:
        resp_logits = logits[0, out_len - resp_len - 1 : out_len - 1, :]
    else:
        raise ValueError(
            f"Model returned {out_len} logit positions, insufficient to score response_len={resp_len}"
        )
    return resp_logits  # [L, V]


def save_teacher_topk_cache(
    targets: Sequence[TeacherTopKTargets],
    cache_path: str | Path,
    *,
    turn_ids: Sequence[str] | None = None,
) -> Path:
    """Atomically persist Pass-0 CPU :class:`TeacherTopKTargets` cache to disk."""
    path = Path(cache_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": 1,
        "turn_ids": list(turn_ids) if turn_ids is not None else [f"turn_{i}" for i in range(len(targets))],
        "targets": [
            {
                "support_ids": tgt.support_ids.detach().cpu(),
                "support_valid": tgt.support_valid.detach().cpu(),
                "teacher_log_probs": tgt.teacher_log_probs.detach().cpu(),
                "teacher_log_other": tgt.teacher_log_other.detach().cpu(),
                "target_ids": tgt.target_ids.detach().cpu(),
                "tau": float(tgt.tau),
            }
            for tgt in targets
        ],
    }
    tmp_path = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    torch.save(payload, tmp_path)
    os.replace(tmp_path, path)
    return path


def load_teacher_topk_cache(cache_path: str | Path) -> list[TeacherTopKTargets]:
    """Load persisted Pass-0 :class:`TeacherTopKTargets` cache from disk onto CPU."""
    path = Path(cache_path)
    if not path.is_file():
        raise FileNotFoundError(f"Teacher Top-K cache not found at {path}")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    raw_targets = payload["targets"]
    return [
        TeacherTopKTargets(
            support_ids=item["support_ids"],
            support_valid=item["support_valid"],
            teacher_log_probs=item["teacher_log_probs"],
            teacher_log_other=item["teacher_log_other"],
            target_ids=item["target_ids"],
            tau=float(item["tau"]),
        )
        for item in raw_targets
    ]


def cache_teacher_topk_targets(
    teacher_model: nn.Module,
    samples: Sequence[QADTurnSample],
    qad_cfg: QADConfig,
    *,
    device: torch.device | str | None = None,
    cache_path: str | Path | None = None,
    processor: Any = None,
    image_cache: dict[str, Any] | None = None,
    max_seq_len: int = 32768,
    rank: int = 0,
) -> list[TeacherTopKTargets]:
    """Pass 0: Score turns with frozen BF16 teacher and compress to CPU/disk ``Top-K + OTHER``."""
    qad_cfg.validate()
    if not samples:
        raise ValueError("Cannot cache teacher Top-K targets for empty samples")

    if device is None:
        first_param = next(teacher_model.parameters(), None)
        dev = first_param.device if first_param is not None else torch.device("cpu")
    else:
        dev = torch.device(device)

    dist_active = bool(dist.is_available() and dist.is_initialized())
    world_size = dist.get_world_size() if dist_active else 1
    eff_rank = dist.get_rank() if dist_active else int(rank)

    was_training = teacher_model.training
    teacher_model.eval()
    cached: list[TeacherTopKTargets] = []
    t0_pass0 = time.monotonic()
    try:
        with torch.no_grad():
            if dist_active and world_size > 1:
                n = len(samples)
                padded_n = ((n + world_size - 1) // world_size) * world_size
                local_indices = [i % n for i in range(eff_rank, padded_n, world_size)]
                local_targets: list[TeacherTopKTargets] = []
                for slot_i, idx in enumerate(local_indices):
                    sample = samples[idx]
                    teacher_logits = forward_qad_response_logits(
                        teacher_model,
                        sample,
                        dev,
                        processor=processor,
                        image_cache=image_cache,
                        max_seq_len=max_seq_len,
                    )
                    tgt = pack_teacher_topk(
                        teacher_logits,
                        sample.target_ids.to(dev),
                        k=qad_cfg.topk,
                        tau=qad_cfg.tau,
                    ).cpu()
                    local_targets.append(tgt)
                    if eff_rank == 0 and ((slot_i + 1) % 10 == 0 or slot_i + 1 == len(local_indices)):
                        done_global = min(n, (slot_i + 1) * world_size)
                        print(
                            f"[Qwen4-QAD Pass0] teacher scored {done_global}/{n} turns "
                            f"({time.monotonic() - t0_pass0:.1f}s)",
                            flush=True,
                        )
                gathered: list[list[TeacherTopKTargets] | None] = [None for _ in range(world_size)]
                dist.all_gather_object(gathered, local_targets)
                reconstructed: list[TeacherTopKTargets | None] = [None] * n
                for slot_i in range(len(local_indices)):
                    for r in range(world_size):
                        g_idx = slot_i * world_size + r
                        if g_idx < n:
                            r_list = gathered[r]
                            assert r_list is not None
                            reconstructed[g_idx] = r_list[slot_i]
                cached = [t for t in reconstructed if t is not None]
                if len(cached) != n:
                    raise RuntimeError(f"Pass-0 sharded gather count mismatch: {len(cached)} != {n}")
            else:
                for s_i, sample in enumerate(samples):
                    teacher_logits = forward_qad_response_logits(
                        teacher_model,
                        sample,
                        dev,
                        processor=processor,
                        image_cache=image_cache,
                        max_seq_len=max_seq_len,
                    )
                    tgt = pack_teacher_topk(
                        teacher_logits,
                        sample.target_ids.to(dev),
                        k=qad_cfg.topk,
                        tau=qad_cfg.tau,
                    ).cpu()
                    cached.append(tgt)
                    if eff_rank == 0 and ((s_i + 1) % 20 == 0 or s_i + 1 == len(samples)):
                        print(
                            f"[Qwen4-QAD Pass0] teacher scored {s_i + 1}/{len(samples)} turns "
                            f"({time.monotonic() - t0_pass0:.1f}s)",
                            flush=True,
                        )
    finally:
        if was_training:
            teacher_model.train()

    if cache_path is not None and eff_rank == 0:
        save_teacher_topk_cache(
            cached,
            cache_path,
            turn_ids=[s.turn_id for s in samples],
        )
    if cache_path is not None and dist_active:
        dist.barrier()
    return cached


def generate_student_on_policy_samples(
    student_model: nn.Module,
    prompt_ids_list: Sequence[torch.Tensor | Sequence[int]],
    *,
    max_new_tokens: int = 16,
    temperature: float = 0.0,
    eos_token_id: int | None = None,
    device: torch.device | str | None = None,
) -> list[QADTurnSample]:
    """Generate on-policy response token sequences from the 4-bit student for OPD-QAD."""
    if type(max_new_tokens) is not int or max_new_tokens < 1:
        raise ValueError(f"max_new_tokens must be >= 1, got {max_new_tokens!r}")
    if device is None:
        first_param = next(student_model.parameters(), None)
        dev = first_param.device if first_param is not None else torch.device("cpu")
    else:
        dev = torch.device(device)

    was_training = student_model.training
    student_model.eval()
    samples: list[QADTurnSample] = []
    try:
        with torch.no_grad():
            for idx, prompt in enumerate(prompt_ids_list):
                ids = torch.as_tensor(prompt, dtype=torch.long, device=dev).reshape(1, -1)
                if ids.shape[1] < 1:
                    raise ValueError(f"Prompt {idx} must contain at least 1 token")
                gen_count = 0
                for _ in range(max_new_tokens):
                    kwargs: dict[str, Any] = {}
                    if _model_accepts_kwarg(student_model, "use_cache"):
                        kwargs["use_cache"] = False
                    if _model_accepts_kwarg(student_model, "logits_to_keep"):
                        kwargs["logits_to_keep"] = 1
                    out = (
                        student_model(input_ids=ids, **kwargs)
                        if _model_accepts_kwarg(student_model, "input_ids")
                        else student_model(ids)
                    )
                    logits = out.logits if hasattr(out, "logits") else out
                    next_logits = logits[0, -1, :].float()
                    if temperature > 0.0:
                        probs = torch.softmax(next_logits / float(temperature), dim=-1)
                        next_tok = torch.multinomial(probs, num_samples=1)
                    else:
                        next_tok = torch.argmax(next_logits, dim=-1, keepdim=True)
                    ids = torch.cat([ids, next_tok.view(1, 1)], dim=1)
                    gen_count += 1
                    if eos_token_id is not None and int(next_tok.item()) == int(eos_token_id):
                        break
                samples.append(
                    QADTurnSample(
                        turn_id=f"onpolicy_{idx}",
                        episode_id=f"ep_{idx}",
                        input_ids=ids.squeeze(0).cpu(),
                        response_len=gen_count,
                    )
                )
    finally:
        if was_training:
            student_model.train()
    return samples


def _cosine_warmup_lr(
    step: int,
    total_steps: int,
    base_lr: float,
    warmup_ratio: float,
    min_lr_ratio: float,
) -> float:
    total = max(int(total_steps), 1)
    warmup = int(round(total * warmup_ratio)) if total > 1 and warmup_ratio > 0.0 else 0
    if warmup > 0 and step < warmup:
        return base_lr * float(step + 1) / float(warmup)
    if total <= warmup:
        return base_lr
    progress = min(1.0, max(0.0, float(step - warmup) / float(max(total - warmup, 1))))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return base_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * cosine)


def _build_qad_optimizer(
    student_model: nn.Module,
    cfg: Qwen4QADTrainConfig,
) -> tuple[torch.optim.Optimizer, list[torch.nn.Parameter]]:
    scale_params: list[torch.nn.Parameter] = []
    other_params: list[torch.nn.Parameter] = []
    for pname, param in student_model.named_parameters():
        if not param.requires_grad:
            continue
        if pname.endswith(".scales") or pname == "scales":
            scale_params.append(param)
        else:
            other_params.append(param)

    trainable = other_params + scale_params
    if not trainable:
        raise RuntimeError(
            "Student model has zero trainable QAD parameters. Call apply_mixed_precision_fake_quant "
            "with qa_lora_rank > 0, learnable_scales=True, or freeze_base_weight=False."
        )

    groups: list[dict[str, Any]] = []
    if other_params:
        groups.append({"params": other_params, "lr": float(cfg.lr), "base_lr": float(cfg.lr), "weight_decay": float(cfg.weight_decay)})
    if scale_params:
        # LSQ best practice: per-group W4 scales are O(1e-2), so damp default scale LR by 0.1x
        # when co-optimizing with QA-LoRA / STE weights to prevent discrete grid-boundary overshoot.
        default_scale_lr = float(cfg.lr) * (0.1 if other_params else 1.0)
        s_lr = float(cfg.scale_lr if cfg.scale_lr is not None else default_scale_lr)
        groups.append({"params": scale_params, "lr": s_lr, "base_lr": s_lr, "weight_decay": 0.0})

    opt = torch.optim.AdamW(
        groups,
        betas=(float(cfg.adam_beta1), float(cfg.adam_beta2)),
    )
    return opt, trainable


def _summarize_repetition_metrics(
    token_seqs: Sequence[Sequence[int] | torch.Tensor],
    cfg: Qwen4QADTrainConfig,
) -> dict[str, Any]:
    per_turn = [
        compute_repetition_loop_metrics(
            seq,
            think_end_token_id=cfg.think_end_token_id,
            ngram=cfg.repeat_ngram,
            repeat_frac_threshold=cfg.repeat_frac_threshold,
            max_unclosed_think_tokens=cfg.max_unclosed_think_tokens,
        )
        for seq in token_seqs
    ]
    if not per_turn:
        return {
            "num_turns": 0,
            "loop_collapse_count": 0,
            "loop_collapse_rate": 0.0,
            "closed_think_rate": 0.0,
            "mean_repeated_ngram_frac": 0.0,
            "mean_think_tokens": 0.0,
            "per_turn": [],
        }
    n = len(per_turn)
    collapse_count = sum(1 for m in per_turn if m["is_loop_collapse"])
    closed_count = sum(1 for m in per_turn if m["has_closed_think"])
    return {
        "num_turns": n,
        "loop_collapse_count": collapse_count,
        "loop_collapse_rate": float(collapse_count) / float(n),
        "closed_think_rate": float(closed_count) / float(n),
        "mean_repeated_ngram_frac": sum(float(m["repeated_ngram_frac"]) for m in per_turn) / float(n),
        "mean_think_tokens": sum(float(m["think_tokens"]) for m in per_turn) / float(n),
        "per_turn": per_turn,
    }


def _episode_turn_weights(samples: Sequence[QADTurnSample]) -> list[float]:
    """Episode-then-turn exact weighting: 1 / (B * M_e) matching aggregate_episode_then_turn."""
    ep_counts: dict[str, int] = defaultdict(int)
    for sample in samples:
        ep_counts[sample.episode_id] += 1
    num_episodes = len(ep_counts)
    return [1.0 / float(num_episodes * ep_counts[s.episode_id]) for s in samples]


def run_qad_distillation_steps(
    student_model: nn.Module,
    samples: Sequence[QADTurnSample],
    cfg: Qwen4QADTrainConfig,
    *,
    teacher_model: nn.Module | None = None,
    teacher_targets: Sequence[TeacherTopKTargets] | None = None,
    teacher_cache_path: str | Path | None = None,
    optimizer: torch.optim.Optimizer | None = None,
    device: torch.device | str | None = None,
    num_steps: int | None = None,
    on_step_callback: Callable[[dict[str, Any]], None] | None = None,
    processor: Any = None,
    image_cache: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute Stage 8 QAD distillation steps (or 0-step PTQ evaluation for ``arm="ptq_eval"``).

    Supports memory-efficient two-pass execution on ``4x A100-80GB``:
      - Pass 0: If ``teacher_targets`` are not provided directly, loads cached
        :class:`TeacherTopKTargets` from ``teacher_cache_path`` or computes them once from
        ``teacher_model`` onto CPU/disk so teacher and student never co-reside in VRAM.
      - Pass 1: Optimizes the fake-quantized 4-bit student via :func:`compute_qad_turn_loss`
        (``reverse_kl``, ``jsd_0.5``, or ``hybrid_rkl_jsd``), tracking loss monotonicity,
        ``<think>`` repetition-loop metrics, and gradient health.
    """
    from g1.training.qwen4_moe.fsdp2_runtime import set_fsdp2_grad_sync

    cfg.validate()
    qad_cfg = cfg.to_qad_config()
    t0 = time.monotonic()

    dist_active = bool(dist.is_available() and dist.is_initialized())
    rank = dist.get_rank() if dist_active else 0

    if device is None:
        first_param = next(student_model.parameters(), None)
        dev = first_param.device if first_param is not None else torch.device("cpu")
    else:
        dev = torch.device(device)

    effective_steps = 0 if cfg.arm == "ptq_eval" else int(cfg.num_steps if num_steps is None else num_steps)
    if cfg.arm != "ptq_eval" and effective_steps < 1:
        raise ValueError(f"num_steps must be >= 1 for arm={cfg.arm!r}, got {effective_steps}")

    # Resolve Pass-0 TeacherTopKTargets (CPU-resident or pre-cached on disk).
    targets_source = "none"
    resolved_targets: list[TeacherTopKTargets] | None = None
    if teacher_targets is not None:
        if len(teacher_targets) != len(samples):
            raise ValueError(
                f"Length mismatch: len(teacher_targets)={len(teacher_targets)} != len(samples)={len(samples)}"
            )
        resolved_targets = list(teacher_targets)
        targets_source = "precomputed_memory"
    elif teacher_cache_path is not None and Path(teacher_cache_path).is_file():
        resolved_targets = load_teacher_topk_cache(teacher_cache_path)
        if len(resolved_targets) != len(samples):
            raise ValueError(
                f"Cached targets count ({len(resolved_targets)}) != len(samples) ({len(samples)})"
            )
        targets_source = f"disk_cache:{teacher_cache_path}"
    elif teacher_model is not None and samples:
        resolved_targets = cache_teacher_topk_targets(
            teacher_model,
            samples,
            qad_cfg,
            device=dev,
            cache_path=teacher_cache_path,
            processor=processor,
            image_cache=image_cache,
            max_seq_len=cfg.max_seq_len,
            rank=rank,
        )
        targets_source = "pass0_teacher_scored"
    elif cfg.arm != "ptq_eval":
        raise ValueError(
            "Stage 8 QAD training requires teacher_targets, an existing teacher_cache_path, or teacher_model"
        )

    if cfg.arm != "ptq_eval" and not samples:
        raise ValueError(f"arm={cfg.arm!r} requires at least one QADTurnSample")

    # Arm 0: PTQ direct evaluation (0 training steps, strictly no weight updates).
    if cfg.arm == "ptq_eval":
        ptq_loss: float | None = None
        pred_seqs: list[torch.Tensor] = []
        if samples and resolved_targets is not None:
            weights = _episode_turn_weights(samples)
            was_training = student_model.training
            student_model.eval()
            try:
                with torch.no_grad():
                    total_loss = 0.0
                    for sample, tgt, w in zip(samples, resolved_targets, weights):
                        logits = forward_qad_response_logits(
                            student_model,
                            sample,
                            dev,
                            processor=processor,
                            image_cache=image_cache,
                            max_seq_len=cfg.max_seq_len,
                        )
                        out = compute_qad_turn_loss(logits, tgt, qad_cfg)
                        total_loss += float(out.loss.item()) * w
                        pred_seqs.append(torch.argmax(logits.detach(), dim=-1).cpu())
                    ptq_loss = total_loss
            finally:
                if was_training:
                    student_model.train()

        return {
            "arm": cfg.arm,
            "distill_loss": cfg.distill_loss,
            "targets_source": targets_source,
            "steps_completed": 0,
            "initial_loss": ptq_loss,
            "final_loss": ptq_loss,
            "loss_delta": 0.0 if ptq_loss is not None else None,
            "loss_reduction_ratio": 0.0 if ptq_loss is not None else None,
            "is_monotonically_non_increasing": True,
            "loss_history": [],
            "steps": [],
            "repetition_loop_metrics": _summarize_repetition_metrics([s.target_ids for s in samples], cfg),
            "student_pred_repetition_metrics": _summarize_repetition_metrics(pred_seqs, cfg),
            "grad_health": {
                "all_finite": True,
                "max_grad_norm": 0.0,
                "min_grad_norm": 0.0,
                "mean_grad_norm": 0.0,
                "nonzero_grad_steps": 0,
                "trainable_param_tensors": sum(1 for p in student_model.parameters() if p.requires_grad),
            },
            "wall_seconds": round(time.monotonic() - t0, 4),
        }

    assert resolved_targets is not None

    # Pass 1: Optimize fake-quantized 4-bit student via compute_qad_turn_loss.
    manage_lr = optimizer is None
    if optimizer is None:
        optimizer, trainable_params = _build_qad_optimizer(student_model, cfg)
    else:
        trainable_params = [p for p in student_model.parameters() if p.requires_grad]
        if not trainable_params:
            raise RuntimeError("Provided optimizer has zero trainable student parameters")

    weights = _episode_turn_weights(samples)
    loss_history: list[float] = []
    step_logs: list[dict[str, Any]] = []
    grad_norms: list[float] = []
    nonzero_grad_steps = 0
    last_pred_seqs: list[torch.Tensor] = []

    world_size = dist.get_world_size() if dist_active else 1
    use_minibatch = cfg.batch_turns_per_rank is not None
    num_samples = len(samples)

    if use_minibatch:
        assert cfg.batch_turns_per_rank is not None
        k_local = int(cfg.batch_turns_per_rank)
        global_bs = k_local * world_size
        perm_rng = random.Random(int(cfg.seed))
        base_perm = list(range(num_samples))
        perm_rng.shuffle(base_perm)

        # Deterministic probe subset (up to 32 turns) evaluated before & after QAD for exact apples-to-apples delta.
        probe_n = min(num_samples, 32)
        probe_indices = list(range(probe_n))

        def _eval_probe_subset() -> tuple[float, list[torch.Tensor]]:
            student_model.eval()
            padded = ((probe_n + world_size - 1) // world_size) * world_size
            local_probe = [probe_indices[i % probe_n] for i in range(rank, padded, world_size)]
            local_loss_sum = 0.0
            local_cnt = 0
            local_preds: list[torch.Tensor] = []
            with torch.no_grad():
                for slot_i, idx in enumerate(local_probe):
                    g_pos = slot_i * world_size + rank
                    logits = forward_qad_response_logits(
                        student_model,
                        samples[idx],
                        dev,
                        processor=processor,
                        image_cache=image_cache,
                        max_seq_len=cfg.max_seq_len,
                    )
                    if g_pos < probe_n:
                        turn_out = compute_qad_turn_loss(logits, resolved_targets[idx], qad_cfg)
                        local_loss_sum += float(turn_out.loss.item())
                        local_cnt += 1
                        local_preds.append(torch.argmax(logits.detach(), dim=-1).cpu())
            if dist_active and world_size > 1:
                agg = torch.tensor([local_loss_sum, float(local_cnt)], device=dev, dtype=torch.float64)
                dist.all_reduce(agg, op=dist.ReduceOp.SUM)
                mean_loss = float(agg[0].item()) / max(float(agg[1].item()), 1.0)
            else:
                mean_loss = local_loss_sum / max(float(local_cnt), 1.0)
            student_model.train()
            return mean_loss, local_preds

        initial_probe_loss, _ = _eval_probe_subset()
        if rank == 0:
            print(
                f"[Qwen4-QAD] Initial probe loss ({probe_n} turns, k_local={k_local}, global_bs={global_bs}, "
                f"steps={effective_steps}, total_turns={num_samples}): {initial_probe_loss:.6f}",
                flush=True,
            )
    else:
        initial_probe_loss = None

    student_model.train()
    for step in range(effective_steps):
        step_t0 = time.monotonic()
        if manage_lr:
            for group in optimizer.param_groups:
                base_lr = float(group.get("base_lr", cfg.lr))
                group["lr"] = _cosine_warmup_lr(
                    step, effective_steps, base_lr, cfg.warmup_ratio, cfg.min_lr_ratio
                )
        current_lr = float(optimizer.param_groups[0]["lr"])

        optimizer.zero_grad(set_to_none=True)
        step_loss_val = 0.0
        step_tokens = 0
        other_t_vals: list[float] = []
        other_s_vals: list[float] = []
        step_preds: list[torch.Tensor] = []

        if use_minibatch:
            assert cfg.batch_turns_per_rank is not None
            k_local = int(cfg.batch_turns_per_rank)
            global_bs = k_local * world_size
            local_items: list[tuple[QADTurnSample, TeacherTopKTargets, float]] = []
            for m in range(k_local):
                cursor = step * global_bs + m * world_size + rank
                idx = base_perm[cursor % num_samples]
                local_items.append((samples[idx], resolved_targets[idx], 1.0 / float(k_local)))
        else:
            local_items = list(zip(samples, resolved_targets, weights))

        n_local = len(local_items)
        for s_idx, (sample, tgt, w) in enumerate(local_items):
            is_last_turn = s_idx == n_local - 1
            if dist_active:
                set_fsdp2_grad_sync(student_model, is_last_turn)
            student_logits = forward_qad_response_logits(
                student_model,
                sample,
                dev,
                processor=processor,
                image_cache=image_cache,
                max_seq_len=cfg.max_seq_len,
            )
            turn_out = compute_qad_turn_loss(student_logits, tgt, qad_cfg)
            scaled_loss = turn_out.loss * w
            scaled_loss.backward()

            step_loss_val += float(turn_out.loss.detach().item()) * w
            step_tokens += int(turn_out.num_tokens)
            other_t_vals.append(float(turn_out.mean_other_prob_teacher))
            other_s_vals.append(float(turn_out.mean_other_prob_student))
            if step == effective_steps - 1:
                step_preds.append(torch.argmax(student_logits.detach(), dim=-1).cpu())

        if dist_active:
            set_fsdp2_grad_sync(student_model, True)

        if use_minibatch and dist_active and world_size > 1:
            stats_t = torch.tensor(
                [step_loss_val, float(step_tokens)], device=dev, dtype=torch.float64
            )
            dist.all_reduce(stats_t, op=dist.ReduceOp.SUM)
            step_loss_val = float(stats_t[0].item()) / float(world_size)
            step_tokens = int(round(float(stats_t[1].item())))

        # Fail-closed gradient health audit prior to stepping (handles both Tensor & FSDP2 DTensor).
        for p in trainable_params:
            if p.grad is not None:
                g_local = getattr(p.grad, "_local_tensor", p.grad)
                if g_local.numel() > 0 and not torch.isfinite(g_local).all():
                    optimizer.zero_grad(set_to_none=True)
                    raise FloatingPointError(f"Non-finite gradient detected at QAD step {step}")

        grad_norm_t = torch.nn.utils.clip_grad_norm_(trainable_params, float(cfg.max_grad_norm))
        if hasattr(grad_norm_t, "full_tensor") and callable(grad_norm_t.full_tensor):
            grad_norm_t = grad_norm_t.full_tensor()
        grad_norm = float(grad_norm_t.item())
        if not math.isfinite(grad_norm):
            optimizer.zero_grad(set_to_none=True)
            raise FloatingPointError(f"Non-finite gradient norm ({grad_norm}) at QAD step {step}")

        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        loss_history.append(step_loss_val)
        grad_norms.append(grad_norm)
        if grad_norm > 0.0:
            nonzero_grad_steps += 1
        if step == effective_steps - 1:
            last_pred_seqs = step_preds

        step_wall = round(time.monotonic() - step_t0, 4)
        record = {
            "step": step,
            "loss": round(step_loss_val, 8),
            "lr": current_lr,
            "grad_norm": round(grad_norm, 6),
            "tokens": step_tokens,
            "mean_other_prob_teacher": round(sum(other_t_vals) / max(len(other_t_vals), 1), 6),
            "mean_other_prob_student": round(sum(other_s_vals) / max(len(other_s_vals), 1), 6),
            "wall_seconds": step_wall,
        }
        step_logs.append(record)
        if rank == 0 and (use_minibatch or effective_steps >= 10):
            print(
                f"[Qwen4-QAD] step {step + 1}/{effective_steps} "
                f"loss={step_loss_val:.6f} lr={current_lr:.2e} gnorm={grad_norm:.4f} "
                f"tokens={step_tokens} wall={step_wall:.1f}s",
                flush=True,
            )
        if on_step_callback is not None:
            on_step_callback(record)

    # Evaluate final post-step divergence under no_grad so final_loss reflects the updated weights.
    if use_minibatch:
        final_eval_loss, final_pred_seqs = _eval_probe_subset()
        initial_loss = float(initial_probe_loss) if initial_probe_loss is not None else loss_history[0]
        if rank == 0:
            print(
                f"[Qwen4-QAD] Final probe loss: {final_eval_loss:.6f} "
                f"(initial={initial_loss:.6f}, delta={final_eval_loss - initial_loss:+.6f})",
                flush=True,
            )
    else:
        student_model.eval()
        with torch.no_grad():
            final_eval_loss = 0.0
            final_pred_seqs = []
            for sample, tgt, w in zip(samples, resolved_targets, weights):
                logits = forward_qad_response_logits(
                    student_model,
                    sample,
                    dev,
                    processor=processor,
                    image_cache=image_cache,
                    max_seq_len=cfg.max_seq_len,
                )
                turn_out = compute_qad_turn_loss(logits, tgt, qad_cfg)
                final_eval_loss += float(turn_out.loss.item()) * w
                final_pred_seqs.append(torch.argmax(logits.detach(), dim=-1).cpu())
        student_model.train()
        initial_loss = loss_history[0]
    loss_delta = final_eval_loss - initial_loss
    reduction_ratio = (initial_loss - final_eval_loss) / max(abs(initial_loss), 1e-12)
    monotonic_non_increasing = all(
        b <= a + 1e-6 for a, b in zip(loss_history, loss_history[1:])
    )

    return {
        "arm": cfg.arm,
        "distill_loss": cfg.distill_loss,
        "targets_source": targets_source,
        "steps_completed": effective_steps,
        "initial_loss": round(initial_loss, 8),
        "final_step_loss": round(loss_history[-1], 8),
        "final_loss": round(final_eval_loss, 8),
        "loss_delta": round(loss_delta, 8),
        "loss_reduction_ratio": round(reduction_ratio, 6),
        "is_monotonically_non_increasing": monotonic_non_increasing,
        "loss_history": [round(v, 8) for v in loss_history],
        "steps": step_logs,
        "repetition_loop_metrics": _summarize_repetition_metrics([s.target_ids for s in samples], cfg),
        "student_pred_repetition_metrics": _summarize_repetition_metrics(
            final_pred_seqs or last_pred_seqs, cfg
        ),
        "grad_health": {
            "all_finite": True,
            "max_grad_norm": round(max(grad_norms), 6) if grad_norms else 0.0,
            "min_grad_norm": round(min(grad_norms), 6) if grad_norms else 0.0,
            "mean_grad_norm": round(sum(grad_norms) / len(grad_norms), 6) if grad_norms else 0.0,
            "nonzero_grad_steps": nonzero_grad_steps,
            "trainable_param_tensors": len(trainable_params),
        },
        "wall_seconds": round(time.monotonic() - t0, 4),
    }


# ---------------------------------------------------------------------------
# 5. Bit-Exact Packed W4A16 + BF16 Preserved Checkpoint Exporter (0-ULP Parity)
# ---------------------------------------------------------------------------


def pack_int4_to_int32(q_int: torch.Tensor, *, symmetric: bool = False) -> torch.Tensor:
    """Losslessly pack 8x 4-bit quantized values along the last dimension into ``int32`` words."""
    if q_int.ndim not in {2, 3}:
        raise ValueError(f"Expected 2D or 3D q_int tensor, got shape {tuple(q_int.shape)}")
    in_features = int(q_int.shape[-1])
    if in_features <= 0 or in_features % _VALUES_PER_INT32 != 0:
        raise ValueError(
            f"Last dimension ({in_features}) must be a positive multiple of {_VALUES_PER_INT32}"
        )

    q_i64 = q_int.detach().to(torch.int64)
    if symmetric:
        if int(q_i64.min().item()) < -8 or int(q_i64.max().item()) > 7:
            raise ValueError("Symmetric 4-bit values must lie in [-8, 7]")
        q_u4 = q_i64 + 8
    else:
        if int(q_i64.min().item()) < 0 or int(q_i64.max().item()) > 15:
            raise ValueError("Affine 4-bit values must lie in [0, 15]")
        q_u4 = q_i64

    orig_shape = q_int.shape
    q_oct = q_u4.reshape(*orig_shape[:-1], in_features // _VALUES_PER_INT32, _VALUES_PER_INT32)
    acc = torch.zeros((*orig_shape[:-1], in_features // _VALUES_PER_INT32), device=q_int.device, dtype=torch.int64)
    for b in range(_VALUES_PER_INT32):
        acc = acc | ((q_oct[..., b] & 0xF) << (4 * b))

    # Exact unsigned 32-bit bit-pattern cast into signed int32 without overflow UB.
    packed = torch.where(acc >= (1 << 31), acc - (1 << 32), acc).to(torch.int32)
    return packed.contiguous()


def unpack_int32_to_int4(qweight: torch.Tensor, *, symmetric: bool = False) -> torch.Tensor:
    """Exact inverse of :func:`pack_int4_to_int32` restoring ``uint8`` [0, 15] or ``int8`` [-8, 7]."""
    if qweight.ndim not in {2, 3} or qweight.dtype != torch.int32:
        raise ValueError(
            f"Expected 2D/3D int32 qweight tensor, got shape={tuple(qweight.shape)}, dtype={qweight.dtype}"
        )
    orig_shape = qweight.shape
    u64 = qweight.detach().to(torch.int64) & 0xFFFFFFFF
    nibbles = [((u64 >> (4 * b)) & 0xF) for b in range(_VALUES_PER_INT32)]
    stacked = torch.stack(nibbles, dim=-1).reshape(*orig_shape[:-1], orig_shape[-1] * _VALUES_PER_INT32)
    if symmetric:
        return (stacked - 8).to(torch.int8).contiguous()
    return stacked.to(torch.uint8).contiguous()


def dequantize_packed_w4a16(
    qweight: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor,
    *,
    symmetric: bool = False,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Unpack ``int32`` ``qweight`` and dequantize via :func:`dequantize_w4a16_affine` (0-ULP)."""
    q_int = unpack_int32_to_int4(qweight, symmetric=symmetric)
    return dequantize_w4a16_affine(q_int, scales, zeros, symmetric=symmetric, dtype=dtype)


def export_mixed_precision_w4a16_checkpoint(
    model: nn.Module,
    out_dir: str | Path,
    grid_cfg: MixedPrecisionGridConfig,
    *,
    target_formats: Sequence[str] = ("vllm_marlin", "mlx_4bit"),
) -> dict[str, Any]:
    """Export Stage 8 mixed-precision W4A16 checkpoint with 0-ULP train-to-export grid parity.

    Writes atomically into ``out_dir``:
      - ``model.safetensors``:
          * Packed ``qweight`` (``int32``, 8x 4-bit values per word), ``scales`` (``float32``),
            and ``zeros`` (``float32``) for every ``"w4_routed_expert"`` tensor.
          * Verbatim ``bfloat16`` tensors for every ``"bf16_preserved"`` module (Vision,
            MoE Router Gate, DeltaNet, QSA Attention, Shared Expert, ``lm_head``, norms, MTP).
          * Offline ``"w4_ple_table"`` tensors (packed when shape permits and
            ``grid_cfg.quantize_ple_table=True``, otherwise preserved in BF16 with offline metadata).
      - ``quant_manifest.json``:
          * Machine-readable Stage 9 deployment contract containing ``group_size``, ``bits``,
            ``symmetric``, ``preserved_modules``, ``mlx_compat``, ``vllm_compat``,
            ``w4_ple_table_metadata``, and exact footprint estimates.
    """
    grid_cfg.validate()
    target_formats_tuple = tuple(target_formats)
    if not target_formats_tuple:
        raise ValueError("target_formats must be non-empty")
    unknown = [fmt for fmt in target_formats_tuple if fmt not in VALID_TARGET_FORMATS]
    if unknown:
        raise ValueError(f"Unsupported target_formats={unknown!r}; valid={sorted(VALID_TARGET_FORMATS)}")

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    tensors: dict[str, torch.Tensor] = {}
    quantized_modules: list[str] = []
    preserved_modules: list[str] = []
    ple_table_metadata: list[dict[str, Any]] = []
    handled_prefixes: list[str] = []

    routed_expert_params = 0
    sensitive_gpu_params = 0
    ple_params = 0
    quantized_tensor_groups = 0
    preserved_bf16_tensors = 0

    def _is_handled(name: str) -> bool:
        return any(name == p or name.startswith(p + ".") for p in handled_prefixes)

    def _store_packed(prefix: str, q_int: torch.Tensor, scales: torch.Tensor, zeros: torch.Tensor) -> None:
        nonlocal quantized_tensor_groups
        tensors[f"{prefix}.qweight"] = pack_int4_to_int32(q_int, symmetric=grid_cfg.symmetric).cpu()
        tensors[f"{prefix}.scales"] = scales.detach().to(torch.float32).cpu().contiguous()
        tensors[f"{prefix}.zeros"] = zeros.detach().to(torch.float32).cpu().contiguous()
        quantized_tensor_groups += 1

    def _store_preserved_tensor(key: str, tensor: torch.Tensor) -> None:
        nonlocal preserved_bf16_tensors
        t = tensor.detach().cpu()
        if t.is_floating_point():
            t = t.to(torch.bfloat16)
        tensors[key] = t.contiguous()
        preserved_bf16_tensors += 1

    with torch.no_grad():
        for name, mod in model.named_modules():
            if not name or _is_handled(name):
                continue

            # 1. Already-wrapped 2D FakeQuantW4A16Linear -> bit-exact export_packed().
            if isinstance(mod, FakeQuantW4A16Linear):
                if classify_qwen4_quant_layer(name, grid_cfg) != "w4_routed_expert":
                    raise RuntimeError(f"Refusing to export quantized non-routed-expert module: {name}")
                if mod.group_size != grid_cfg.group_size or mod.symmetric != grid_cfg.symmetric:
                    raise ValueError(
                        f"Grid mismatch on {name}: module=(group_size={mod.group_size}, symmetric={mod.symmetric}) "
                        f"!= grid_cfg=(group_size={grid_cfg.group_size}, symmetric={grid_cfg.symmetric})"
                    )
                q_int, scales, zeros = mod.export_packed()
                _store_packed(name, q_int, scales, zeros)
                quantized_modules.append(name)
                routed_expert_params += int(mod.weight.numel())
                if mod.bias is not None:
                    _store_preserved_tensor(f"{name}.bias", mod.bias)
                    sensitive_gpu_params += int(mod.bias.numel())
                handled_prefixes.append(name)
                continue

            # 2. Already-wrapped 3D FakeQuantW4A16MoEExperts -> bit-exact export_packed().
            if isinstance(mod, FakeQuantW4A16MoEExperts):
                if classify_qwen4_quant_layer(name, grid_cfg) != "w4_routed_expert":
                    raise RuntimeError(f"Refusing to export quantized non-routed-expert 3D module: {name}")
                if mod.group_size != grid_cfg.group_size or mod.symmetric != grid_cfg.symmetric:
                    raise ValueError(
                        f"Grid mismatch on {name}: module=(group_size={mod.group_size}, symmetric={mod.symmetric}) "
                        f"!= grid_cfg=(group_size={grid_cfg.group_size}, symmetric={grid_cfg.symmetric})"
                    )
                packed_map = mod.export_packed()
                for pname, (q_int, scales, zeros) in packed_map.items():
                    prefix = name if (pname == "weight" and len(packed_map) == 1) else f"{name}.{pname}"
                    _store_packed(prefix, q_int, scales, zeros)
                    quantized_modules.append(prefix)
                    routed_expert_params += int(q_int.numel())
                for pname, param in mod.wrapped_module.named_parameters():
                    _store_preserved_tensor(f"{name}.{pname}", param)
                    sensitive_gpu_params += int(param.numel())
                for bname, buf in mod.wrapped_module.named_buffers():
                    _store_preserved_tensor(f"{name}.{bname}", buf)
                handled_prefixes.append(name)
                continue

            # 3. Direct unwrapped modules (supports direct PTQ export without prior fake-quant wrapping).
            direct_params = list(mod.named_parameters(recurse=False))
            direct_buffers = list(mod.named_buffers(recurse=False))
            if not direct_params and not direct_buffers:
                continue

            layer_cls = classify_qwen4_quant_layer(name, grid_cfg)

            if layer_cls == "w4_routed_expert":
                if isinstance(mod, nn.Linear):
                    eff_scale_dtype = (
                        torch.bfloat16
                        if (grid_cfg.integer_zero_point and mod.weight.dtype == torch.bfloat16)
                        else None
                    )
                    q_int, scales, zeros = pack_w4a16_affine(
                        mod.weight.detach(),
                        group_size=grid_cfg.group_size,
                        symmetric=grid_cfg.symmetric,
                        integer_zero_point=grid_cfg.integer_zero_point,
                        scale_dtype=eff_scale_dtype,
                    )
                    _store_packed(name, q_int, scales, zeros)
                    quantized_modules.append(name)
                    routed_expert_params += int(mod.weight.numel())
                    if mod.bias is not None:
                        _store_preserved_tensor(f"{name}.bias", mod.bias)
                        sensitive_gpu_params += int(mod.bias.numel())
                    handled_prefixes.append(name)
                else:
                    for pname, param in direct_params:
                        full_key = f"{name}.{pname}"
                        if param.ndim in {2, 3} and param.is_floating_point() and param.shape[-1] % grid_cfg.group_size == 0:
                            prefix = name if (pname == "weight" and len(direct_params) == 1) else full_key
                            eff_scale_dtype = (
                                torch.bfloat16
                                if (grid_cfg.integer_zero_point and param.dtype == torch.bfloat16)
                                else None
                            )
                            q_int, scales, zeros = pack_w4a16_affine(
                                param.detach(),
                                group_size=grid_cfg.group_size,
                                symmetric=grid_cfg.symmetric,
                                integer_zero_point=grid_cfg.integer_zero_point,
                                scale_dtype=eff_scale_dtype,
                            )
                            _store_packed(prefix, q_int, scales, zeros)
                            quantized_modules.append(prefix)
                            routed_expert_params += int(param.numel())
                        else:
                            _store_preserved_tensor(full_key, param)
                            sensitive_gpu_params += int(param.numel())
                    for bname, buf in direct_buffers:
                        _store_preserved_tensor(f"{name}.{bname}", buf)
                continue

            if layer_cls == "w4_ple_table":
                for pname, param in direct_params:
                    full_key = f"{name}.{pname}"
                    ple_params += int(param.numel())
                    can_pack = (
                        grid_cfg.quantize_ple_table
                        and param.ndim in {2, 3}
                        and param.is_floating_point()
                        and int(param.shape[-1]) % grid_cfg.group_size == 0
                    )
                    if can_pack:
                        q_int, scales, zeros = pack_w4a16_affine(
                            param.detach(),
                            group_size=grid_cfg.group_size,
                            symmetric=grid_cfg.symmetric,
                            integer_zero_point=grid_cfg.integer_zero_point,
                        )
                        _store_packed(full_key, q_int, scales, zeros)
                    else:
                        _store_preserved_tensor(full_key, param)
                    ple_table_metadata.append(
                        {
                            "name": full_key,
                            "module_name": name,
                            "shape": list(param.shape),
                            "bits": grid_cfg.bits,
                            "group_size": grid_cfg.group_size,
                            "symmetric": grid_cfg.symmetric,
                            "offline_quant_enabled": bool(grid_cfg.quantize_ple_table),
                            "packed_in_checkpoint": bool(can_pack),
                            "storage_tier": "host_ram_ple_offload",
                        }
                    )
                for bname, buf in direct_buffers:
                    _store_preserved_tensor(f"{name}.{bname}", buf)
                continue

            # 4. `bf16_preserved`: Vision, Router Gate, DeltaNet, QSA, Shared Expert, LM Head, Norms, MTP.
            preserved_modules.append(name)
            for pname, param in direct_params:
                _store_preserved_tensor(f"{name}.{pname}", param)
                sensitive_gpu_params += int(param.numel())
            for bname, buf in direct_buffers:
                _store_preserved_tensor(f"{name}.{bname}", buf)

    # Atomic safetensors write.
    weights_path = out_path / "model.safetensors"
    tmp_weights = out_path / f".model.safetensors.tmp.{os.getpid()}"
    safetensors_save_file(
        tensors,
        str(tmp_weights),
        metadata={
            "format": "g1_qwen4_mixed_precision_w4a16",
            "bits": str(grid_cfg.bits),
            "group_size": str(grid_cfg.group_size),
            "symmetric": str(grid_cfg.symmetric).lower(),
            "parity_guarantee": "0-ulp_train_to_export",
        },
    )
    os.replace(tmp_weights, weights_path)

    preserved_sorted = sorted(set(preserved_modules))
    quantized_sorted = sorted(set(quantized_modules))
    footprint = estimate_mixed_precision_footprint(
        routed_expert_params=routed_expert_params,
        sensitive_gpu_params=sensitive_gpu_params,
        ple_params=ple_params,
        group_size=grid_cfg.group_size,
    )

    mlx_compatible = bool((not grid_cfg.symmetric) and grid_cfg.bits == 4 and grid_cfg.group_size in ALLOWED_GROUP_SIZES)
    vllm_compatible = bool(grid_cfg.bits == 4 and grid_cfg.group_size in ALLOWED_GROUP_SIZES)

    manifest: dict[str, Any] = {
        "schema_version": 1,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "parity_guarantee": "0-ulp_train_to_export",
        "weights_file": weights_path.name,
        "bits": grid_cfg.bits,
        "group_size": grid_cfg.group_size,
        "symmetric": grid_cfg.symmetric,
        "integer_zero_point": grid_cfg.integer_zero_point,
        "checkpoint_format": "single_file_w4a16",
        "target_formats": list(target_formats_tuple),
        "packing": {
            "qweight_dtype": "int32",
            "qweight_layout": "8x_int4_lsb_packed_along_in_features",
            "values_per_word": _VALUES_PER_INT32,
            "scales_dtype": "float32",
            "zeros_dtype": "float32",
            "dequant_formula": "(q_int - zeros) * scales" if not grid_cfg.symmetric else "q_int * scales",
            "mlx_bias_formula": "-zeros * scales" if not grid_cfg.symmetric else "0",
        },
        "preserved_modules": preserved_sorted,
        "quantized_modules": quantized_sorted,
        "w4_ple_table_metadata": ple_table_metadata,
        "invariants": {
            "preserve_vision_bf16": grid_cfg.preserve_vision_bf16,
            "preserve_router_gate_bf16": grid_cfg.preserve_router_gate_bf16,
            "preserve_deltanet_bf16": grid_cfg.preserve_deltanet_bf16,
            "preserve_attention_bf16": grid_cfg.preserve_attention_bf16,
            "preserve_shared_expert_bf16": grid_cfg.preserve_shared_expert_bf16,
            "preserve_lm_head_bf16": grid_cfg.preserve_lm_head_bf16,
        },
        "mlx_compat": {
            "compatible": mlx_compatible,
            "enabled": "mlx_4bit" in target_formats_tuple,
            "quantization": {
                "bits": grid_cfg.bits,
                "group_size": grid_cfg.group_size,
                "mode": "affine" if not grid_cfg.symmetric else "symmetric",
            },
            "bias_conversion": "biases = -zeros * scales",
            "bf16_preserved_modules": preserved_sorted,
        },
        "vllm_compat": {
            "compatible": vllm_compatible,
            "enabled": "vllm_marlin" in target_formats_tuple,
            "quant_method": "compressed-tensors",
            "kernel": "marlin_w4a16",
            "bits": grid_cfg.bits,
            "group_size": grid_cfg.group_size,
            "symmetric": grid_cfg.symmetric,
            "ignore": preserved_sorted,
        },
        "counts": {
            "total_tensors": len(tensors),
            "quantized_tensor_groups": quantized_tensor_groups,
            "preserved_bf16_tensors": preserved_bf16_tensors,
            "quantized_module_count": len(quantized_sorted),
            "preserved_module_count": len(preserved_sorted),
            "ple_table_count": len(ple_table_metadata),
        },
        "footprint_estimate": footprint,
    }

    manifest_path = out_path / "quant_manifest.json"
    tmp_manifest = out_path / f".quant_manifest.json.tmp.{os.getpid()}"
    tmp_manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_manifest, manifest_path)

    return {
        "out_dir": str(out_path),
        "weights_path": str(weights_path),
        "manifest_path": str(manifest_path),
        "manifest": manifest,
    }


# ---------------------------------------------------------------------------
# 5B. Streaming Native vLLM Marlin `compressed-tensors` W4A16 Exporter
# ---------------------------------------------------------------------------

_DTYPE_NBYTES_MAP: dict[str, int] = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "I16": 2,
    "U16": 2,
    "F16": 2,
    "BF16": 2,
    "I32": 4,
    "U32": 4,
    "F32": 4,
    "I64": 8,
    "U64": 8,
    "F64": 8,
}


def pack_compressed_tensors_int4(
    q_vals: torch.Tensor,
    *,
    packed_dim: int = 1,
    signed_input: bool = False,
) -> torch.Tensor:
    """Bit-exact equivalent of ``compressed_tensors.compressors.pack_quantized.pack_to_int32(..., num_bits=4)``.

    Packs 8 consecutive 4-bit integers LSB-first into ``int32`` words along ``packed_dim``:
      - ``packed_dim == 1`` (weights along ``K = in_features``): ``[..., N, K] -> [..., N, K // 8]``
      - ``packed_dim == 0`` (zero-points along ``N = out_features``): ``[..., N, G] -> [..., N // 8, G]``
    When ``signed_input=True``, expects signed ``int8`` values in ``[-8, 7]`` and adds ``+8`` -> ``[0, 15]``;
    when ``signed_input=False``, expects unsigned values in ``[0, 15]``.
    """
    if q_vals.ndim not in {2, 3}:
        raise ValueError(f"Expected 2D or 3D tensor for compressed-tensors packing, got {tuple(q_vals.shape)}")
    if packed_dim not in (0, 1):
        raise ValueError(f"packed_dim must be 0 or 1, got {packed_dim!r}")

    if packed_dim == 1:
        return pack_int4_to_int32(q_vals, symmetric=signed_input)

    # packed_dim == 0: transpose the two matrix axes (-2, -1), pack along last dim, transpose back.
    t_vals = q_vals.transpose(-2, -1).contiguous()
    packed_t = pack_int4_to_int32(t_vals, symmetric=signed_input)
    return packed_t.transpose(-2, -1).contiguous()


def unpack_compressed_tensors_int4(
    packed: torch.Tensor,
    orig_dim_size: int | None = None,
    *,
    packed_dim: int = 1,
    as_signed: bool = False,
) -> torch.Tensor:
    """Exact inverse of :func:`pack_compressed_tensors_int4` (and ``compressed_tensors.unpack_from_int32``)."""
    if packed.ndim not in {2, 3} or packed.dtype != torch.int32:
        raise ValueError(
            f"Expected 2D or 3D int32 tensor for compressed-tensors unpack, got shape={tuple(packed.shape)}, dtype={packed.dtype}"
        )
    if packed_dim not in (0, 1):
        raise ValueError(f"packed_dim must be 0 or 1, got {packed_dim!r}")

    if packed_dim == 1:
        unpacked = unpack_int32_to_int4(packed, symmetric=as_signed)
        if orig_dim_size is not None and int(unpacked.shape[-1]) != int(orig_dim_size):
            unpacked = unpacked[..., : int(orig_dim_size)].contiguous()
        return unpacked

    t_packed = packed.transpose(-2, -1).contiguous()
    unpacked_t = unpack_int32_to_int4(t_packed, symmetric=as_signed)
    unpacked = unpacked_t.transpose(-2, -1).contiguous()
    if orig_dim_size is not None and int(unpacked.shape[-2]) != int(orig_dim_size):
        unpacked = unpacked[..., : int(orig_dim_size), :].contiguous()
    return unpacked


def dequantize_compressed_tensors_w4a16(
    weight_packed: torch.Tensor,
    weight_scale: torch.Tensor,
    weight_zero_point: torch.Tensor | None = None,
    *,
    symmetric: bool = False,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Exact inverse of vLLM Marlin / ``compressed-tensors`` ``pack-quantized`` W4A16 tensors.

    Computes ``(q_u4 - zp_u4) * weight_scale`` (asymmetric, matching Marlin ``scalar_types.uint4``
    and ``compressed_tensors`` ``(q_s4 - zp_s4) * scale`` to 0-ULP) or ``q_s4 * weight_scale``
    (symmetric, matching Marlin ``scalar_types.uint4b8``).
    """
    out_dtype = weight_scale.dtype if dtype is None else dtype
    if symmetric:
        q_s4 = unpack_compressed_tensors_int4(weight_packed, packed_dim=1, as_signed=True)
        zeros = torch.zeros_like(weight_scale, dtype=torch.float32)
        return dequantize_w4a16_affine(
            q_s4,
            weight_scale.to(torch.float32),
            zeros,
            symmetric=True,
            dtype=out_dtype,
        )

    if weight_zero_point is None:
        raise ValueError("Asymmetric compressed-tensors W4A16 dequantization requires weight_zero_point")
    out_features = int(weight_packed.shape[-2])
    q_u4 = unpack_compressed_tensors_int4(weight_packed, packed_dim=1, as_signed=False)
    zp_u4 = unpack_compressed_tensors_int4(
        weight_zero_point,
        orig_dim_size=out_features,
        packed_dim=0,
        as_signed=False,
    )
    return dequantize_w4a16_affine(
        q_u4,
        weight_scale.to(torch.float32),
        zp_u4.to(torch.float32),
        symmetric=False,
        dtype=out_dtype,
    )


def build_vllm_compressed_tensors_quant_config(
    grid_cfg: MixedPrecisionGridConfig,
) -> dict[str, Any]:
    """Emit the Perlmutter-verified ``vLLM`` Marlin ``compressed-tensors`` W4A16 ``quantization_config``.

    Targets ONLY routed MoE expert projections (``re:.*\\.mlp\\.experts\\.\\d+\\.(gate_proj|up_proj|down_proj)$``)
    and explicitly ignores Vision, Router Gate, DeltaNet, QSA, Shared Expert, Shared Expert Gate,
    HyperConnections, PLE / NGram Embedding, ``lm_head``, ``embed_tokens``, and MTP so every
    sensitive layer stays strictly BF16 inside ``vllm-openai:qwen4``.
    """
    grid_cfg.validate()
    return {
        "quant_method": "compressed-tensors",
        "format": "pack-quantized",
        "quantization_status": "compressed",
        "global_compression_ratio": None,
        "ignore": [
            "lm_head",
            "re:.*embed_tokens.*",
            "re:.*visual.*",
            "re:.*linear_attn.*",
            "re:.*self_attn.*",
            "re:.*shared_expert.*",
            r"re:.*\.mlp\.gate$",
            "re:.*hyper_connection.*",
            r"re:.*\.ple\..*",
            "re:.*mtp.*",
        ],
        "config_groups": {
            "group_0": {
                "format": "pack-quantized",
                "targets": [
                    r"re:.*\.mlp\.experts\.\d+\.(gate_proj|up_proj|down_proj)$",
                ],
                "weights": {
                    "actorder": None,
                    "block_structure": None,
                    "dynamic": False,
                    "group_size": int(grid_cfg.group_size),
                    "num_bits": int(grid_cfg.bits),
                    "observer": "minmax",
                    "observer_kwargs": {},
                    "strategy": "group",
                    "symmetric": bool(grid_cfg.symmetric),
                    "type": "int",
                },
                "input_activations": None,
                "output_activations": None,
            }
        },
    }


def quantize_expert_tensor_for_vllm(
    weight: torch.Tensor,
    *,
    group_size: int = 64,
    symmetric: bool = False,
    scales: torch.Tensor | None = None,
    chunk_experts: int = 32,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Quantize a 2D ``[N, K]`` or 3D ``[E, N, K]`` expert tensor into vLLM ``compressed-tensors`` W4A16.

    Returns ``(weight_packed, weight_scale_bf16, weight_zero_point_or_None)``:
      - ``weight_packed``: ``int32`` packed 8x along ``K`` (``packed_dim=1``)
      - ``weight_scale_bf16``: ``bfloat16`` ``[..., N, K // group_size]``
      - ``weight_zero_point``: ``int32`` packed 8x along ``N`` (``packed_dim=0``) when ``symmetric=False``,
        else ``None``.
    """
    if weight.ndim not in {2, 3}:
        raise ValueError(f"Expected 2D or 3D expert weight tensor, got shape {tuple(weight.shape)}")
    out_features = int(weight.shape[-2])
    in_features = int(weight.shape[-1])
    if in_features % group_size != 0:
        raise ValueError(f"in_features ({in_features}) must be divisible by group_size ({group_size})")
    if not symmetric and out_features % _VALUES_PER_INT32 != 0:
        raise ValueError(
            f"Asymmetric vLLM compressed-tensors W4A16 requires out_features ({out_features}) "
            f"to be divisible by {_VALUES_PER_INT32} for packed zero-points"
        )

    def _quant_chunk(w_c: torch.Tensor, s_c: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        q_int, s_f32, z_f32 = pack_w4a16_affine(
            w_c,
            group_size=group_size,
            symmetric=symmetric,
            scales=s_c,
            integer_zero_point=(not symmetric),
            scale_dtype=torch.bfloat16,
        )
        w_packed = pack_compressed_tensors_int4(q_int, packed_dim=1, signed_input=symmetric).cpu()
        w_scale = s_f32.to(torch.bfloat16).cpu().contiguous()
        if symmetric:
            w_zp = None
        else:
            w_zp = pack_compressed_tensors_int4(
                z_f32.to(torch.uint8), packed_dim=0, signed_input=False
            ).cpu()
        return w_packed, w_scale, w_zp

    with torch.no_grad():
        if weight.ndim == 2:
            return _quant_chunk(weight, scales)

        num_experts = int(weight.shape[0])
        step = max(1, int(chunk_experts))
        packed_chunks: list[torch.Tensor] = []
        scale_chunks: list[torch.Tensor] = []
        zp_chunks: list[torch.Tensor] = []
        for start in range(0, num_experts, step):
            end = min(num_experts, start + step)
            s_slice = scales[start:end] if scales is not None else None
            wp, ws, wz = _quant_chunk(weight[start:end], s_slice)
            packed_chunks.append(wp)
            scale_chunks.append(ws)
            if wz is not None:
                zp_chunks.append(wz)
        return (
            torch.cat(packed_chunks, dim=0).contiguous(),
            torch.cat(scale_chunks, dim=0).contiguous(),
            torch.cat(zp_chunks, dim=0).contiguous() if zp_chunks else None,
        )


def _tensor_nbytes(tensor: torch.Tensor) -> int:
    return int(tensor.numel()) * int(tensor.element_size())


def _safe_symlink_or_copy(src: Path, dst: Path) -> bool:
    """Create a zero-copy symlink ``dst -> src`` (falling back to copy only if symlinks are unsupported)."""
    if dst.is_symlink() or dst.exists():
        if dst.is_dir() and not dst.is_symlink():
            shutil.rmtree(dst)
        else:
            dst.unlink()
    try:
        os.symlink(src, dst)
        return True
    except OSError:
        if src.is_dir():
            shutil.copytree(src, dst)
        else:
            shutil.copy2(src, dst)
        return False


def _emit_per_expert_vllm_keys(
    *,
    out_tensors: dict[str, torch.Tensor],
    base_prefix: str,
    proj_name: str,
    weight_packed_3d: torch.Tensor,
    weight_scale_3d: torch.Tensor,
    weight_zp_3d: torch.Tensor | None,
    orig_out_in: tuple[int, int],
) -> list[str]:
    """Expand a 3D quantized expert bank ``[E, ...]`` into per-expert vLLM ``compressed-tensors`` keys."""
    num_experts = int(weight_packed_3d.shape[0])
    shape_t = torch.tensor([int(orig_out_in[0]), int(orig_out_in[1])], dtype=torch.int64)
    module_names: list[str] = []
    for e in range(num_experts):
        mod_prefix = f"{base_prefix}.{e}.{proj_name}"
        out_tensors[f"{mod_prefix}.weight_packed"] = weight_packed_3d[e].contiguous()
        out_tensors[f"{mod_prefix}.weight_scale"] = weight_scale_3d[e].contiguous()
        if weight_zp_3d is not None:
            out_tensors[f"{mod_prefix}.weight_zero_point"] = weight_zp_3d[e].contiguous()
        out_tensors[f"{mod_prefix}.weight_shape"] = shape_t.clone()
        module_names.append(mod_prefix)
    return module_names


def _lookup_trained_expert_override(
    trained_expert_weights: Mapping[str, Any] | None,
    ckpt_key: str,
) -> tuple[str | None, Any]:
    if not trained_expert_weights:
        return None, None
    candidates = [ckpt_key]
    if ckpt_key.startswith("model."):
        candidates.append(ckpt_key[len("model.") :])
    else:
        candidates.append(f"model.{ckpt_key}")
    if ckpt_key.endswith(".weight"):
        stem = ckpt_key[: -len(".weight")]
        candidates.append(stem)
        if stem.startswith("model."):
            candidates.append(stem[len("model.") :])
    for cand in candidates:
        if cand in trained_expert_weights:
            return cand, trained_expert_weights[cand]
    return None, None


def _strip_param_leaf_key(key: str) -> str:
    for suffix in (".weight", ".bias", ".running_mean", ".running_var"):
        if key.endswith(suffix):
            return key[: -len(suffix)]
    return key


def export_streaming_vllm_w4a16_checkpoint(
    base_model_dir: str | Path,
    export_dir: str | Path,
    grid_cfg: MixedPrecisionGridConfig,
    *,
    trained_expert_weights: Mapping[str, Any] | None = None,
    target_formats: Sequence[str] = ("vllm_marlin", "mlx_4bit"),
    chunk_experts: int = 32,
) -> dict[str, Any]:
    """Stream a sharded (or single-file) BF16 ``Qwen4-35B-A3B`` checkpoint into a native vLLM Marlin W4A16 checkpoint.

    Peak host RAM stays ``< 8 GB`` on a 33-shard 56B BF16 checkpoint:
      - Zero-copy symlinks ALL untouched shards (including 39 GiB PLE shards ``00001..00010``
        and untouched BF16 shards ``00032..00033``) plus tokenizer/processor/Python support files.
      - Streams expert-bearing shards one shard at a time, quantizing ONLY routed MoE experts
        (or substituting Stage 8 QAD trained expert weights/scales via ``trained_expert_weights``)
        into exact ``vLLM`` ``compressed-tensors`` ``pack-quantized`` keys
        (``weight_packed``, ``weight_scale``, ``weight_zero_point``, ``weight_shape``).
      - Preserves ALL sensitive layers (Vision, Router Gate, DeltaNet, QSA, Shared Expert,
        Shared Expert Gate, HyperConnections, PLE conv/proj/norm/multipliers, ``lm_head``,
        ``embed_tokens``, norms, MTP) strictly untouched in BF16.
      - Writes ``config.json`` (with verified ``quantization_config``),
        ``model.safetensors.index.json``, and ``quant_manifest.json`` atomically.
    """
    grid_cfg.validate()
    target_formats_tuple = tuple(target_formats)
    if not target_formats_tuple:
        raise ValueError("target_formats must be non-empty")
    unknown = [fmt for fmt in target_formats_tuple if fmt not in VALID_TARGET_FORMATS]
    if unknown:
        raise ValueError(f"Unsupported target_formats={unknown!r}; valid={sorted(VALID_TARGET_FORMATS)}")
    if grid_cfg.symmetric and "mlx_4bit" in target_formats_tuple:
        raise ValueError("mlx_4bit requires affine quantization (symmetric=False)")

    base_dir = Path(base_model_dir).expanduser().resolve()
    out_dir = Path(export_dir).expanduser().resolve()
    if not base_dir.is_dir():
        raise FileNotFoundError(f"base_model_dir does not exist: {base_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Discover base shards & weight_map (sharded index OR single model.safetensors).
    base_index_path = base_dir / "model.safetensors.index.json"
    single_weights_path = base_dir / "model.safetensors"
    shard_to_keys: dict[str, list[str]] = defaultdict(list)
    if base_index_path.is_file():
        base_index = json.loads(base_index_path.read_text(encoding="utf-8"))
        base_wm = base_index.get("weight_map")
        if not isinstance(base_wm, dict) or not base_wm:
            raise ValueError(f"Invalid or empty weight_map in {base_index_path}")
        for k, shard_name in base_wm.items():
            shard_to_keys[str(shard_name)].append(str(k))
    elif single_weights_path.is_file():
        with safe_open(str(single_weights_path), framework="pt", device="cpu") as sf:
            for k in sf.keys():
                shard_to_keys["model.safetensors"].append(str(k))
    else:
        raise FileNotFoundError(
            f"Expected model.safetensors.index.json or model.safetensors in {base_dir}"
        )

    # 2. Zero-copy symlink all support files/dirs (tokenizer, processor, encoding_qwen4.py, etc.).
    skip_copy_names = {
        "config.json",
        "model.safetensors.index.json",
        "quant_manifest.json",
        ".cache",
    }
    symlinked_support_files: list[str] = []
    for entry in sorted(base_dir.iterdir(), key=lambda p: p.name):
        if entry.name in skip_copy_names or entry.name.endswith(".safetensors"):
            continue
        if entry.name.startswith(".") and entry.name != ".gitattributes":
            continue
        _safe_symlink_or_copy(entry, out_dir / entry.name)
        symlinked_support_files.append(entry.name)

    # 3. Stream shard by shard: zero-copy symlink untouched shards, quantize ONLY routed MoE experts.
    new_weight_map: dict[str, str] = {}
    total_export_bytes = 0
    symlinked_shards: list[str] = []
    rewritten_shards: list[str] = []
    quantized_modules: list[str] = []
    preserved_modules_set: set[str] = set()
    ple_table_metadata: list[dict[str, Any]] = []
    consumed_overrides: set[str] = set()

    routed_expert_params = 0
    sensitive_gpu_params = 0
    ple_params = 0
    quantized_tensor_groups = 0
    preserved_bf16_tensors = 0

    for shard_name in sorted(shard_to_keys):
        keys = shard_to_keys[shard_name]
        src_shard = base_dir / shard_name
        dst_shard = out_dir / shard_name
        if not src_shard.is_file():
            raise FileNotFoundError(f"Missing base shard file: {src_shard}")

        expert_keys = [
            k for k in keys if classify_qwen4_quant_layer(k, grid_cfg) == "w4_routed_expert"
        ]

        # Fast zero-copy path for PLE-only and non-expert BF16 shards (0 tensor bytes read!).
        if not expert_keys:
            _safe_symlink_or_copy(src_shard, dst_shard)
            symlinked_shards.append(shard_name)
            with safe_open(str(src_shard), framework="pt", device="cpu") as sf:
                for k in keys:
                    new_weight_map[k] = shard_name
                    slc = sf.get_slice(k)
                    shape = [int(d) for d in slc.get_shape()]
                    dtype_str = str(slc.get_dtype())
                    numel = math.prod(shape) if shape else 1
                    total_export_bytes += numel * _DTYPE_NBYTES_MAP.get(dtype_str, 2)
                    cls = classify_qwen4_quant_layer(k, grid_cfg)
                    if cls == "w4_ple_table":
                        ple_params += numel
                        ple_table_metadata.append(
                            {
                                "name": k,
                                "module_name": _strip_param_leaf_key(k),
                                "shape": shape,
                                "bits": 16,
                                "group_size": grid_cfg.group_size,
                                "symmetric": grid_cfg.symmetric,
                                "offline_quant_enabled": bool(grid_cfg.quantize_ple_table),
                                "packed_in_checkpoint": False,
                                "storage_tier": "host_ram_ple_offload",
                            }
                        )
                    else:
                        sensitive_gpu_params += numel
                        preserved_bf16_tensors += 1
                        preserved_modules_set.add(_strip_param_leaf_key(k))
            continue

        # Streaming quantize path for a single expert-bearing shard (< 4 GB transient RAM).
        out_tensors: dict[str, torch.Tensor] = {}
        with safe_open(str(src_shard), framework="pt", device="cpu") as sf:
            for k in keys:
                cls = classify_qwen4_quant_layer(k, grid_cfg)
                if cls != "w4_routed_expert":
                    t = sf.get_tensor(k).contiguous()
                    out_tensors[k] = t
                    numel = int(t.numel())
                    if cls == "w4_ple_table":
                        ple_params += numel
                        ple_table_metadata.append(
                            {
                                "name": k,
                                "module_name": _strip_param_leaf_key(k),
                                "shape": list(t.shape),
                                "bits": 16,
                                "group_size": grid_cfg.group_size,
                                "symmetric": grid_cfg.symmetric,
                                "offline_quant_enabled": bool(grid_cfg.quantize_ple_table),
                                "packed_in_checkpoint": False,
                                "storage_tier": "host_ram_ple_offload",
                            }
                        )
                    else:
                        sensitive_gpu_params += numel
                        preserved_bf16_tensors += 1
                        preserved_modules_set.add(_strip_param_leaf_key(k))
                    continue

                # Routed MoE expert tensor -> quantize (or substitute Stage 8 QAD trained weights).
                matched_ov_key, override = _lookup_trained_expert_override(trained_expert_weights, k)
                if matched_ov_key is not None:
                    consumed_overrides.add(matched_ov_key)
                    if callable(override):
                        override = override()

                # Pre-packed staging file shortcut from distributed FSDP2 Stage 8 QAD extraction.
                if isinstance(override, Mapping) and "packed_staging_path" in override:
                    staging_p = Path(override["packed_staging_path"])
                    staged_tensors = safetensors_load_file(str(staging_p))
                    for sk, sv in staged_tensors.items():
                        out_tensors[sk] = sv.contiguous()
                        if sk.endswith(".weight_packed"):
                            mod_prefix = sk[: -len(".weight_packed")]
                            quantized_modules.append(mod_prefix)
                            quantized_tensor_groups += 1
                            routed_expert_params += int(sv.numel()) * _VALUES_PER_INT32
                    del staged_tensors
                    if override.get("unlink_after_read", False):
                        try:
                            staging_p.unlink()
                        except OSError:
                            pass
                    continue

                learned_scales: torch.Tensor | None = None
                if isinstance(override, Mapping) and "weight" in override:
                    w_tensor = override["weight"]
                    learned_scales = override.get("scales")
                elif isinstance(override, torch.Tensor):
                    w_tensor = override
                else:
                    w_tensor = sf.get_tensor(k)

                if w_tensor.ndim == 3 and k.endswith(".gate_up_proj"):
                    # Fused 3D [E, 2*I, H] -> split into per-expert gate_proj + up_proj for vLLM RoutedExperts!
                    base_prefix = k[: -len(".gate_up_proj")]
                    num_e, two_inter, hidden = (
                        int(w_tensor.shape[0]),
                        int(w_tensor.shape[1]),
                        int(w_tensor.shape[2]),
                    )
                    if two_inter % 2 != 0:
                        raise ValueError(f"Expected even dim 1 for fused gate_up_proj {k!r}, got {tuple(w_tensor.shape)}")
                    inter = two_inter // 2
                    gate_s = learned_scales[:, :inter, :] if learned_scales is not None else None
                    up_s = learned_scales[:, inter:, :] if learned_scales is not None else None

                    g_wp, g_ws, g_wz = quantize_expert_tensor_for_vllm(
                        w_tensor[:, :inter, :],
                        group_size=grid_cfg.group_size,
                        symmetric=grid_cfg.symmetric,
                        scales=gate_s,
                        chunk_experts=chunk_experts,
                    )
                    mods_g = _emit_per_expert_vllm_keys(
                        out_tensors=out_tensors,
                        base_prefix=base_prefix,
                        proj_name="gate_proj",
                        weight_packed_3d=g_wp,
                        weight_scale_3d=g_ws,
                        weight_zp_3d=g_wz,
                        orig_out_in=(inter, hidden),
                    )
                    del g_wp, g_ws, g_wz

                    u_wp, u_ws, u_wz = quantize_expert_tensor_for_vllm(
                        w_tensor[:, inter:, :],
                        group_size=grid_cfg.group_size,
                        symmetric=grid_cfg.symmetric,
                        scales=up_s,
                        chunk_experts=chunk_experts,
                    )
                    mods_u = _emit_per_expert_vllm_keys(
                        out_tensors=out_tensors,
                        base_prefix=base_prefix,
                        proj_name="up_proj",
                        weight_packed_3d=u_wp,
                        weight_scale_3d=u_ws,
                        weight_zp_3d=u_wz,
                        orig_out_in=(inter, hidden),
                    )
                    del u_wp, u_ws, u_wz, w_tensor
                    quantized_modules.extend(mods_g)
                    quantized_modules.extend(mods_u)
                    quantized_tensor_groups += 2 * num_e
                    routed_expert_params += num_e * two_inter * hidden

                elif w_tensor.ndim == 3 and k.endswith(".down_proj"):
                    base_prefix = k[: -len(".down_proj")]
                    num_e, hidden, inter = (
                        int(w_tensor.shape[0]),
                        int(w_tensor.shape[1]),
                        int(w_tensor.shape[2]),
                    )
                    d_wp, d_ws, d_wz = quantize_expert_tensor_for_vllm(
                        w_tensor,
                        group_size=grid_cfg.group_size,
                        symmetric=grid_cfg.symmetric,
                        scales=learned_scales,
                        chunk_experts=chunk_experts,
                    )
                    mods_d = _emit_per_expert_vllm_keys(
                        out_tensors=out_tensors,
                        base_prefix=base_prefix,
                        proj_name="down_proj",
                        weight_packed_3d=d_wp,
                        weight_scale_3d=d_ws,
                        weight_zp_3d=d_wz,
                        orig_out_in=(hidden, inter),
                    )
                    del d_wp, d_ws, d_wz, w_tensor
                    quantized_modules.extend(mods_d)
                    quantized_tensor_groups += num_e
                    routed_expert_params += num_e * hidden * inter

                elif w_tensor.ndim == 2 and w_tensor.is_floating_point() and int(w_tensor.shape[-1]) % grid_cfg.group_size == 0:
                    proj_prefix = _strip_param_leaf_key(k)
                    wp, ws, wz = quantize_expert_tensor_for_vllm(
                        w_tensor,
                        group_size=grid_cfg.group_size,
                        symmetric=grid_cfg.symmetric,
                        scales=learned_scales,
                    )
                    out_tensors[f"{proj_prefix}.weight_packed"] = wp
                    out_tensors[f"{proj_prefix}.weight_scale"] = ws
                    if wz is not None:
                        out_tensors[f"{proj_prefix}.weight_zero_point"] = wz
                    out_tensors[f"{proj_prefix}.weight_shape"] = torch.tensor(
                        [int(w_tensor.shape[0]), int(w_tensor.shape[1])], dtype=torch.int64
                    )
                    quantized_modules.append(proj_prefix)
                    quantized_tensor_groups += 1
                    routed_expert_params += int(w_tensor.numel())
                    del w_tensor
                else:
                    # Non-quantizable auxiliary tensor inside experts (e.g. 1D bias) -> keep BF16.
                    t_keep = w_tensor.detach().cpu().contiguous()
                    out_tensors[k] = t_keep
                    sensitive_gpu_params += int(t_keep.numel())
                    preserved_bf16_tensors += 1
                    preserved_modules_set.add(_strip_param_leaf_key(k))

        tmp_shard = out_dir / f".{shard_name}.tmp.{os.getpid()}"
        safetensors_save_file(
            out_tensors,
            str(tmp_shard),
            metadata={
                "format": "pt",
                "quant_method": "compressed-tensors",
                "compression_format": "pack-quantized",
                "bits": str(grid_cfg.bits),
                "group_size": str(grid_cfg.group_size),
                "symmetric": str(grid_cfg.symmetric).lower(),
            },
        )
        os.replace(tmp_shard, dst_shard)
        rewritten_shards.append(shard_name)
        for ok, ov in out_tensors.items():
            new_weight_map[ok] = shard_name
            total_export_bytes += _tensor_nbytes(ov)
        del out_tensors
        gc.collect()

    if trained_expert_weights:
        unconsumed = sorted(set(trained_expert_weights.keys()) - consumed_overrides)
        if unconsumed:
            raise RuntimeError(
                f"Trained QAD expert weight override(s) did not match any base checkpoint key "
                f"({len(unconsumed)} unconsumed): {unconsumed[:6]}"
            )

    # 4. Write model.safetensors.index.json atomically.
    index_payload: dict[str, Any] = {
        "metadata": {
            "total_size": int(total_export_bytes),
            "format": "compressed-tensors-pack-quantized-w4a16",
        },
        "weight_map": dict(sorted(new_weight_map.items())),
    }
    index_out_path = out_dir / "model.safetensors.index.json"
    tmp_index = out_dir / f".model.safetensors.index.json.tmp.{os.getpid()}"
    tmp_index.write_text(json.dumps(index_payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_index, index_out_path)

    # 5. Write config.json with verified vLLM compressed-tensors quantization_config.
    vllm_quant_config = build_vllm_compressed_tensors_quant_config(grid_cfg)
    base_cfg_path = base_dir / "config.json"
    if base_cfg_path.is_file():
        cfg_payload = json.loads(base_cfg_path.read_text(encoding="utf-8"))
    else:
        cfg_payload = {"model_type": "qwen4_moe", "architectures": ["Qwen4MoeForConditionalGeneration"]}
    cfg_payload["quantization_config"] = vllm_quant_config
    cfg_out_path = out_dir / "config.json"
    tmp_cfg = out_dir / f".config.json.tmp.{os.getpid()}"
    tmp_cfg.write_text(json.dumps(cfg_payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_cfg, cfg_out_path)

    # 6. Write quant_manifest.json atomically.
    preserved_sorted = sorted(preserved_modules_set)
    quantized_sorted = sorted(set(quantized_modules))
    footprint = estimate_mixed_precision_footprint(
        routed_expert_params=routed_expert_params,
        sensitive_gpu_params=sensitive_gpu_params,
        ple_params=ple_params,
        group_size=grid_cfg.group_size,
    )
    qwen4_ref_footprint = estimate_mixed_precision_footprint(group_size=grid_cfg.group_size)
    mlx_compatible = bool((not grid_cfg.symmetric) and grid_cfg.bits == 4 and grid_cfg.group_size in ALLOWED_GROUP_SIZES)

    manifest: dict[str, Any] = {
        "schema_version": 1,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "parity_guarantee": "0-ulp_train_to_export",
        "checkpoint_format": "vllm_compressed_tensors_sharded",
        "weights_file": index_out_path.name,
        "index_file": index_out_path.name,
        "config_file": cfg_out_path.name,
        "bits": grid_cfg.bits,
        "group_size": grid_cfg.group_size,
        "symmetric": grid_cfg.symmetric,
        "integer_zero_point": not grid_cfg.symmetric,
        "target_formats": list(target_formats_tuple),
        "packing": {
            "format": "pack-quantized",
            "weight_packed_dtype": "int32",
            "weight_packed_dim": 1,
            "weight_scale_dtype": "bfloat16",
            "weight_zero_point_dtype": "int32" if not grid_cfg.symmetric else None,
            "weight_zero_point_dim": 0 if not grid_cfg.symmetric else None,
            "qweight_layout": "8x_int4_lsb_packed_along_in_features",
            "values_per_word": _VALUES_PER_INT32,
            "dequant_formula": "(q_u4 - zp_u4) * weight_scale" if not grid_cfg.symmetric else "q_s4 * weight_scale",
            "mlx_bias_formula": "-zp_u4 * weight_scale" if not grid_cfg.symmetric else "0",
        },
        "preserved_modules": preserved_sorted,
        "quantized_modules": quantized_sorted,
        "w4_ple_table_metadata": ple_table_metadata,
        "invariants": {
            "preserve_vision_bf16": grid_cfg.preserve_vision_bf16,
            "preserve_router_gate_bf16": grid_cfg.preserve_router_gate_bf16,
            "preserve_deltanet_bf16": grid_cfg.preserve_deltanet_bf16,
            "preserve_attention_bf16": grid_cfg.preserve_attention_bf16,
            "preserve_shared_expert_bf16": grid_cfg.preserve_shared_expert_bf16,
            "preserve_lm_head_bf16": grid_cfg.preserve_lm_head_bf16,
        },
        "mlx_compat": {
            "compatible": mlx_compatible,
            "enabled": "mlx_4bit" in target_formats_tuple,
            "quantization": {
                "bits": grid_cfg.bits,
                "group_size": grid_cfg.group_size,
                "mode": "affine" if not grid_cfg.symmetric else "symmetric",
            },
            "bias_conversion": "biases = -zeros * scales",
            "bf16_preserved_modules": preserved_sorted,
        },
        "vllm_compat": {
            "compatible": True,
            "enabled": "vllm_marlin" in target_formats_tuple,
            "quant_method": "compressed-tensors",
            "format": "pack-quantized",
            "kernel": "marlin_w4a16",
            "bits": grid_cfg.bits,
            "group_size": grid_cfg.group_size,
            "symmetric": grid_cfg.symmetric,
            "quantization_config": vllm_quant_config,
        },
        "sharding": {
            "total_shards": len(shard_to_keys),
            "symlinked_shards": symlinked_shards,
            "rewritten_shards": rewritten_shards,
            "symlinked_support_files": symlinked_support_files,
            "total_export_bytes": int(total_export_bytes),
        },
        "counts": {
            "total_tensors": len(new_weight_map),
            "quantized_tensor_groups": quantized_tensor_groups,
            "preserved_bf16_tensors": preserved_bf16_tensors,
            "quantized_module_count": len(quantized_sorted),
            "preserved_module_count": len(preserved_sorted),
            "ple_table_count": len(ple_table_metadata),
        },
        "footprint_estimate": footprint,
        "qwen4_35b_reference_footprint": qwen4_ref_footprint,
    }

    manifest_path = out_dir / "quant_manifest.json"
    tmp_manifest = out_dir / f".quant_manifest.json.tmp.{os.getpid()}"
    tmp_manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_manifest, manifest_path)

    return {
        "out_dir": str(out_dir),
        "weights_path": str(index_out_path),
        "index_path": str(index_out_path),
        "config_path": str(cfg_out_path),
        "manifest_path": str(manifest_path),
        "manifest": manifest,
    }


# ---------------------------------------------------------------------------
# 6. Trajectory JSONL Loader, FSDP2 + PLE-Offload Runtime & Live CLI
# ---------------------------------------------------------------------------


def _resolve_turn_image_paths(turn: Mapping[str, Any], images_dir: Path | None) -> list[str]:
    """Resolve OSWorld screenshot paths from ``image_paths`` or ``image_sha256s``."""
    raw_paths = turn.get("image_paths")
    if isinstance(raw_paths, list) and raw_paths:
        out: list[str] = []
        for raw_p in raw_paths:
            p = Path(str(raw_p))
            if p.is_absolute() or images_dir is None:
                out.append(str(p))
            else:
                out.append(str(images_dir / p))
        return out
    shas = turn.get("image_sha256s")
    if isinstance(shas, list) and shas:
        base = images_dir if images_dir is not None else Path(".")
        return [str(base / f"{sha}.png") for sha in shas]
    return []


def load_qad_turn_samples_from_jsonl(
    jsonl_path: str | Path,
    *,
    images_dir: str | Path | None = None,
    max_turns: int | None = None,
    processor: Any = None,
    max_seq_len: int = 32768,
) -> list[QADTurnSample]:
    """Load exact-token QAD turns (``prompt_token_ids`` + ``output_token_ids`` + optional screenshots) from JSONL.

    Never re-tokenizes prompt/response strings. When ``processor`` is provided and a turn has
    screenshot images, populates ``extra_model_kwargs`` (``pixel_values``, ``image_grid_thw``,
    ``mm_token_type_ids``) via ``build_exact_token_turn_tensors``; otherwise retains resolved
    ``image_paths`` on each :class:`QADTurnSample` for on-the-fly materialization during Pass 0 / Pass 1.
    """
    path = Path(jsonl_path)
    if not path.is_file():
        raise FileNotFoundError(f"Trajectories JSONL not found: {path}")

    img_dir_path = (
        Path(images_dir).expanduser().resolve()
        if images_dir is not None and str(images_dir).strip()
        else None
    )
    image_cache: dict[str, Any] = {}
    samples: list[QADTurnSample] = []

    with path.open("r", encoding="utf-8") as fh:
        for line_idx, raw_line in enumerate(fh):
            line = raw_line.strip()
            if not line:
                continue
            row = json.loads(line)
            ep_id = str(row.get("episode_id", f"ep_{line_idx}"))
            turns = row.get("turns") if isinstance(row.get("turns"), list) else [row]
            for t_idx, turn in enumerate(turns):
                prompt_ids = turn.get("prompt_token_ids") or turn.get("prompt_ids")
                output_ids = turn.get("output_token_ids") or turn.get("output_ids")
                if not prompt_ids or not output_ids:
                    continue
                if len(prompt_ids) + len(output_ids) > max_seq_len:
                    continue

                turn_image_paths = _resolve_turn_image_paths(turn, img_dir_path)
                extra_kwargs: dict[str, Any] = {}
                attn_mask: torch.Tensor | None = None

                if processor is not None and turn_image_paths:
                    from g1.training.qwen4_moe.fsdp2_runtime import build_exact_token_turn_tensors

                    mm_inputs, _, _ = build_exact_token_turn_tensors(
                        processor=processor,
                        prompt_token_ids=prompt_ids,
                        output_token_ids=output_ids,
                        image_paths=turn_image_paths,
                        device="cpu",
                        image_cache=image_cache,
                        max_seq_len=max_seq_len,
                    )
                    full_ids = mm_inputs.pop("input_ids").squeeze(0)
                    attn_mask = mm_inputs.pop("attention_mask").squeeze(0)
                    extra_kwargs = mm_inputs
                else:
                    full_ids = torch.tensor(list(prompt_ids) + list(output_ids), dtype=torch.long)

                samples.append(
                    QADTurnSample(
                        turn_id=str(turn.get("turn_id", f"{ep_id}_t{t_idx}")),
                        episode_id=ep_id,
                        input_ids=full_ids,
                        response_len=len(output_ids),
                        attention_mask=attn_mask,
                        extra_model_kwargs=extra_kwargs,
                        image_paths=turn_image_paths,
                    )
                )
                if max_turns is not None and len(samples) >= max_turns:
                    return samples
    return samples


def build_qad_dry_run_plan(cfg: Qwen4QADTrainConfig) -> dict[str, Any]:
    """Validate Stage 8 config, canonical Qwen4 layer audit, and footprint without loading weights."""
    cfg.validate()
    grid_cfg = cfg.to_grid_config()
    qad_cfg = cfg.to_qad_config()

    canonical_audit: dict[str, str] = {}
    for mod_name, expected_cls in _CANONICAL_QWEN4_AUDIT_MODULES:
        actual_cls = classify_qwen4_quant_layer(mod_name, grid_cfg)
        if actual_cls != expected_cls:
            raise RuntimeError(
                f"Canonical Qwen4 layer classification drift on {mod_name!r}: "
                f"expected {expected_cls!r}, got {actual_cls!r}"
            )
        canonical_audit[mod_name] = actual_cls

    footprint = estimate_mixed_precision_footprint(group_size=grid_cfg.group_size)
    return {
        "schema_version": 1,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "status": "DRY_RUN_PASS",
        "arm": cfg.arm,
        "distill_loss": cfg.distill_loss,
        "effective_num_steps": cfg.effective_num_steps,
        "config": cfg.to_dict(),
        "grid_config": asdict(grid_cfg),
        "qad_config": asdict(qad_cfg),
        "two_pass_vram_plan": {
            "pass_0": (
                "skipped (ptq_eval: direct streaming vLLM compressed-tensors W4A16 export, < 8 GB RAM)"
                if cfg.arm == "ptq_eval"
                else f"4x A100-80GB FSDP2 + 39 GiB PLE mmap frozen BF16 teacher -> Top-{cfg.topk} TeacherTopKTargets cache ({cfg.teacher_cache_dir or '<memory>'}) -> unload teacher"
            ),
            "pass_1": (
                "direct streaming vLLM compressed-tensors W4A16 export (0 optimizer steps)"
                if cfg.arm == "ptq_eval"
                else (
                    f"4x A100-80GB FSDP2 + 39 GiB PLE mmap 4-bit fake-quantized student "
                    f"({'QA-LoRA r=' + str(cfg.qa_lora_rank) if cfg.qa_lora_rank > 0 else 'direct STE'}, "
                    f"learnable_scales={cfg.learnable_scales}, integer_zero_point={cfg.integer_zero_point}) "
                    f"via {cfg.distill_loss} for {cfg.effective_num_steps} steps"
                )
            ),
            "export": {
                "export_dir": cfg.export_dir or "<unspecified>",
                "checkpoint_format": "vllm_compressed_tensors_sharded",
                "target_formats": list(cfg.target_formats),
                "parity_guarantee": "0-ulp_train_to_export",
                "vllm_quantization_config": build_vllm_compressed_tensors_quant_config(grid_cfg),
            },
        },
        "canonical_layer_audit": canonical_audit,
        "footprint_estimate": footprint,
    }


_QAD_QUANT_PARAM_KEY_RE = re.compile(r"^(.*)\.quant_params\.([^.]+)\.weight$")


def _canonical_qad_safetensor_key(param_name: str) -> str:
    """Map a raw or ``FakeQuantW4A16MoEExperts`` parameter name back to its base safetensor key."""
    m = _QAD_QUANT_PARAM_KEY_RE.match(param_name)
    if m is not None:
        return f"{m.group(1)}.{m.group(2)}"
    return param_name


def _init_qad_adapter_and_scale_params_post_load(model: nn.Module, *, seed: int = 42) -> dict[str, int]:
    """Re-initialize ``FakeQuantW4A16`` learnable scales from loaded weights and QA-LoRA A/B deterministically."""
    from g1.training.qwen4_moe.fsdp2_runtime import (
        _copy_full_tensor_into_target,
        _is_dtensor,
        _resolve_parent_module_and_attr,
    )

    scales_inited = 0
    lora_inited = 0

    for mod in model.modules():
        if isinstance(mod, FakeQuantW4A16Tensor3D):
            mod.reinit_scales_from_weight()
            if mod.scales is not None:
                scales_inited += 1
        elif isinstance(mod, FakeQuantW4A16Linear) and mod.scales is not None:
            w_local = getattr(mod.weight, "_local_tensor", mod.weight)
            s_local = getattr(mod.scales, "_local_tensor", mod.scales)
            if w_local.numel() > 0 and s_local.numel() > 0:
                with torch.no_grad():
                    _, init_s, _ = pack_w4a16_affine(
                        w_local.detach(),
                        group_size=mod.group_size,
                        symmetric=mod.symmetric,
                        integer_zero_point=mod.integer_zero_point,
                        scale_dtype=mod.scale_dtype,
                    )
                    s_local.copy_(init_s.to(device=s_local.device, dtype=s_local.dtype))
                scales_inited += 1

    for name, param in sorted(model.named_parameters(), key=lambda kv: kv[0]):
        if not (name.endswith(".lora_A") or name.endswith(".lora_B")):
            continue
        parent_mod, attr_name = _resolve_parent_module_and_attr(model, name)
        if name.endswith(".lora_B"):
            with torch.no_grad():
                dst = param._local_tensor if _is_dtensor(param) else param
                dst.zero_()
            lora_inited += 1
        else:
            param_seed = (
                int(seed)
                + int.from_bytes(hashlib.sha256(name.encode("utf-8")).digest()[:8], "little")
            ) % (2**63 - 1)
            gen = torch.Generator(device="cpu")
            gen.manual_seed(param_seed)
            tmp = torch.empty(tuple(param.shape), dtype=torch.float32, device="cpu")
            fan_in = int(tmp.shape[-1])
            gain = nn.init.calculate_gain("leaky_relu", math.sqrt(5))
            bound = math.sqrt(3.0) * gain / math.sqrt(max(1, fan_in))
            tmp.uniform_(-bound, bound, generator=gen)
            _copy_full_tensor_into_target(param, tmp, parent_mod, attr_name)
            del tmp
            lora_inited += 1

    return {"scales_inited": scales_inited, "lora_inited": lora_inited}


def _stream_safetensors_into_qad_fsdp2(
    model: nn.Module,
    model_path: str | Path,
    *,
    ple_cache_path: str | Path | None = None,
    device: torch.device,
    rank: int,
    world_size: int,
) -> dict[str, Any]:
    """Stream safetensors directly into FSDP2 shards (supporting ``FakeQuantW4A16MoEExperts``) + 39 GiB PLE mmap."""
    from g1.training.qwen4_moe.fsdp2_runtime import (
        _PLE_SHARD_KEY_RE,
        _copy_full_tensor_into_target,
        _discover_checkpoint_weight_map,
        _is_dtensor,
        _resolve_parent_module_and_attr,
        _stream_and_mmap_ple_table,
    )
    from g1.training.qwen4_moe.lora_targets import is_ple_cpu_offload_param

    model_dir = Path(model_path).expanduser().resolve()
    weight_map = _discover_checkpoint_weight_map(model_dir)
    default_ple_cache = (
        Path(ple_cache_path).expanduser()
        if ple_cache_path is not None and str(ple_cache_path).strip()
        else (model_dir.parent / "ple-cache-bf16.bin")
    )

    param_map: dict[str, tuple[nn.Module, str, str, nn.Parameter]] = {}
    ple_param_keys: list[str] = []
    for full_name, param in model.named_parameters():
        if full_name.endswith((".scales", ".lora_A", ".lora_B")):
            continue
        canon = _canonical_qad_safetensor_key(full_name)
        parent_mod, attr_name = _resolve_parent_module_and_attr(model, full_name)
        param_map[canon] = (parent_mod, attr_name, full_name, param)
        if is_ple_cpu_offload_param(full_name):
            ple_param_keys.append(canon)

    buffer_map: dict[str, tuple[nn.Module, str, str, torch.Tensor]] = {}
    for full_name, buf in model.named_buffers():
        if buf is None:
            continue
        canon = _canonical_qad_safetensor_key(full_name)
        parent_mod, attr_name = _resolve_parent_module_and_attr(model, full_name)
        buffer_map[canon] = (parent_mod, attr_name, full_name, buf)

    sharded_ple_groups: dict[str, list[tuple[int, str, str]]] = {}
    ple_handled_ckpt_keys: set[str] = set()
    for ckpt_key, shard_file in weight_map.items():
        m = _PLE_SHARD_KEY_RE.match(ckpt_key)
        if m is not None:
            base_key = f"{m.group(1)}.weight"
            shard_idx = int(m.group(2))
            if base_key in param_map and base_key in ple_param_keys:
                sharded_ple_groups.setdefault(base_key, []).append((shard_idx, ckpt_key, shard_file))
                ple_handled_ckpt_keys.add(ckpt_key)

    loaded_param_keys: set[str] = set()
    loaded_buffer_keys: set[str] = set()
    ple_loaded_keys: list[str] = []

    for ple_idx, ple_canon in enumerate(ple_param_keys):
        parent_mod, attr_name, _, param = param_map[ple_canon]
        cache_p = (
            default_ple_cache
            if len(ple_param_keys) == 1
            else default_ple_cache.with_name(f"{default_ple_cache.stem}-{ple_idx}{default_ple_cache.suffix}")
        )
        if ple_canon in sharded_ple_groups:
            shards = sorted(sharded_ple_groups[ple_canon], key=lambda item: item[0])
            shard_entries = [(ck, sf) for _, ck, sf in shards]
        elif ple_canon in weight_map:
            shard_entries = [(ple_canon, weight_map[ple_canon])]
            ple_handled_ckpt_keys.add(ple_canon)
        else:
            continue
        _stream_and_mmap_ple_table(
            shard_entries=shard_entries,
            parent_mod=parent_mod,
            attr_name=attr_name,
            target_param=param,
            cache_path=cache_p,
            rank=rank,
        )
        loaded_param_keys.add(ple_canon)
        ple_loaded_keys.append(ple_canon)

    keys_by_file: dict[str, list[str]] = {}
    for ckpt_key, shard_file in weight_map.items():
        if ckpt_key in ple_handled_ckpt_keys:
            continue
        keys_by_file.setdefault(shard_file, []).append(ckpt_key)

    for shard_file in sorted(keys_by_file):
        with safe_open(shard_file, framework="pt", device="cpu") as sf:
            for ckpt_key in keys_by_file[shard_file]:
                if ckpt_key in param_map:
                    parent_mod, attr_name, _, param = param_map[ckpt_key]
                    full_t = sf.get_tensor(ckpt_key)
                    _copy_full_tensor_into_target(
                        param,
                        full_t,
                        parent_mod,
                        attr_name,
                        is_buffer=False,
                        fallback_device=device,
                    )
                    del full_t
                    loaded_param_keys.add(ckpt_key)
                elif ckpt_key in buffer_map:
                    parent_mod, attr_name, _, buf = buffer_map[ckpt_key]
                    full_t = sf.get_tensor(ckpt_key)
                    _copy_full_tensor_into_target(
                        buf,
                        full_t,
                        parent_mod,
                        attr_name,
                        is_buffer=True,
                        fallback_device=device,
                    )
                    del full_t
                    loaded_buffer_keys.add(ckpt_key)

    if "lm_head.weight" in param_map and "lm_head.weight" not in loaded_param_keys:
        embed_candidates = [k for k in loaded_param_keys if k.endswith("embed_tokens.weight")]
        if embed_candidates:
            lm_parent, lm_attr, _, lm_param = param_map["lm_head.weight"]
            emb_parent, emb_attr, _, _ = param_map[embed_candidates[0]]
            emb_param = emb_parent._parameters[emb_attr]
            if emb_param is not None and tuple(emb_param.shape) == tuple(lm_param.shape):
                if _is_dtensor(lm_param) and _is_dtensor(emb_param):
                    with torch.no_grad():
                        lm_param._local_tensor.copy_(emb_param._local_tensor.to(dtype=lm_param._local_tensor.dtype))
                elif not _is_dtensor(lm_param) and not _is_dtensor(emb_param):
                    _copy_full_tensor_into_target(
                        lm_param,
                        emb_param.detach().cpu(),
                        lm_parent,
                        lm_attr,
                        fallback_device=device,
                    )
                loaded_param_keys.add("lm_head.weight")

    return {
        "loaded_param_count": len(loaded_param_keys),
        "loaded_buffer_keys": sorted(loaded_buffer_keys),
        "ple_loaded_keys": ple_loaded_keys,
        "missing_param_keys": sorted(set(param_map.keys()) - loaded_param_keys),
    }


def load_qwen4_qad_fsdp2_model(
    model_path: str | Path,
    *,
    grid_cfg: MixedPrecisionGridConfig | None = None,
    wrap_fake_quant: bool = False,
    qa_lora_rank: int = 16,
    qa_lora_alpha: float | None = None,
    learnable_scales: bool = True,
    freeze_base_weight: bool = True,
    adapter_path: str = "",
    enable_grad_ckpt: bool = True,
    ple_cache_path: str | Path | None = None,
    host_ram_gb: float = 256.0,
    attn_implementation: str = "sdpa",
    experts_implementation: str = "auto",
    local_files_only: bool = True,
    seed: int = 42,
    device: torch.device | str | None = None,
) -> tuple[nn.Module, dict[str, Any] | None]:
    """Zero-OOM 4x A100-80GB FSDP2 + 39 GiB PLE mmap loader for Stage 8 QAD teacher and 4-bit student."""
    from transformers import AutoConfig, AutoModelForImageTextToText

    from g1.training.qwen4_moe.fsdp2_runtime import (
        _materialize_non_ple_to_empty,
        _recompute_unloaded_buffers,
        apply_qwen4_fsdp2,
        load_qwen4_fsdp2_model,
        verify_ple_cpu_offload,
    )

    dist_active = bool(dist.is_available() and dist.is_initialized())
    rank = dist.get_rank() if dist_active else int(os.environ.get("RANK", "0"))
    world_size = dist.get_world_size() if dist_active else int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    target_device = (
        torch.device(device)
        if device is not None
        else torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    )

    # Pass-0 teacher with a LoRA RL Champion adapter: reuse the proven PEFT+FSDP2 loader directly!
    if adapter_path and not wrap_fake_quant:
        adapter_cfg_p = Path(adapter_path) / "adapter_config.json"
        adapter_cfg = json.loads(adapter_cfg_p.read_text(encoding="utf-8")) if adapter_cfg_p.is_file() else {}
        lora_r = int(adapter_cfg.get("r", 32))
        lora_alpha = int(adapter_cfg.get("lora_alpha", 64))
        has_target_params = bool(adapter_cfg.get("target_parameters"))
        profile = "all_linear_moe" if has_target_params else "shared_backbone"
        teacher_peft = load_qwen4_fsdp2_model(
            model_path=model_path,
            lora_profile=profile,
            lora_r=lora_r,
            lora_alpha=lora_alpha,
            init_adapter=adapter_path,
            mp_dtype=torch.bfloat16,
            attn_implementation=attn_implementation,
            experts_implementation=experts_implementation,
            reshard_after_forward=True,
            enable_grad_ckpt=False,
            ple_cache_path=ple_cache_path,
            host_ram_gb=host_ram_gb,
            local_files_only=local_files_only,
            device=target_device,
        )
        for p in teacher_peft.parameters():
            p.requires_grad_(False)
        teacher_peft.eval()
        return teacher_peft, None

    cfg = AutoConfig.from_pretrained(
        str(model_path),
        trust_remote_code=True,
        local_files_only=local_files_only,
    )
    if hasattr(cfg, "use_cache"):
        cfg.use_cache = False
    text_cfg = getattr(cfg, "text_config", None)
    if text_cfg is not None and hasattr(text_cfg, "use_cache"):
        text_cfg.use_cache = False

    resolved_experts_impl = experts_implementation
    if resolved_experts_impl == "auto":
        if (
            target_device.type == "cuda"
            and torch.cuda.is_available()
            and torch.cuda.get_device_capability(target_device) >= (8, 0)
            and (hasattr(torch.nn.functional, "grouped_mm") or hasattr(torch, "_grouped_mm"))
        ):
            resolved_experts_impl = "grouped_mm"
        else:
            resolved_experts_impl = "eager"

    prev_default_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.bfloat16)
        with torch.device("meta"):
            from_cfg_kwargs: dict[str, Any] = {
                "trust_remote_code": True,
                "attn_implementation": attn_implementation,
                "dtype": torch.bfloat16,
            }
            if resolved_experts_impl and resolved_experts_impl != "eager":
                from_cfg_kwargs["experts_implementation"] = resolved_experts_impl
            try:
                model = AutoModelForImageTextToText.from_config(cfg, **from_cfg_kwargs)
            except TypeError:
                from_cfg_kwargs.pop("experts_implementation", None)
                try:
                    model = AutoModelForImageTextToText.from_config(cfg, **from_cfg_kwargs)
                except TypeError:
                    from_cfg_kwargs.pop("dtype", None)
                    model = AutoModelForImageTextToText.from_config(cfg, **from_cfg_kwargs)
    finally:
        torch.set_default_dtype(prev_default_dtype)

    if getattr(model, "config", None) is not None and hasattr(model.config, "use_cache"):
        model.config.use_cache = False

    quant_audit: dict[str, Any] | None = None
    if wrap_fake_quant:
        if grid_cfg is None:
            raise ValueError("grid_cfg is required when wrap_fake_quant=True")
        quant_audit = apply_mixed_precision_fake_quant(
            model,
            grid_cfg,
            qa_lora_rank=qa_lora_rank,
            qa_lora_alpha=qa_lora_alpha,
            learnable_scales=learnable_scales,
            freeze_base_weight=freeze_base_weight,
            freeze_preserved=True,
        )
    else:
        for p in model.parameters():
            p.requires_grad_(False)

    model = apply_qwen4_fsdp2(
        model,
        mp_dtype=torch.bfloat16,
        reshard_after_forward=True,
        enable_grad_ckpt=bool(enable_grad_ckpt and wrap_fake_quant),
    )

    _materialize_non_ple_to_empty(model, target_device)
    load_report = _stream_safetensors_into_qad_fsdp2(
        model,
        model_path,
        ple_cache_path=ple_cache_path,
        device=target_device,
        rank=rank,
        world_size=world_size,
    )
    if wrap_fake_quant:
        _init_qad_adapter_and_scale_params_post_load(model, seed=seed)

    _recompute_unloaded_buffers(
        model,
        cfg,
        target_device,
        loaded_buffer_keys=set(load_report.get("loaded_buffer_keys") or []),
    )

    verify_ple_cpu_offload(
        model,
        host_ram_gb=host_ram_gb,
        world_size=world_size,
        strict=True,
        shared_mmap=True,
    )
    return model, quant_audit


def extract_trained_qad_experts_streaming(
    student_model: nn.Module,
    staging_dir: str | Path,
    *,
    grid_cfg: MixedPrecisionGridConfig,
    rank: int = 0,
    chunk_experts: int = 32,
) -> dict[str, dict[str, Any]]:
    """Collectively unwrap trained FSDP2 W4A16 routed experts one tensor at a time into compact staging files.

    All ranks participate in identical sorted key order so FSDP2 all-gathers never deadlock.
    Only ``rank == 0`` folds QA-LoRA deltas, packs vLLM ``compressed-tensors`` W4A16 tensors,
    and writes per-tensor staging safetensors (< 3 GB peak host RAM across all 40 layers).
    """
    from g1.training.qwen4_moe.fsdp2_runtime import _unwrap_tensor_to_cpu

    stage_path = Path(staging_dir)
    if rank == 0:
        stage_path.mkdir(parents=True, exist_ok=True)

    overrides: dict[str, dict[str, Any]] = {}
    stage_idx = 0

    with torch.no_grad():
        for mod_name, mod in sorted(student_model.named_modules(), key=lambda kv: kv[0]):
            if isinstance(mod, FakeQuantW4A16MoEExperts):
                for pname in sorted(mod.quant_param_names):
                    qparam: FakeQuantW4A16Tensor3D = mod.quant_params[pname]
                    w_full = _unwrap_tensor_to_cpu(qparam.weight)
                    s_full = _unwrap_tensor_to_cpu(qparam.scales) if qparam.scales is not None else None
                    la_full = _unwrap_tensor_to_cpu(qparam.lora_A) if qparam.lora_A is not None else None
                    lb_full = _unwrap_tensor_to_cpu(qparam.lora_B) if qparam.lora_B is not None else None

                    if rank == 0:
                        if la_full is not None and lb_full is not None and qparam.lora_rank > 0:
                            delta_grp = (torch.bmm(lb_full.float(), la_full.float()) * qparam.lora_scaling).to(w_full.dtype)
                            delta_w = (
                                delta_grp.unsqueeze(-1)
                                .expand(qparam.num_experts, qparam.out_features, qparam.num_groups, qparam.group_size)
                                .reshape(qparam.num_experts, qparam.out_features, qparam.in_features)
                            )
                            eff_w = (w_full + delta_w).contiguous()
                            del delta_grp, delta_w
                        else:
                            eff_w = w_full

                        out_tensors: dict[str, torch.Tensor] = {}
                        canonical_key = f"{mod_name}.{pname}"
                        if pname == "gate_up_proj" and eff_w.ndim == 3:
                            inter = int(eff_w.shape[1]) // 2
                            hidden = int(eff_w.shape[2])
                            g_wp, g_ws, g_wz = quantize_expert_tensor_for_vllm(
                                eff_w[:, :inter, :],
                                group_size=grid_cfg.group_size,
                                symmetric=grid_cfg.symmetric,
                                scales=s_full[:, :inter, :] if s_full is not None else None,
                                chunk_experts=chunk_experts,
                            )
                            _emit_per_expert_vllm_keys(
                                out_tensors=out_tensors,
                                base_prefix=mod_name,
                                proj_name="gate_proj",
                                weight_packed_3d=g_wp,
                                weight_scale_3d=g_ws,
                                weight_zp_3d=g_wz,
                                orig_out_in=(inter, hidden),
                            )
                            del g_wp, g_ws, g_wz
                            u_wp, u_ws, u_wz = quantize_expert_tensor_for_vllm(
                                eff_w[:, inter:, :],
                                group_size=grid_cfg.group_size,
                                symmetric=grid_cfg.symmetric,
                                scales=s_full[:, inter:, :] if s_full is not None else None,
                                chunk_experts=chunk_experts,
                            )
                            _emit_per_expert_vllm_keys(
                                out_tensors=out_tensors,
                                base_prefix=mod_name,
                                proj_name="up_proj",
                                weight_packed_3d=u_wp,
                                weight_scale_3d=u_ws,
                                weight_zp_3d=u_wz,
                                orig_out_in=(inter, hidden),
                            )
                            del u_wp, u_ws, u_wz
                        elif pname == "down_proj" and eff_w.ndim == 3:
                            hidden, inter = int(eff_w.shape[1]), int(eff_w.shape[2])
                            d_wp, d_ws, d_wz = quantize_expert_tensor_for_vllm(
                                eff_w,
                                group_size=grid_cfg.group_size,
                                symmetric=grid_cfg.symmetric,
                                scales=s_full,
                                chunk_experts=chunk_experts,
                            )
                            _emit_per_expert_vllm_keys(
                                out_tensors=out_tensors,
                                base_prefix=mod_name,
                                proj_name="down_proj",
                                weight_packed_3d=d_wp,
                                weight_scale_3d=d_ws,
                                weight_zp_3d=d_wz,
                                orig_out_in=(hidden, inter),
                            )
                            del d_wp, d_ws, d_wz

                        if out_tensors:
                            sf_path = stage_path / f"trained_expert_{stage_idx:04d}.safetensors"
                            safetensors_save_file(out_tensors, str(sf_path))
                            overrides[canonical_key] = {
                                "packed_staging_path": sf_path,
                                "unlink_after_read": True,
                            }
                            stage_idx += 1
                        del out_tensors, eff_w
                    del w_full, s_full, la_full, lb_full

            elif isinstance(mod, FakeQuantW4A16Linear):
                w_full = _unwrap_tensor_to_cpu(mod.weight)
                s_full = _unwrap_tensor_to_cpu(mod.scales) if mod.scales is not None else None
                la_full = _unwrap_tensor_to_cpu(mod.lora_A) if mod.lora_A is not None else None
                lb_full = _unwrap_tensor_to_cpu(mod.lora_B) if mod.lora_B is not None else None
                if rank == 0:
                    if la_full is not None and lb_full is not None and mod.lora_rank > 0:
                        delta_grp = ((lb_full.float() @ la_full.float()) * mod.lora_scaling).to(w_full.dtype)
                        delta_w = (
                            delta_grp.unsqueeze(-1)
                            .expand(mod.out_features, mod.num_groups, mod.group_size)
                            .reshape(mod.out_features, mod.in_features)
                        )
                        eff_w = (w_full + delta_w).contiguous()
                    else:
                        eff_w = w_full
                    wp, ws, wz = quantize_expert_tensor_for_vllm(
                        eff_w,
                        group_size=grid_cfg.group_size,
                        symmetric=grid_cfg.symmetric,
                        scales=s_full,
                    )
                    out_tensors = {
                        f"{mod_name}.weight_packed": wp,
                        f"{mod_name}.weight_scale": ws,
                        f"{mod_name}.weight_shape": torch.tensor(
                            [int(eff_w.shape[0]), int(eff_w.shape[1])], dtype=torch.int64
                        ),
                    }
                    if wz is not None:
                        out_tensors[f"{mod_name}.weight_zero_point"] = wz
                    sf_path = stage_path / f"trained_expert_{stage_idx:04d}.safetensors"
                    safetensors_save_file(out_tensors, str(sf_path))
                    overrides[f"{mod_name}.weight"] = {
                        "packed_staging_path": sf_path,
                        "unlink_after_read": True,
                    }
                    stage_idx += 1
                del w_full, s_full, la_full, lb_full

    if dist.is_available() and dist.is_initialized():
        dist.barrier()
    return overrides


def run_qad_pipeline(cfg: Qwen4QADTrainConfig, *, dry_run: bool = False) -> dict[str, Any]:
    """Run Stage 8 QAD dry-run or full 4x A100-80GB FSDP2 + PLE-mmap Pass-0 -> Pass-1 -> vLLM W4A16 export."""
    cfg.validate()
    if dry_run:
        summary = build_qad_dry_run_plan(cfg)
        if cfg.out_summary:
            out_p = Path(cfg.out_summary)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        return summary

    if not cfg.model_path.strip():
        raise ValueError("model_path is required for live Stage 8 QAD execution")
    if not cfg.export_dir.strip():
        raise ValueError("export_dir is required for live Stage 8 QAD execution")

    torch.manual_seed(cfg.seed)
    grid_cfg = cfg.to_grid_config()
    qad_cfg = cfg.to_qad_config()

    # Initialize distributed group cleanly when launched via `torchrun` (`WORLD_SIZE > 1`).
    world_size_env = int(os.environ.get("WORLD_SIZE", "1"))
    created_pg = False
    if world_size_env > 1 and dist.is_available() and not dist.is_initialized():
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            dist.init_process_group(backend="nccl")
        else:
            dist.init_process_group(backend="gloo")
        created_pg = True

    dist_active = bool(dist.is_available() and dist.is_initialized())
    rank = dist.get_rank() if dist_active else 0
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")

    try:
        # Fast-path ARM=ptq_eval (0 training steps): direct streaming vLLM compressed-tensors W4A16 export (< 8 GB RAM)!
        if cfg.arm == "ptq_eval" or cfg.effective_num_steps == 0:
            export_receipt: dict[str, Any] = {}
            if rank == 0:
                export_receipt = export_streaming_vllm_w4a16_checkpoint(
                    cfg.model_path,
                    cfg.export_dir,
                    grid_cfg,
                    target_formats=cfg.target_formats,
                )
            if dist_active:
                dist.barrier()

            summary: dict[str, Any] = {
                "schema_version": 1,
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "status": "PASS",
                "config": cfg.to_dict(),
                "training": {
                    "arm": cfg.arm,
                    "distill_loss": cfg.distill_loss,
                    "steps_completed": 0,
                    "mode": "direct_streaming_vllm_w4a16_ptq",
                },
                "export": {
                    "out_dir": export_receipt.get("out_dir", str(Path(cfg.export_dir).resolve())),
                    "weights_path": export_receipt.get("weights_path", ""),
                    "index_path": export_receipt.get("index_path", ""),
                    "config_path": export_receipt.get("config_path", ""),
                    "manifest_path": export_receipt.get("manifest_path", ""),
                    "counts": export_receipt.get("manifest", {}).get("counts", {}),
                },
            }
            if rank == 0 and cfg.out_summary:
                out_p = Path(cfg.out_summary)
                out_p.parent.mkdir(parents=True, exist_ok=True)
                out_p.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
            return summary

        # Training arms (`static_qad`, `on_policy_qad`): load exact-token (+ optional multimodal) turns.
        if not cfg.trajectories_jsonl.strip():
            raise ValueError(f"arm={cfg.arm!r} requires non-empty trajectories_jsonl")
        samples = load_qad_turn_samples_from_jsonl(
            cfg.trajectories_jsonl,
            images_dir=cfg.images_dir or None,
            max_turns=cfg.max_turns,
            max_seq_len=cfg.max_seq_len,
        )
        if not samples:
            raise ValueError(f"No valid QAD turns loaded from {cfg.trajectories_jsonl}")

        processor: Any = None
        if any(s.image_paths for s in samples):
            from transformers import AutoProcessor

            processor = AutoProcessor.from_pretrained(
                cfg.model_path,
                trust_remote_code=True,
                local_files_only=True,
            )
        image_cache: dict[str, Any] = {}

        cache_file: Path | None = (
            Path(cfg.teacher_cache_dir) / "teacher_topk_cache.pt"
            if cfg.teacher_cache_dir.strip()
            else None
        )

        # Pass 0: Frozen BF16 teacher on 4x A100-80GB FSDP2 + 39 GiB PLE mmap -> Top-64 targets -> TEAR DOWN!
        cached_targets: list[TeacherTopKTargets]
        if cache_file is not None and cache_file.is_file():
            cached_targets = load_teacher_topk_cache(cache_file)
        else:
            teacher_path = cfg.teacher_model_path.strip() or cfg.model_path
            teacher, _ = load_qwen4_qad_fsdp2_model(
                teacher_path,
                wrap_fake_quant=False,
                adapter_path=cfg.teacher_adapter,
                enable_grad_ckpt=False,
                ple_cache_path=cfg.ple_cache_path or None,
                host_ram_gb=cfg.host_ram_gb,
                attn_implementation=cfg.attn_implementation,
                experts_implementation=cfg.experts_implementation,
                seed=cfg.seed,
                device=device,
            )
            cached_targets = cache_teacher_topk_targets(
                teacher,
                samples,
                qad_cfg,
                device=device,
                cache_path=cache_file,
                processor=processor,
                image_cache=image_cache,
                max_seq_len=cfg.max_seq_len,
                rank=rank,
            )
            del teacher
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if dist_active:
                dist.barrier()

        # Pass 1: 4-bit fake-quantized FSDP2 student + 39 GiB PLE mmap -> QAD distillation -> streaming vLLM export!
        student, quant_audit = load_qwen4_qad_fsdp2_model(
            cfg.model_path,
            grid_cfg=grid_cfg,
            wrap_fake_quant=True,
            qa_lora_rank=cfg.qa_lora_rank,
            qa_lora_alpha=cfg.qa_lora_alpha,
            learnable_scales=cfg.learnable_scales,
            freeze_base_weight=cfg.freeze_base_weight,
            enable_grad_ckpt=cfg.enable_grad_ckpt,
            ple_cache_path=cfg.ple_cache_path or None,
            host_ram_gb=cfg.host_ram_gb,
            attn_implementation=cfg.attn_implementation,
            experts_implementation=cfg.experts_implementation,
            seed=cfg.seed,
            device=device,
        )
        train_summary = run_qad_distillation_steps(
            student,
            samples,
            cfg,
            teacher_targets=cached_targets,
            device=device,
            processor=processor,
            image_cache=image_cache,
        )

        # Collectively extract trained experts into compact staging files, then free student before streaming export.
        staging_dir = Path(cfg.export_dir).expanduser().resolve() / f".qad_trained_experts_tmp_{os.getpid()}"
        trained_overrides = extract_trained_qad_experts_streaming(
            student,
            staging_dir,
            grid_cfg=grid_cfg,
            rank=rank,
        )
        del student
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        export_receipt = {}
        if rank == 0:
            try:
                export_receipt = export_streaming_vllm_w4a16_checkpoint(
                    cfg.model_path,
                    cfg.export_dir,
                    grid_cfg,
                    trained_expert_weights=trained_overrides,
                    target_formats=cfg.target_formats,
                )
            finally:
                if staging_dir.exists():
                    shutil.rmtree(staging_dir, ignore_errors=True)
        if dist_active:
            dist.barrier()

        summary = {
            "schema_version": 1,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "status": "PASS",
            "config": cfg.to_dict(),
            "quant_audit": quant_audit,
            "training": train_summary,
            "export": {
                "out_dir": export_receipt.get("out_dir", str(Path(cfg.export_dir).resolve())),
                "weights_path": export_receipt.get("weights_path", ""),
                "index_path": export_receipt.get("index_path", ""),
                "config_path": export_receipt.get("config_path", ""),
                "manifest_path": export_receipt.get("manifest_path", ""),
                "counts": export_receipt.get("manifest", {}).get("counts", {}),
            },
        }
        if rank == 0 and cfg.out_summary:
            out_p = Path(cfg.out_summary)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        return summary
    finally:
        if created_pg and dist.is_initialized():
            dist.destroy_process_group()


def build_qad_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Stage 8 Mixed-Precision 4-Bit On-Policy QAD Trainer & Native vLLM W4A16 Exporter"
    )
    parser.add_argument("--arm", default="on_policy_qad", choices=sorted(VALID_QAD_ARMS))
    parser.add_argument("--distill-loss", default="reverse_kl", choices=sorted(VALID_QAD_LOSSES))
    parser.add_argument("--group-size", type=int, default=64, choices=sorted(ALLOWED_GROUP_SIZES))
    parser.add_argument("--no-integer-zero-point", action="store_true")
    parser.add_argument("--export-dir", default="")
    parser.add_argument("--model-path", default="")
    parser.add_argument("--teacher-model-path", default="")
    parser.add_argument("--teacher-adapter", default="")
    parser.add_argument("--trajectories-jsonl", default="")
    parser.add_argument("--images-dir", default="")
    parser.add_argument("--ple-cache-path", default="")
    parser.add_argument("--teacher-cache-dir", default="")
    parser.add_argument("--out-summary", default="")
    parser.add_argument("--qa-lora-rank", type=int, default=16)
    parser.add_argument("--qa-lora-alpha", type=float, default=None)
    parser.add_argument("--no-learnable-scales", action="store_true")
    parser.add_argument("--unfreeze-base-weight", action="store_true")
    parser.add_argument("--topk", type=int, default=64)
    parser.add_argument("--tau", type=float, default=1.0)
    parser.add_argument("--rkl-weight", type=float, default=0.7)
    parser.add_argument("--think-end-token-id", type=int, default=248069)
    parser.add_argument("--num-steps", type=int, default=None)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--scale-lr", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--adam-beta1", type=float, default=0.9)
    parser.add_argument("--adam-beta2", type=float, default=0.98)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--grad-accum-steps", type=int, default=1)
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--min-lr-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--target-formats", nargs="+", default=["vllm_marlin", "mlx_4bit"])
    parser.add_argument("--host-ram-gb", type=float, default=256.0)
    parser.add_argument("--max-seq-len", type=int, default=32768)
    parser.add_argument("--max-turns", type=int, default=None)
    parser.add_argument("--batch-turns-per-rank", type=int, default=None)
    parser.add_argument("--no-grad-ckpt", action="store_true")
    parser.add_argument("--attn-implementation", default="sdpa")
    parser.add_argument("--experts-implementation", default="auto")
    parser.add_argument("--no-ple-cpu-offload", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def qad_config_from_args(args: argparse.Namespace) -> Qwen4QADTrainConfig:
    default_steps = 0 if args.arm == "ptq_eval" else 100
    num_steps = default_steps if args.num_steps is None else int(args.num_steps)
    return Qwen4QADTrainConfig(
        arm=args.arm,
        distill_loss=args.distill_loss,
        group_size=int(args.group_size),
        integer_zero_point=not bool(getattr(args, "no_integer_zero_point", False)),
        export_dir=args.export_dir,
        model_path=args.model_path,
        teacher_model_path=args.teacher_model_path,
        teacher_adapter=getattr(args, "teacher_adapter", ""),
        trajectories_jsonl=args.trajectories_jsonl,
        images_dir=getattr(args, "images_dir", ""),
        ple_cache_path=getattr(args, "ple_cache_path", ""),
        teacher_cache_dir=args.teacher_cache_dir,
        out_summary=args.out_summary,
        qa_lora_rank=int(args.qa_lora_rank),
        qa_lora_alpha=args.qa_lora_alpha,
        learnable_scales=not bool(args.no_learnable_scales),
        freeze_base_weight=not bool(args.unfreeze_base_weight),
        topk=int(args.topk),
        tau=float(args.tau),
        rkl_weight=float(args.rkl_weight),
        think_end_token_id=int(args.think_end_token_id),
        num_steps=num_steps,
        lr=float(args.lr),
        scale_lr=args.scale_lr,
        weight_decay=float(args.weight_decay),
        adam_beta1=float(args.adam_beta1),
        adam_beta2=float(args.adam_beta2),
        max_grad_norm=float(args.max_grad_norm),
        grad_accum_steps=int(args.grad_accum_steps),
        batch_turns_per_rank=getattr(args, "batch_turns_per_rank", None),
        warmup_ratio=float(args.warmup_ratio),
        min_lr_ratio=float(args.min_lr_ratio),
        seed=int(args.seed),
        target_formats=tuple(args.target_formats),
        host_ram_gb=float(args.host_ram_gb),
        max_seq_len=int(getattr(args, "max_seq_len", 32768)),
        max_turns=getattr(args, "max_turns", None),
        enable_grad_ckpt=not bool(getattr(args, "no_grad_ckpt", False)),
        attn_implementation=str(getattr(args, "attn_implementation", "sdpa")),
        experts_implementation=str(getattr(args, "experts_implementation", "auto")),
        ple_cpu_offload=not bool(args.no_ple_cpu_offload),
    )


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    parser = build_qad_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    cfg = qad_config_from_args(args)
    summary = run_qad_pipeline(cfg, dry_run=bool(args.dry_run))
    if int(os.environ.get("RANK", "0")) == 0:
        print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    main()


__all__ = [
    "VALID_TARGET_FORMATS",
    "Qwen4QADTrainConfig",
    "FakeQuantW4A16Tensor3D",
    "FakeQuantW4A16MoEExperts",
    "QADTurnSample",
    "apply_mixed_precision_fake_quant",
    "forward_qad_response_logits",
    "save_teacher_topk_cache",
    "load_teacher_topk_cache",
    "cache_teacher_topk_targets",
    "generate_student_on_policy_samples",
    "run_qad_distillation_steps",
    "pack_int4_to_int32",
    "unpack_int32_to_int4",
    "dequantize_packed_w4a16",
    "pack_compressed_tensors_int4",
    "unpack_compressed_tensors_int4",
    "dequantize_compressed_tensors_w4a16",
    "build_vllm_compressed_tensors_quant_config",
    "quantize_expert_tensor_for_vllm",
    "export_mixed_precision_w4a16_checkpoint",
    "export_streaming_vllm_w4a16_checkpoint",
    "load_qad_turn_samples_from_jsonl",
    "load_qwen4_qad_fsdp2_model",
    "extract_trained_qad_experts_streaming",
    "build_qad_dry_run_plan",
    "run_qad_pipeline",
    "build_qad_arg_parser",
    "qad_config_from_args",
    "main",
]
