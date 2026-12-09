"""Comprehensive CPU unit tests for Stage 8 Mixed-Precision 4-Bit On-Policy QAD Trainer & Exporter."""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from typing import Any

import pytest
from safetensors.torch import load_file, save_file
import torch
import torch.nn as nn
import torch.nn.functional as F

from g1.training.qad.qad_objective import QADConfig
from g1.training.qad.qad_trainer import (
    FakeQuantW4A16MoEExperts,
    FakeQuantW4A16Tensor3D,
    QADTurnSample,
    Qwen4QADTrainConfig,
    apply_mixed_precision_fake_quant,
    build_vllm_compressed_tensors_quant_config,
    cache_teacher_topk_targets,
    dequantize_compressed_tensors_w4a16,
    dequantize_packed_w4a16,
    export_mixed_precision_w4a16_checkpoint,
    export_streaming_vllm_w4a16_checkpoint,
    extract_trained_qad_experts_streaming,
    forward_qad_response_logits,
    generate_student_on_policy_samples,
    load_qad_turn_samples_from_jsonl,
    load_teacher_topk_cache,
    main as qad_cli_main,
    pack_compressed_tensors_int4,
    pack_int4_to_int32,
    quantize_expert_tensor_for_vllm,
    run_qad_distillation_steps,
    run_qad_pipeline,
    unpack_compressed_tensors_int4,
    unpack_int32_to_int4,
)
from g1.training.qad.quant_grid import (
    FakeQuantW4A16Linear,
    MixedPrecisionGridConfig,
    classify_qwen4_quant_layer,
    dequantize_w4a16_affine,
    estimate_mixed_precision_footprint,
    pack_w4a16_affine,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SBATCH_PATH = REPO_ROOT / "scripts" / "eval" / "qwen4_moe" / "run_qwen4_qad.sbatch"


# ---------------------------------------------------------------------------
# Realistic Mini Qwen4-35B-A3B Mock (Supports 2D Unfused & 3D Fused Experts)
# ---------------------------------------------------------------------------


class MockVisionBlock(nn.Module):
    def __init__(self, d: int) -> None:
        super().__init__()
        self.attn = nn.Module()
        self.attn.qkv = nn.Linear(d, 3 * d, bias=False)
        self.attn.proj = nn.Linear(d, d, bias=False)
        self.mlp = nn.Module()
        self.mlp.fc1 = nn.Linear(d, d, bias=False)
        self.mlp.fc2 = nn.Linear(d, d, bias=False)


class MockVisualEncoder(nn.Module):
    def __init__(self, d: int) -> None:
        super().__init__()
        self.blocks = nn.ModuleList([MockVisionBlock(d)])
        self.merger = nn.Module()
        self.merger.linear_fc1 = nn.Linear(d, d, bias=False)
        self.merger.linear_fc2 = nn.Linear(d, d, bias=False)


class MockDeltaNetAttn(nn.Module):
    def __init__(self, d: int) -> None:
        super().__init__()
        self.in_proj_qkv = nn.Linear(d, d, bias=False)
        self.out_proj = nn.Linear(d, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out_proj(F.silu(self.in_proj_qkv(x)))


class MockQSAAttn(nn.Module):
    def __init__(self, d: int) -> None:
        super().__init__()
        self.q_proj = nn.Linear(d, d, bias=False)
        self.k_proj = nn.Linear(d, d, bias=False)
        self.v_proj = nn.Linear(d, d, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.o_proj(self.v_proj(x) + 0.1 * (self.q_proj(x) + self.k_proj(x)))


class MockExpertFFN2D(nn.Module):
    def __init__(self, d: int, inter: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(d, inter, bias=False)
        self.up_proj = nn.Linear(d, inter, bias=False)
        self.down_proj = nn.Linear(inter, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class MockQwen4MoeTextExperts3D(nn.Module):
    """Fused 3D Qwen4MoeTextExperts holding direct [E, out, in] parameters."""

    def __init__(self, num_experts: int, d: int, inter: int) -> None:
        super().__init__()
        self.num_experts = num_experts
        self.hidden_size = d
        self.intermediate_size = inter
        self.gate_up_proj = nn.Parameter(torch.randn(num_experts, 2 * inter, d) * 0.15)
        self.down_proj = nn.Parameter(torch.randn(num_experts, d, inter) * 0.15)

    def forward(self, x: torch.Tensor, router_weights: torch.Tensor) -> torch.Tensor:
        # x: [B, T, d], router_weights: [B, T, E]
        out = torch.zeros_like(x)
        for e in range(self.num_experts):
            gu = F.linear(x, self.gate_up_proj[e])  # [B, T, 2*inter]
            gate, up = gu.chunk(2, dim=-1)
            exp_out = F.linear(F.silu(gate) * up, self.down_proj[e])
            out = out + router_weights[..., e : e + 1] * exp_out
        return out


class MockFused3DLinearBank(nn.Module):
    """Child submodule holding a single 3D [E, out, in] weight tensor."""

    def __init__(self, num_experts: int, out_f: int, in_f: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.randn(num_experts, out_f, in_f) * 0.15)

    def forward(self, x: torch.Tensor, expert_idx: int) -> torch.Tensor:
        return F.linear(x, self.weight[expert_idx])


class MockFused3DSubmoduleExperts(nn.Module):
    """Fused 3D experts represented as child submodules (`gate_up_proj`, `down_proj`)."""

    def __init__(self, num_experts: int, d: int, inter: int) -> None:
        super().__init__()
        self.num_experts = num_experts
        self.gate_up_proj = MockFused3DLinearBank(num_experts, 2 * inter, d)
        self.down_proj = MockFused3DLinearBank(num_experts, d, inter)

    def forward(self, x: torch.Tensor, router_weights: torch.Tensor) -> torch.Tensor:
        out = torch.zeros_like(x)
        for e in range(self.num_experts):
            gu = self.gate_up_proj(x, e)
            gate, up = gu.chunk(2, dim=-1)
            exp_out = self.down_proj(F.silu(gate) * up, e)
            out = out + router_weights[..., e : e + 1] * exp_out
        return out


class MockMoEMLP(nn.Module):
    def __init__(self, d: int, inter: int, num_experts: int, expert_layout: str) -> None:
        super().__init__()
        self.expert_layout = expert_layout
        self.gate = nn.Linear(d, num_experts, bias=False)  # MoE Router Gate (MUST STAY BF16!)
        self.shared_expert = MockExpertFFN2D(d, inter)
        if expert_layout == "fused_3d":
            self.experts: nn.Module = MockQwen4MoeTextExperts3D(num_experts, d, inter)
        elif expert_layout == "fused_3d_submodule":
            self.experts = MockFused3DSubmoduleExperts(num_experts, d, inter)
        elif expert_layout == "unfused_2d":
            self.experts = nn.ModuleList([MockExpertFFN2D(d, inter) for _ in range(num_experts)])
        else:
            raise ValueError(f"Unknown expert_layout={expert_layout!r}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        router_w = F.softmax(self.gate(x), dim=-1)
        shared = self.shared_expert(x)
        if self.expert_layout in ("fused_3d", "fused_3d_submodule"):
            routed = self.experts(x, router_w)
        else:
            routed = torch.zeros_like(x)
            for i, exp in enumerate(self.experts):
                routed = routed + router_w[..., i : i + 1] * exp(x)
        return 0.25 * shared + routed


class MockEngramPLETable(nn.Module):
    def __init__(self, table_size: int, d: int) -> None:
        super().__init__()
        self.table = nn.Parameter(torch.randn(table_size, d) * 0.05, requires_grad=False)


class MockDecoderLayer(nn.Module):
    def __init__(
        self,
        d: int,
        inter: int,
        *,
        is_qsa: bool,
        has_engram: bool,
        num_experts: int,
        expert_layout: str,
    ) -> None:
        super().__init__()
        self.input_layernorm = nn.LayerNorm(d)
        self.post_attention_layernorm = nn.LayerNorm(d)
        if is_qsa:
            self.self_attn = MockQSAAttn(d)
        else:
            self.linear_attn = MockDeltaNetAttn(d)
        self.mlp = MockMoEMLP(d, inter, num_experts=num_experts, expert_layout=expert_layout)
        if has_engram:
            self.engram = MockEngramPLETable(table_size=32, d=d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attn_mod = self.self_attn if hasattr(self, "self_attn") else self.linear_attn
        x = x + 0.1 * attn_mod(self.input_layernorm(x))
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x


class MockMTPHead(nn.Module):
    def __init__(self, d: int, vocab: int) -> None:
        super().__init__()
        self.fc = nn.Linear(d, d, bias=False)
        self.norm = nn.LayerNorm(d)
        self.lm_head = nn.Linear(d, vocab, bias=False)


class MockQwen4LanguageModel(nn.Module):
    def __init__(self, vocab: int, d: int, inter: int, num_experts: int, expert_layout: str) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab, d)
        self.layers = nn.ModuleList(
            [
                MockDecoderLayer(d, inter, is_qsa=False, has_engram=False, num_experts=num_experts, expert_layout=expert_layout),
                MockDecoderLayer(d, inter, is_qsa=False, has_engram=True, num_experts=num_experts, expert_layout=expert_layout),
                MockDecoderLayer(d, inter, is_qsa=True, has_engram=False, num_experts=num_experts, expert_layout=expert_layout),
            ]
        )
        self.norm = nn.LayerNorm(d)


class MockQwen4MoEForQAD(nn.Module):
    """Mini Qwen4-35B-A3B model with 2D or 3D fused routed experts, Vision, Router, DeltaNet, QSA, Shared, PLE, LM head."""

    def __init__(
        self,
        *,
        vocab: int = 96,
        d: int = 128,
        inter: int = 128,
        num_experts: int = 4,
        expert_layout: str = "fused_3d",
        seed: int = 42,
    ) -> None:
        super().__init__()
        torch.manual_seed(seed)
        self.visual = MockVisualEncoder(d)
        self.language_model = MockQwen4LanguageModel(
            vocab=vocab, d=d, inter=inter, num_experts=num_experts, expert_layout=expert_layout
        )
        self.lm_head = nn.Linear(d, vocab, bias=False)
        self.mtp = MockMTPHead(d, vocab)
        self.last_logits_to_keep: int | None = None

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        logits_to_keep: int | None = None,
        use_cache: bool = False,
        **kwargs: Any,
    ) -> SimpleNamespace:
        self.last_logits_to_keep = logits_to_keep
        h = self.language_model.embed_tokens(input_ids)
        for layer in self.language_model.layers:
            h = layer(h)
        h = self.language_model.norm(h)
        if logits_to_keep is not None and logits_to_keep > 0:
            h = h[:, -logits_to_keep:, :]
        logits = self.lm_head(h)
        return SimpleNamespace(logits=logits)


def _snapshot_preserved_state(model: MockQwen4MoEForQAD) -> dict[str, tuple[int, torch.Tensor]]:
    """Capture object identity and cloned weights for all BF16-preserved & PLE modules."""
    preserved_modules: dict[str, nn.Module] = {
        "visual.blocks.0.attn.qkv": model.visual.blocks[0].attn.qkv,
        "visual.merger.linear_fc1": model.visual.merger.linear_fc1,
        "language_model.embed_tokens": model.language_model.embed_tokens,
        "language_model.layers.0.linear_attn.out_proj": model.language_model.layers[0].linear_attn.out_proj,
        "language_model.layers.0.mlp.gate": model.language_model.layers[0].mlp.gate,
        "language_model.layers.0.mlp.shared_expert.gate_proj": model.language_model.layers[0].mlp.shared_expert.gate_proj,
        "language_model.layers.1.mlp.gate": model.language_model.layers[1].mlp.gate,
        "language_model.layers.1.engram": model.language_model.layers[1].engram,
        "language_model.layers.2.self_attn.q_proj": model.language_model.layers[2].self_attn.q_proj,
        "language_model.layers.2.mlp.gate": model.language_model.layers[2].mlp.gate,
        "language_model.layers.2.mlp.shared_expert.down_proj": model.language_model.layers[2].mlp.shared_expert.down_proj,
        "language_model.norm": model.language_model.norm,
        "lm_head": model.lm_head,
        "mtp.lm_head": model.mtp.lm_head,
    }
    snap: dict[str, tuple[int, torch.Tensor]] = {}
    for name, mod in preserved_modules.items():
        first_p = next(mod.parameters())
        snap[name] = (id(mod), first_p.detach().clone())
    return snap


def _assert_preserved_untouched(
    model: MockQwen4MoEForQAD,
    snapshot: dict[str, tuple[int, torch.Tensor]],
) -> None:
    modules_by_name = dict(model.named_modules())
    for name, (orig_id, orig_weight) in snapshot.items():
        mod = modules_by_name[name]
        assert id(mod) == orig_id, f"Preserved module {name} was replaced!"
        assert not isinstance(mod, (FakeQuantW4A16Linear, FakeQuantW4A16MoEExperts))
        first_p = next(mod.parameters())
        assert not first_p.requires_grad, f"Preserved module {name} remained trainable!"
        assert torch.equal(first_p.detach(), orig_weight), f"Preserved module {name} weights mutated!"


# ---------------------------------------------------------------------------
# 1. Config Validation & Locked Mixed-Precision Grid Invariants
# ---------------------------------------------------------------------------


def test_qad_train_config_validation_and_locked_invariants():
    for arm in ("ptq_eval", "static_qad", "on_policy_qad"):
        for loss in ("reverse_kl", "jsd_0.5", "hybrid_rkl_jsd"):
            for gs in (64, 128):
                cfg = Qwen4QADTrainConfig(arm=arm, distill_loss=loss, group_size=gs, qa_lora_rank=16)
                cfg.validate()
                grid = cfg.to_grid_config()
                assert grid.bits == 4
                assert grid.group_size == gs
                assert grid.symmetric is False
                assert grid.preserve_vision_bf16 is True
                assert grid.preserve_router_gate_bf16 is True
                if arm == "ptq_eval":
                    assert cfg.effective_num_steps == 0
                else:
                    assert cfg.effective_num_steps == cfg.num_steps

    # Direct STE mode (`qa_lora_rank=0`, unfrozen base weight or learnable scales).
    Qwen4QADTrainConfig(arm="on_policy_qad", qa_lora_rank=0, learnable_scales=True, freeze_base_weight=True).validate()
    Qwen4QADTrainConfig(arm="on_policy_qad", qa_lora_rank=0, learnable_scales=False, freeze_base_weight=False).validate()

    # Fail-closed rejections.
    with pytest.raises(ValueError, match="bits"):
        Qwen4QADTrainConfig(bits=8).validate()
    with pytest.raises(ValueError, match="group_size"):
        Qwen4QADTrainConfig(group_size=32).validate()
    with pytest.raises(ValueError, match="preserve_vision_bf16"):
        Qwen4QADTrainConfig(preserve_vision_bf16=False).validate()
    with pytest.raises(ValueError, match="preserve_router_gate_bf16"):
        Qwen4QADTrainConfig(preserve_router_gate_bf16=False).validate()
    with pytest.raises(ValueError, match="mlx_4bit"):
        Qwen4QADTrainConfig(symmetric=True).validate()
    with pytest.raises(ValueError, match="arm"):
        Qwen4QADTrainConfig(arm="bad_arm").validate()
    with pytest.raises(ValueError, match="distill_loss"):
        Qwen4QADTrainConfig(distill_loss="bad_loss").validate()
    with pytest.raises(ValueError, match="zero trainable QAD parameters"):
        Qwen4QADTrainConfig(
            arm="on_policy_qad", qa_lora_rank=0, learnable_scales=False, freeze_base_weight=True
        ).validate()


# ---------------------------------------------------------------------------
# 2. Mixed-Precision Fake-Quant Injection (2D & 3D Fused Experts)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("expert_layout", ["fused_3d", "unfused_2d", "fused_3d_submodule"])
@pytest.mark.parametrize("group_size", [64, 128])
def test_apply_mixed_precision_fake_quant_only_wraps_routed_experts(expert_layout, group_size):
    model = MockQwen4MoEForQAD(d=128, inter=128, num_experts=4, expert_layout=expert_layout, seed=101)
    preserved_snap = _snapshot_preserved_state(model)

    # Capture raw expert weights before wrapping for Step-0 0-ULP parity verification.
    if expert_layout == "fused_3d":
        orig_gate_up = model.language_model.layers[0].mlp.experts.gate_up_proj.detach().clone()
        orig_down = model.language_model.layers[0].mlp.experts.down_proj.detach().clone()
    elif expert_layout == "fused_3d_submodule":
        orig_gate_up = model.language_model.layers[0].mlp.experts.gate_up_proj.weight.detach().clone()
        orig_down = model.language_model.layers[0].mlp.experts.down_proj.weight.detach().clone()
    else:
        orig_exp0_gate = model.language_model.layers[0].mlp.experts[0].gate_proj.weight.detach().clone()

    grid_cfg = MixedPrecisionGridConfig(bits=4, group_size=group_size, symmetric=False)
    audit = apply_mixed_precision_fake_quant(
        model,
        grid_cfg,
        qa_lora_rank=16,
        learnable_scales=True,
        freeze_base_weight=True,
    )

    # 1. ALL BF16 preserved modules & PLE table remain 100% untouched.
    _assert_preserved_untouched(model, preserved_snap)
    assert all(audit["invariants"].values())
    assert audit["ple_table_count"] == 1
    assert "language_model.layers.1.engram" in audit["ple_table_modules"]

    # 2. Exact wrapped routed-expert counts and module types.
    if expert_layout == "fused_3d":
        assert audit["wrapped_2d_linear_count"] == 0
        assert audit["wrapped_3d_moe_module_count"] == 3
        assert audit["wrapped_3d_moe_tensor_count"] == 6
        exp0 = model.language_model.layers[0].mlp.experts
        assert isinstance(exp0, FakeQuantW4A16MoEExperts)
        # Direct attribute read returns live fake-quantized 3D tensor with 0-ULP Step-0 parity!
        q_gu, s_gu, z_gu = pack_w4a16_affine(orig_gate_up, group_size=group_size, symmetric=False)
        w_gu_expected = dequantize_w4a16_affine(q_gu, s_gu, z_gu, symmetric=False)
        assert torch.equal(exp0.gate_up_proj.detach(), w_gu_expected)
        q_dn, s_dn, z_dn = pack_w4a16_affine(orig_down, group_size=group_size, symmetric=False)
        w_dn_expected = dequantize_w4a16_affine(q_dn, s_dn, z_dn, symmetric=False)
        assert torch.equal(exp0.down_proj.detach(), w_dn_expected)
    elif expert_layout == "fused_3d_submodule":
        assert audit["wrapped_2d_linear_count"] == 0
        assert audit["wrapped_3d_moe_module_count"] == 6
        assert audit["wrapped_3d_moe_tensor_count"] == 6
        gu_mod = model.language_model.layers[0].mlp.experts.gate_up_proj
        assert isinstance(gu_mod, FakeQuantW4A16MoEExperts)
        q_gu, s_gu, z_gu = pack_w4a16_affine(orig_gate_up, group_size=group_size, symmetric=False)
        assert torch.equal(gu_mod.weight.detach(), dequantize_w4a16_affine(q_gu, s_gu, z_gu, symmetric=False))
    else:
        assert audit["wrapped_2d_linear_count"] == 3 * 4 * 3  # 3 layers * 4 experts * 3 linears
        assert audit["wrapped_3d_moe_module_count"] == 0
        exp0_gate = model.language_model.layers[0].mlp.experts[0].gate_proj
        assert isinstance(exp0_gate, FakeQuantW4A16Linear)
        q0, s0, z0 = pack_w4a16_affine(orig_exp0_gate, group_size=group_size, symmetric=False)
        assert torch.equal(exp0_gate.quantized_weight().detach(), dequantize_w4a16_affine(q0, s0, z0, symmetric=False))

    # 3. No preserved module name ever appears in wrapped_modules.
    for wname in audit["wrapped_modules"]:
        assert "experts" in wname
        assert "visual" not in wname
        assert "shared_expert" not in wname
        assert "linear_attn" not in wname
        assert "self_attn" not in wname
        assert "lm_head" not in wname
        assert not wname.endswith(".gate")

    # 4. Footprint estimate matches quant_grid.estimate_mixed_precision_footprint exactly.
    expected_fp = estimate_mixed_precision_footprint(
        routed_expert_params=audit["param_counts"]["routed_expert_params"],
        sensitive_gpu_params=audit["param_counts"]["sensitive_gpu_params"],
        ple_params=audit["param_counts"]["ple_params"],
        group_size=group_size,
    )
    assert audit["footprint"] == expected_fp
    assert audit["param_counts"]["routed_expert_params"] > 0
    assert audit["param_counts"]["trainable_qad_params"] > 0

    # 5. Forward + backward flows finite gradients ONLY into wrapped routed experts.
    x_ids = torch.randint(0, 96, (1, 10))
    out = model(input_ids=x_ids, logits_to_keep=5)
    assert out.logits.shape == (1, 5, 96)
    out.logits.pow(2).mean().backward()
    grad_names = [n for n, p in model.named_parameters() if p.grad is not None]
    assert len(grad_names) > 0
    assert all("experts" in n for n in grad_names)

    # 6. Idempotency: re-applying does not double-wrap and preserves exact audit counts.
    audit_second = apply_mixed_precision_fake_quant(
        model,
        grid_cfg,
        qa_lora_rank=16,
        learnable_scales=True,
        freeze_base_weight=True,
    )
    assert audit_second["wrapped_2d_linear_count"] == audit["wrapped_2d_linear_count"]
    assert audit_second["wrapped_3d_moe_module_count"] == audit["wrapped_3d_moe_module_count"]
    assert audit_second["wrapped_3d_moe_tensor_count"] == audit["wrapped_3d_moe_tensor_count"]
    assert audit_second["wrapped_modules"] == audit["wrapped_modules"]


def test_bfloat16_fused_3d_scale_only_qad_and_zero_ulp_export(tmp_path: Path):
    """Verify BF16 student scale-only QAD (`qa_lora_rank=0`) and bit-exact 0-ULP export."""
    teacher = MockQwen4MoEForQAD(vocab=96, d=128, inter=128, num_experts=4, expert_layout="fused_3d", seed=55).to(
        torch.bfloat16
    )
    student = copy.deepcopy(teacher)
    cfg = Qwen4QADTrainConfig(
        arm="on_policy_qad",
        distill_loss="reverse_kl",
        group_size=64,
        qa_lora_rank=0,
        learnable_scales=True,
        freeze_base_weight=True,
        num_steps=8,
        lr=1e-3,
        warmup_ratio=0.0,
    )
    grid_cfg = cfg.to_grid_config()
    apply_mixed_precision_fake_quant(
        student,
        grid_cfg,
        qa_lora_rank=0,
        learnable_scales=True,
        freeze_base_weight=True,
    )
    trainable_names = [n for n, p in student.named_parameters() if p.requires_grad]
    assert len(trainable_names) == 6
    assert all(n.endswith(".scales") for n in trainable_names)

    samples = [
        QADTurnSample(
            turn_id="bf16_t0",
            input_ids=torch.tensor([1, 4, 9, 16, 25, 36, 49, 64, 81, 10], dtype=torch.long),
            response_len=5,
        )
    ]
    summary = run_qad_distillation_steps(student, samples, cfg, teacher_model=teacher)
    assert summary["steps_completed"] == 8
    assert summary["grad_health"]["all_finite"] is True
    assert summary["final_loss"] <= summary["initial_loss"]

    out_dir = tmp_path / "bf16_export"
    receipt = export_mixed_precision_w4a16_checkpoint(student, out_dir, grid_cfg)
    exported = load_file(receipt["weights_path"])
    for name, mod in student.named_modules():
        if isinstance(mod, FakeQuantW4A16MoEExperts):
            for pname, w_fq in mod.quantized_weights().items():
                prefix = f"{name}.{pname}"
                assert w_fq.dtype == torch.bfloat16
                w_rec = dequantize_packed_w4a16(
                    exported[f"{prefix}.qweight"],
                    exported[f"{prefix}.scales"],
                    exported[f"{prefix}.zeros"],
                    symmetric=False,
                    dtype=torch.bfloat16,
                )
                assert torch.equal(w_rec, w_fq.detach()), f"BF16 0-ULP drift on {prefix}"


# ---------------------------------------------------------------------------
# 3. Pass-0 Cached Teacher -> Pass-1 On-Policy QAD Monotonic Convergence
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("expert_layout", ["fused_3d", "unfused_2d"])
def test_pass0_cache_to_pass1_on_policy_qad_reduces_divergence_monotonically(expert_layout, tmp_path: Path):
    """Pass 0 caches BF16 teacher Top-64 targets to disk; Pass 1 reduces Reverse-KL monotonically."""
    teacher = MockQwen4MoEForQAD(vocab=96, d=128, inter=128, num_experts=4, expert_layout=expert_layout, seed=7)
    student = copy.deepcopy(teacher)

    # Inject mild quantization-style perturbation into student expert weights before wrapping so
    # initial divergence is clearly non-zero and QA-LoRA + scales must recover teacher logits.
    with torch.no_grad():
        for name, p in student.named_parameters():
            if "experts" in name and "shared_expert" not in name:
                p.add_(torch.randn_like(p) * 0.08)

    preserved_before = _snapshot_preserved_state(student)

    cfg = Qwen4QADTrainConfig(
        arm="on_policy_qad",
        distill_loss="reverse_kl",
        topk=64,
        tau=1.0,
        group_size=64,
        qa_lora_rank=8,
        qa_lora_alpha=16.0,
        learnable_scales=True,
        freeze_base_weight=True,
        num_steps=18,
        lr=2e-3,
        scale_lr=2e-4,
        warmup_ratio=0.0,
        min_lr_ratio=0.5,
        think_end_token_id=90,
        repeat_ngram=4,
    )
    grid_cfg = cfg.to_grid_config()
    qad_cfg = cfg.to_qad_config()

    apply_mixed_precision_fake_quant(
        student,
        grid_cfg,
        qa_lora_rank=cfg.qa_lora_rank,
        qa_lora_alpha=cfg.qa_lora_alpha,
        learnable_scales=cfg.learnable_scales,
        freeze_base_weight=cfg.freeze_base_weight,
    )

    # Generate 4-bit student's OWN on-policy rollouts (OPD-QAD!).
    prompts = [torch.tensor([1, 5, 12, 23, 34]), torch.tensor([2, 8, 19, 41, 55])]
    samples = generate_student_on_policy_samples(student, prompts, max_new_tokens=8, temperature=0.0)
    assert len(samples) == 2
    assert all(s.response_len == 8 for s in samples)

    # Pass 0: Frozen BF16 teacher scores student rollouts -> compact Top-64 disk cache -> FREE teacher!
    cache_file = tmp_path / "teacher_cache" / "teacher_topk_cache.pt"
    cached_targets = cache_teacher_topk_targets(teacher, samples, qad_cfg, cache_path=cache_file)
    assert cache_file.is_file()
    assert len(cached_targets) == 2
    assert cached_targets[0].support_ids.device.type == "cpu"
    assert cached_targets[0].support_ids.shape == (8, 65)  # K + 1 = 64 + 1
    del teacher  # Proves Pass 1 never holds teacher in memory!

    reloaded = load_teacher_topk_cache(cache_file)
    assert len(reloaded) == 2
    assert torch.equal(reloaded[0].support_ids, cached_targets[0].support_ids)

    # Pass 1: Train fake-quantized 4-bit student solely from disk-cached TeacherTopKTargets!
    summary = run_qad_distillation_steps(
        student,
        samples,
        cfg,
        teacher_cache_path=cache_file,
    )

    assert summary["arm"] == "on_policy_qad"
    assert summary["distill_loss"] == "reverse_kl"
    assert summary["targets_source"].startswith("disk_cache:")
    assert summary["steps_completed"] == 18
    assert summary["initial_loss"] > 0.0
    assert summary["final_loss"] < summary["initial_loss"] * 0.45
    assert summary["is_monotonically_non_increasing"] is True
    assert summary["grad_health"]["all_finite"] is True
    assert summary["grad_health"]["nonzero_grad_steps"] == 18
    assert summary["grad_health"]["max_grad_norm"] > 0.0
    assert summary["repetition_loop_metrics"]["num_turns"] == 2
    assert summary["student_pred_repetition_metrics"]["num_turns"] == 2

    # Preserved BF16 modules (Vision, Router Gate, DeltaNet, QSA, Shared Expert, lm_head, PLE) NEVER moved!
    _assert_preserved_untouched(student, preserved_before)


def test_static_qad_direct_ste_hybrid_jsd_and_ptq_eval_zero_steps(tmp_path: Path):
    """Covers static_qad (JSD_0.5 + direct STE), hybrid_rkl_jsd, ptq_eval (0 steps), and loop-collapse metrics."""
    teacher = MockQwen4MoEForQAD(vocab=96, d=128, inter=128, num_experts=4, expert_layout="fused_3d", seed=13)
    student_ptq = copy.deepcopy(teacher)
    student_ste = copy.deepcopy(teacher)
    student_hyb = copy.deepcopy(teacher)

    # Build one clean closed-</think> sample and one synthetic repetition-loop sample.
    clean_ids = torch.tensor([1, 2, 3, 4, 10, 11, 12, 90, 20, 21, 22, 23], dtype=torch.long)  # 90 = </think>
    loop_ids = torch.tensor([5, 6, 7, 8] + [14, 15, 16, 17] * 4, dtype=torch.long)
    samples = [
        QADTurnSample(turn_id="clean_t0", episode_id="ep_clean", input_ids=clean_ids, response_len=8),
        QADTurnSample(turn_id="loop_t0", episode_id="ep_loop", input_ids=loop_ids, response_len=16),
    ]

    # Arm 0: ptq_eval -> strictly 0 training steps, weights untouched, loop metrics detected!
    ptq_cfg = Qwen4QADTrainConfig(
        arm="ptq_eval",
        distill_loss="reverse_kl",
        group_size=64,
        qa_lora_rank=0,
        learnable_scales=False,
        freeze_base_weight=True,
        think_end_token_id=90,
        repeat_ngram=4,
    )
    apply_mixed_precision_fake_quant(
        student_ptq,
        ptq_cfg.to_grid_config(),
        qa_lora_rank=0,
        learnable_scales=False,
        freeze_base_weight=True,
    )
    ptq_before = {k: v.detach().clone() for k, v in student_ptq.state_dict().items()}
    ptq_summary = run_qad_distillation_steps(student_ptq, samples, ptq_cfg, teacher_model=teacher)
    assert ptq_summary["steps_completed"] == 0
    assert ptq_summary["initial_loss"] is not None and ptq_summary["initial_loss"] >= 0.0
    assert ptq_summary["final_loss"] == ptq_summary["initial_loss"]
    assert ptq_summary["repetition_loop_metrics"]["loop_collapse_count"] == 1
    assert ptq_summary["repetition_loop_metrics"]["closed_think_rate"] == pytest.approx(0.5)
    for k, v in student_ptq.state_dict().items():
        assert torch.equal(v, ptq_before[k]), f"ptq_eval unexpectedly mutated {k}"

    # Arm 1: static_qad with JSD_0.5 and direct STE (qa_lora_rank=0, freeze_base_weight=False).
    static_cfg = Qwen4QADTrainConfig(
        arm="static_qad",
        distill_loss="jsd_0.5",
        group_size=64,
        qa_lora_rank=0,
        learnable_scales=True,
        freeze_base_weight=False,
        num_steps=10,
        lr=5e-3,
        warmup_ratio=0.0,
        think_end_token_id=90,
        repeat_ngram=4,
    )
    apply_mixed_precision_fake_quant(
        student_ste,
        static_cfg.to_grid_config(),
        qa_lora_rank=0,
        learnable_scales=True,
        freeze_base_weight=False,
    )
    static_summary = run_qad_distillation_steps(student_ste, samples, static_cfg, teacher_model=teacher)
    assert static_summary["steps_completed"] == 10
    assert static_summary["final_loss"] < static_summary["initial_loss"]
    assert static_summary["grad_health"]["all_finite"] is True

    # Arm 2: on_policy_qad with hybrid_rkl_jsd.
    hyb_cfg = Qwen4QADTrainConfig(
        arm="on_policy_qad",
        distill_loss="hybrid_rkl_jsd",
        rkl_weight=0.7,
        group_size=64,
        qa_lora_rank=8,
        learnable_scales=True,
        freeze_base_weight=True,
        num_steps=10,
        lr=2e-3,
        warmup_ratio=0.0,
        think_end_token_id=90,
        repeat_ngram=4,
    )
    apply_mixed_precision_fake_quant(
        student_hyb,
        hyb_cfg.to_grid_config(),
        qa_lora_rank=8,
        learnable_scales=True,
        freeze_base_weight=True,
    )
    hyb_summary = run_qad_distillation_steps(student_hyb, samples, hyb_cfg, teacher_model=teacher)
    assert hyb_summary["steps_completed"] == 10
    assert hyb_summary["final_loss"] < hyb_summary["initial_loss"]
    assert hyb_summary["grad_health"]["all_finite"] is True

    # Also verify JSONL loader round-trip.
    jsonl_path = tmp_path / "trajectories.jsonl"
    jsonl_path.write_text(
        json.dumps(
            {
                "episode_id": "ep_jsonl_0",
                "turns": [
                    {"turn_id": "t0", "prompt_token_ids": [1, 2, 3], "output_token_ids": [10, 11, 90, 12]},
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    loaded_samples = load_qad_turn_samples_from_jsonl(jsonl_path)
    assert len(loaded_samples) == 1
    assert loaded_samples[0].turn_id == "t0"
    assert loaded_samples[0].response_len == 4
    assert loaded_samples[0].target_ids.tolist() == [10, 11, 90, 12]


# ---------------------------------------------------------------------------
# 4. Packed W4A16 Export: 0-ULP Parity & Machine-Readable Manifest
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("symmetric", [False, True])
def test_int4_int32_pack_unpack_all_values_roundtrip(symmetric):
    """Verify 8x int4 <-> int32 bit-packing is 100% lossless across all 16 values including bit 31."""
    if symmetric:
        vals = torch.arange(-8, 8, dtype=torch.int8).repeat(4, 4)  # [4, 64]
    else:
        vals = torch.arange(0, 16, dtype=torch.uint8).repeat(4, 4)  # [4, 64]
    packed = pack_int4_to_int32(vals, symmetric=symmetric)
    assert packed.dtype == torch.int32
    assert packed.shape == (4, 8)
    unpacked = unpack_int32_to_int4(packed, symmetric=symmetric)
    assert torch.equal(unpacked, vals)

    # Also test 3D tensor with maximum nibble (15 / 7) in slot 7 (MSB bit 31!).
    vals_3d = vals.unsqueeze(0).expand(3, 4, 64).clone()
    vals_3d[..., 7::8] = 7 if symmetric else 15
    packed_3d = pack_int4_to_int32(vals_3d, symmetric=symmetric)
    assert packed_3d.shape == (3, 4, 8)
    assert torch.equal(unpack_int32_to_int4(packed_3d, symmetric=symmetric), vals_3d)


@pytest.mark.parametrize("expert_layout", ["fused_3d", "unfused_2d", "fused_3d_submodule"])
@pytest.mark.parametrize("group_size", [64, 128])
def test_export_mixed_precision_w4a16_checkpoint_zero_ulp_parity_and_manifest(
    expert_layout, group_size, tmp_path: Path
):
    """Exported packed weights MUST match fake-quantized forward weights with literal 0-ULP error."""
    teacher = MockQwen4MoEForQAD(vocab=96, d=128, inter=128, num_experts=4, expert_layout=expert_layout, seed=31)
    student = copy.deepcopy(teacher)

    cfg = Qwen4QADTrainConfig(
        arm="on_policy_qad",
        distill_loss="reverse_kl",
        group_size=group_size,
        qa_lora_rank=8,
        qa_lora_alpha=16.0,
        learnable_scales=True,
        freeze_base_weight=True,
        num_steps=6,
        lr=1e-2,
        warmup_ratio=0.0,
    )
    grid_cfg = cfg.to_grid_config()
    apply_mixed_precision_fake_quant(
        student,
        grid_cfg,
        qa_lora_rank=cfg.qa_lora_rank,
        qa_lora_alpha=cfg.qa_lora_alpha,
        learnable_scales=cfg.learnable_scales,
        freeze_base_weight=cfg.freeze_base_weight,
    )

    samples = [
        QADTurnSample(
            turn_id="exp_t0",
            input_ids=torch.tensor([3, 7, 11, 15, 22, 28, 35, 42, 50, 61], dtype=torch.long),
            response_len=6,
        )
    ]
    run_qad_distillation_steps(student, samples, cfg, teacher_model=teacher)

    out_dir = tmp_path / f"export_{expert_layout}_g{group_size}"
    receipt = export_mixed_precision_w4a16_checkpoint(
        student,
        out_dir,
        grid_cfg,
        target_formats=("vllm_marlin", "mlx_4bit"),
    )

    weights_path = Path(receipt["weights_path"])
    manifest_path = Path(receipt["manifest_path"])
    assert weights_path.is_file()
    assert manifest_path.is_file()

    exported = load_file(str(weights_path))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    # 1. Verify required manifest schema & compatibility contracts.
    assert manifest["bits"] == 4
    assert manifest["group_size"] == group_size
    assert manifest["symmetric"] is False
    assert manifest["parity_guarantee"] == "0-ulp_train_to_export"
    assert manifest["mlx_compat"]["compatible"] is True
    assert manifest["mlx_compat"]["quantization"]["group_size"] == group_size
    assert manifest["mlx_compat"]["quantization"]["bits"] == 4
    assert manifest["vllm_compat"]["compatible"] is True
    assert manifest["vllm_compat"]["kernel"] == "marlin_w4a16"
    assert manifest["vllm_compat"]["group_size"] == group_size
    assert "visual.blocks.0.attn.qkv" in manifest["preserved_modules"]
    assert "language_model.layers.0.mlp.gate" in manifest["preserved_modules"]
    assert "language_model.layers.0.linear_attn.out_proj" in manifest["preserved_modules"]
    assert "language_model.layers.0.mlp.shared_expert.gate_proj" in manifest["preserved_modules"]
    assert "lm_head" in manifest["preserved_modules"]
    assert len(manifest["w4_ple_table_metadata"]) == 1
    assert manifest["w4_ple_table_metadata"][0]["name"] == "language_model.layers.1.engram.table"
    assert manifest["w4_ple_table_metadata"][0]["packed_in_checkpoint"] is True

    # 2. Verify 0-ULP bit-exact parity for EVERY wrapped routed expert tensor!
    checked_quant_tensors = 0
    for name, mod in student.named_modules():
        if isinstance(mod, FakeQuantW4A16Linear):
            qw = exported[f"{name}.qweight"]
            sc = exported[f"{name}.scales"]
            zr = exported[f"{name}.zeros"]
            assert qw.dtype == torch.int32
            assert qw.shape == (mod.out_features, mod.in_features // 8)
            assert sc.dtype == torch.float32
            assert zr.dtype == torch.float32
            w_reconstructed = dequantize_packed_w4a16(
                qw, sc, zr, symmetric=False, dtype=mod.weight.dtype
            )
            assert torch.equal(w_reconstructed, mod.quantized_weight().detach()), f"0-ULP drift on {name}"
            checked_quant_tensors += 1
        elif isinstance(mod, FakeQuantW4A16MoEExperts):
            q_weights = mod.quantized_weights()
            for pname, w_fq in q_weights.items():
                prefix = name if (pname == "weight" and len(q_weights) == 1) else f"{name}.{pname}"
                qw = exported[f"{prefix}.qweight"]
                sc = exported[f"{prefix}.scales"]
                zr = exported[f"{prefix}.zeros"]
                assert qw.dtype == torch.int32
                assert qw.shape == (*w_fq.shape[:-1], w_fq.shape[-1] // 8)
                assert sc.dtype == torch.float32
                assert zr.dtype == torch.float32
                w_reconstructed = dequantize_packed_w4a16(
                    qw, sc, zr, symmetric=False, dtype=w_fq.dtype
                )
                assert torch.equal(w_reconstructed, w_fq.detach()), f"0-ULP drift on {prefix}"
                checked_quant_tensors += 1

    expected_expert_tensors = (3 * 4 * 3) if expert_layout == "unfused_2d" else 6
    assert checked_quant_tensors == expected_expert_tensors

    # 3. Verify EVERY BF16-preserved module is stored verbatim in BF16 (never quantized!).
    preserved_keys = [
        "visual.blocks.0.attn.qkv.weight",
        "visual.merger.linear_fc1.weight",
        "language_model.layers.0.mlp.gate.weight",
        "language_model.layers.1.mlp.gate.weight",
        "language_model.layers.2.mlp.gate.weight",
        "language_model.layers.0.linear_attn.out_proj.weight",
        "language_model.layers.2.self_attn.q_proj.weight",
        "language_model.layers.0.mlp.shared_expert.gate_proj.weight",
        "lm_head.weight",
        "language_model.embed_tokens.weight",
        "language_model.norm.weight",
        "mtp.lm_head.weight",
    ]
    raw_params = dict(student.named_parameters())
    for key in preserved_keys:
        assert key in exported, f"Missing preserved BF16 tensor {key}"
        assert exported[key].dtype == torch.bfloat16
        assert torch.equal(exported[key], raw_params[key].detach().to(torch.bfloat16))
        stem = key[: -len(".weight")]
        assert f"{stem}.qweight" not in exported
        assert f"{stem}.scales" not in exported
        assert f"{stem}.zeros" not in exported

    # 4. Also verify direct PTQ export from unwrapped model produces identical 0-ULP packed tensors.
    direct_dir = tmp_path / f"direct_ptq_{expert_layout}_g{group_size}"
    direct_receipt = export_mixed_precision_w4a16_checkpoint(teacher, direct_dir, grid_cfg)
    direct_exported = load_file(direct_receipt["weights_path"])
    assert "language_model.layers.0.mlp.gate.weight" in direct_exported
    assert direct_exported["language_model.layers.0.mlp.gate.weight"].dtype == torch.bfloat16
    if expert_layout == "fused_3d":
        qw_d = direct_exported["language_model.layers.0.mlp.experts.gate_up_proj.qweight"]
        sc_d = direct_exported["language_model.layers.0.mlp.experts.gate_up_proj.scales"]
        zr_d = direct_exported["language_model.layers.0.mlp.experts.gate_up_proj.zeros"]
        orig_w = teacher.language_model.layers[0].mlp.experts.gate_up_proj.detach()
        q_ref, s_ref, z_ref = pack_w4a16_affine(
            orig_w,
            group_size=group_size,
            symmetric=False,
            integer_zero_point=grid_cfg.integer_zero_point,
        )
        assert torch.equal(
            dequantize_packed_w4a16(qw_d, sc_d, zr_d, symmetric=False),
            dequantize_w4a16_affine(q_ref, s_ref, z_ref, symmetric=False),
        )


# ---------------------------------------------------------------------------
# 5. CLI --dry-run & Perlmutter SBATCH Launcher Validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("arm", "distill_loss", "group_size"),
    [
        ("ptq_eval", "reverse_kl", 64),
        ("static_qad", "jsd_0.5", 64),
        ("on_policy_qad", "reverse_kl", 64),
        ("on_policy_qad", "hybrid_rkl_jsd", 128),
    ],
)
def test_cli_dry_run_all_arms_and_group_sizes(arm, distill_loss, group_size, tmp_path: Path):
    export_dir = tmp_path / f"exp_{arm}_{group_size}"
    summary_file = tmp_path / f"summary_{arm}_{group_size}.json"
    summary = qad_cli_main(
        [
            "--dry-run",
            "--arm",
            arm,
            "--distill-loss",
            distill_loss,
            "--group-size",
            str(group_size),
            "--export-dir",
            str(export_dir),
            "--out-summary",
            str(summary_file),
        ]
    )
    assert summary["status"] == "DRY_RUN_PASS"
    assert summary["arm"] == arm
    assert summary["distill_loss"] == distill_loss
    assert summary["grid_config"]["group_size"] == group_size
    assert summary["grid_config"]["bits"] == 4
    assert summary["grid_config"]["symmetric"] is False
    assert summary["grid_config"]["preserve_vision_bf16"] is True
    assert summary["grid_config"]["preserve_router_gate_bf16"] is True
    if arm == "ptq_eval":
        assert summary["effective_num_steps"] == 0
    else:
        assert summary["effective_num_steps"] > 0
    assert summary_file.is_file()
    persisted = json.loads(summary_file.read_text(encoding="utf-8"))
    assert persisted["status"] == "DRY_RUN_PASS"


def test_cli_module_subprocess_and_sbatch_syntax_and_conventions(tmp_path: Path):
    # Verify `python -m g1.training.qad.qad_trainer --dry-run` works cleanly as a CLI entrypoint.
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "g1.training.qad.qad_trainer",
            "--dry-run",
            "--arm",
            "on_policy_qad",
            "--distill-loss",
            "reverse_kl",
            "--group-size",
            "64",
            "--export-dir",
            str(tmp_path / "cli_export"),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"CLI dry-run failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    parsed = json.loads(proc.stdout)
    assert parsed["status"] == "DRY_RUN_PASS"

    # Verify Perlmutter SBATCH launcher exists, is executable, passes `bash -n`, and follows conventions.
    assert SBATCH_PATH.is_file(), f"Missing {SBATCH_PATH}"
    assert os.access(SBATCH_PATH, os.X_OK), f"{SBATCH_PATH} must be executable (chmod +x)"

    syntax = subprocess.run(
        ["bash", "-n", str(SBATCH_PATH)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert syntax.returncode == 0, f"bash -n failed on {SBATCH_PATH}: {syntax.stderr}"

    script_text = SBATCH_PATH.read_text(encoding="utf-8")
    for required_token in (
        "#SBATCH --account=YOUR_NERSC_GPU_ACCOUNT",
        "#SBATCH --constraint=gpu&hbm80g",
        "#SBATCH --gpus-per-node=4",
        '--entrypoint ""',
        "CACHE_DIR=\"/tmp/qwen4-qad-",
        "USE_HUB_KERNELS=0",
        "nvidia-smi --query-gpu=",
        "-l 1",
        "sleep 5",
        "ptq_eval|static_qad|on_policy_qad",
        "torch.distributed.run",
        "--images-dir",
        "--ple-cache-path",
        "model.safetensors.index.json",
        "g1.training.qad.qad_trainer",
    ):
        assert required_token in script_text, f"Missing required Perlmutter convention {required_token!r}"


# ---------------------------------------------------------------------------
# 6. Native vLLM Marlin `compressed-tensors` W4A16 Export & Multimodal QAD
# ---------------------------------------------------------------------------


def test_classify_qwen4_quant_layer_real_qwen4_architecture_modules():
    cfg = MixedPrecisionGridConfig(bits=4, group_size=64, symmetric=False, integer_zero_point=True)

    # Strictly BF16-preserved sensitive Qwen4-35B-A3B modules (including HyperConnections, shared_expert_gate, small PLE ops).
    bf16_names = [
        "model.visual.blocks.0.attn.qkv.weight",
        "model.visual.merger.linear_fc1.weight",
        "model.language_model.embed_tokens.weight",
        "model.language_model.hyper_connection_mixer.hc_norm.weight",
        "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight",
        "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight",
        "model.language_model.layers.0.attn_hyper_connection.block_inject_weight.weight",
        "model.language_model.layers.0.mlp_hyper_connection.input_mix_weight_down_block_inject.weight",
        "model.language_model.layers.0.linear_attn.in_proj_qkv.weight",
        "model.language_model.layers.3.self_attn.q_proj.weight",
        "model.language_model.layers.0.mlp.gate.weight",
        "model.language_model.layers.0.mlp.shared_expert.gate_proj.weight",
        "model.language_model.layers.0.mlp.shared_expert_gate.weight",
        "model.language_model.layers.1.ple.conv1d.weight",
        "model.language_model.layers.1.ple.key_proj.weight",
        "model.language_model.layers.1.ple.value_proj.weight",
        "model.language_model.layers.1.ple.norm_conv.weight",
        "model.language_model.layers.1.ple.norm_key.weight",
        "model.language_model.layers.1.ple.norm_query.weight",
        "model.language_model.layers.1.ple.ple_embedding.layer_multipliers",
        "model.language_model.layers.1.ple.ple_embedding.ngram_heads_offsets",
        "model.language_model.layers.1.ple.ple_embedding.ngram_heads_vocab_sizes",
        "lm_head.weight",
        "mtp.fc.weight",
    ]
    for name in bf16_names:
        assert classify_qwen4_quant_layer(name, cfg) == "bf16_preserved", f"Expected bf16_preserved for {name}"

    # Host-RAM PLE ngram table shards -> w4_ple_table.
    for name in (
        "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight",
        "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_127.weight",
        "model.language_model.layers.1.engram.table.weight",
    ):
        assert classify_qwen4_quant_layer(name, cfg) == "w4_ple_table", f"Expected w4_ple_table for {name}"

    # Routed MoE experts (fused 3D & unfused 2D) -> w4_routed_expert.
    for name in (
        "model.language_model.layers.0.mlp.experts.gate_up_proj",
        "model.language_model.layers.0.mlp.experts.down_proj",
        "model.language_model.layers.39.mlp.experts.255.gate_proj.weight",
        "model.language_model.layers.39.mlp.experts.255.up_proj.weight",
        "model.language_model.layers.39.mlp.experts.255.down_proj.weight",
    ):
        assert classify_qwen4_quant_layer(name, cfg) == "w4_routed_expert", f"Expected w4_routed_expert for {name}"


@pytest.mark.parametrize("group_size", [64, 128])
def test_compressed_tensors_int4_packing_and_zero_ulp_marlin_parity(group_size: int):
    torch.manual_seed(123)

    # 1. Exact bit-level round-trip for packed_dim=1 (K) and packed_dim=0 (N), including bit-31 MSB = 0xF.
    q_u4_k = torch.randint(0, 16, (3, 16, 24), dtype=torch.uint8)
    q_u4_k[..., 7] = 15  # forces bit 31 = 1 (negative int32)
    packed_k = pack_compressed_tensors_int4(q_u4_k, packed_dim=1, signed_input=False)
    assert packed_k.dtype == torch.int32
    assert packed_k.shape == (3, 16, 3)
    assert torch.equal(unpack_compressed_tensors_int4(packed_k, packed_dim=1, as_signed=False), q_u4_k)

    q_u4_n = torch.randint(0, 16, (3, 16, 4), dtype=torch.uint8)
    q_u4_n[:, 7, :] = 15  # forces bit 31 = 1 along packed_dim=0
    packed_n = pack_compressed_tensors_int4(q_u4_n, packed_dim=0, signed_input=False)
    assert packed_n.dtype == torch.int32
    assert packed_n.shape == (3, 2, 4)
    assert torch.equal(unpack_compressed_tensors_int4(packed_n, orig_dim_size=16, packed_dim=0, as_signed=False), q_u4_n)

    # Signed [-8, 7] + offset 8 -> [0, 15] matches compressed_tensors.pack_to_int32 bit-for-bit!
    q_s4 = q_u4_k.to(torch.int8) - 8
    packed_s4 = pack_compressed_tensors_int4(q_s4, packed_dim=1, signed_input=True)
    assert torch.equal(packed_s4, packed_k)
    assert torch.equal(unpack_compressed_tensors_int4(packed_s4, packed_dim=1, as_signed=True), q_s4)

    # 2. Literal 0-ULP parity between FakeQuantW4A16MoEExperts (BF16 + integer_zero_point + QA-LoRA + scales)
    #    and vLLM Marlin `compressed-tensors` dequantization `(q_u4 - zp_u4) * scale_bf16` AND MLX bias formula!
    num_experts, inter, hidden = 4, 32, 128
    raw_mod = nn.Module()
    raw_mod.gate_up_proj = nn.Parameter(torch.randn(num_experts, 2 * inter, hidden, dtype=torch.bfloat16) * 0.25)
    raw_mod.down_proj = nn.Parameter(torch.randn(num_experts, hidden, inter if inter >= group_size else group_size, dtype=torch.bfloat16) * 0.25)
    grid_cfg = MixedPrecisionGridConfig(bits=4, group_size=group_size, symmetric=False, integer_zero_point=True)
    fq_mod = FakeQuantW4A16MoEExperts(
        raw_mod,
        group_size=group_size,
        symmetric=False,
        integer_zero_point=True,
        lora_rank=4,
        lora_alpha=8.0,
        learnable_scales=True,
        freeze_base_weight=True,
    )
    # Mutate QA-LoRA B and learned scales to simulate post-QAD trained state.
    with torch.no_grad():
        for qparam in fq_mod.quant_params.values():
            qparam.lora_B.normal_(std=0.05)
            qparam.scales.mul_(1.07)

    fq_weights = fq_mod.quantized_weights()
    for pname, w_fq in fq_weights.items():
        qparam = fq_mod.quant_params[pname]
        eff_w = qparam.effective_weight().detach()
        wp, ws, wz = quantize_expert_tensor_for_vllm(
            eff_w,
            group_size=group_size,
            symmetric=False,
            scales=qparam.scales.detach(),
        )
        assert wp.dtype == torch.int32
        assert ws.dtype == torch.bfloat16
        assert wz is not None and wz.dtype == torch.int32

        w_vllm = dequantize_compressed_tensors_w4a16(wp, ws, wz, symmetric=False, dtype=torch.bfloat16)
        assert torch.equal(w_vllm, w_fq.detach()), f"0-ULP mismatch between FakeQuant and vLLM Marlin on {pname}"

        # Also verify MLX 4-bit `q * scale + bias` with `bias = -zp * scale` matches 0-ULP!
        q_u4 = unpack_compressed_tensors_int4(wp, packed_dim=1, as_signed=False).to(torch.float32)
        zp_u4 = unpack_compressed_tensors_int4(wz, orig_dim_size=eff_w.shape[-2], packed_dim=0, as_signed=False).to(torch.float32)
        sc_f32 = ws.to(torch.float32)
        biases_mlx = -zp_u4 * sc_f32
        q_grp = q_u4.reshape(*eff_w.shape[:-1], eff_w.shape[-1] // group_size, group_size)
        w_mlx = (q_grp * sc_f32.unsqueeze(-1) + biases_mlx.unsqueeze(-1)).reshape_as(eff_w).to(torch.bfloat16)
        assert torch.equal(w_mlx, w_vllm), f"0-ULP mismatch between vLLM Marlin and MLX 4-bit on {pname}"


def _build_synthetic_sharded_qwen4_bf16_checkpoint(
    base_dir: Path,
    *,
    num_experts: int = 4,
    hidden: int = 128,
    inter: int = 128,
) -> dict[str, torch.Tensor]:
    """Create a realistic 3-shard BF16 Qwen4-35B-A3B checkpoint directory matching real Perlmutter key layout."""
    base_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(77)

    # Shard 1: 100% PLE ngram table shards (must be zero-copy symlinked!)
    shard1_tensors = {
        "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight": torch.randn(32, hidden, dtype=torch.bfloat16),
        "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_1.weight": torch.randn(32, hidden, dtype=torch.bfloat16),
    }
    # Shard 2: Mixed routed MoE experts + sensitive BF16 layers + small PLE I64 buffers (must be streamed & rewritten!)
    shard2_tensors = {
        "model.language_model.layers.0.mlp.experts.gate_up_proj": torch.randn(num_experts, 2 * inter, hidden, dtype=torch.bfloat16) * 0.2,
        "model.language_model.layers.0.mlp.experts.down_proj": torch.randn(num_experts, hidden, inter, dtype=torch.bfloat16) * 0.2,
        "model.language_model.layers.0.mlp.gate.weight": torch.randn(num_experts, hidden, dtype=torch.bfloat16) * 0.1,
        "model.language_model.layers.0.mlp.shared_expert.gate_proj.weight": torch.randn(inter, hidden, dtype=torch.bfloat16) * 0.1,
        "model.language_model.layers.0.mlp.shared_expert_gate.weight": torch.randn(1, hidden, dtype=torch.bfloat16) * 0.1,
        "model.language_model.layers.0.linear_attn.out_proj.weight": torch.randn(hidden, hidden, dtype=torch.bfloat16) * 0.1,
        "model.language_model.layers.0.attn_hyper_connection.block_inject_weight.weight": torch.randn(4, 4, dtype=torch.bfloat16),
        "model.language_model.layers.1.ple.conv1d.weight": torch.randn(hidden, 1, 4, dtype=torch.bfloat16),
        "model.language_model.layers.1.ple.ple_embedding.layer_multipliers": torch.tensor([1, 2, 3], dtype=torch.int64),
        "model.language_model.layers.1.ple.ple_embedding.ngram_heads_offsets": torch.arange(16, dtype=torch.int64),
        "model.language_model.layers.1.ple.ple_embedding.ngram_heads_vocab_sizes": torch.full((16,), 64, dtype=torch.int64),
    }
    # Shard 3: 100% BF16 non-expert sensitive layers (must be zero-copy symlinked!)
    shard3_tensors = {
        "model.visual.blocks.0.attn.qkv.weight": torch.randn(3 * hidden, hidden, dtype=torch.bfloat16) * 0.1,
        "model.language_model.layers.3.self_attn.q_proj.weight": torch.randn(hidden, hidden, dtype=torch.bfloat16) * 0.1,
        "model.language_model.embed_tokens.weight": torch.randn(64, hidden, dtype=torch.bfloat16) * 0.1,
        "lm_head.weight": torch.randn(64, hidden, dtype=torch.bfloat16) * 0.1,
    }

    s1_name = "model-00001-of-00003.safetensors"
    s2_name = "model-00002-of-00003.safetensors"
    s3_name = "model-00003-of-00003.safetensors"
    save_file(shard1_tensors, str(base_dir / s1_name))
    save_file(shard2_tensors, str(base_dir / s2_name))
    save_file(shard3_tensors, str(base_dir / s3_name))

    weight_map = {}
    for k in shard1_tensors:
        weight_map[k] = s1_name
    for k in shard2_tensors:
        weight_map[k] = s2_name
    for k in shard3_tensors:
        weight_map[k] = s3_name

    (base_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 12345}, "weight_map": weight_map}, indent=2),
        encoding="utf-8",
    )
    (base_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen4_moe",
                "architectures": ["Qwen4MoeForConditionalGeneration"],
                "text_config": {"hidden_size": hidden, "moe_intermediate_size": inter, "num_experts": num_experts},
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (base_dir / "encoding_qwen4.py").write_text("# dummy tokenizer support file\n", encoding="utf-8")
    (base_dir / "tokenizer.json").write_text('{"version": "1.0"}\n', encoding="utf-8")

    return {**shard1_tensors, **shard2_tensors, **shard3_tensors}


@pytest.mark.parametrize("group_size", [64, 128])
def test_export_streaming_vllm_w4a16_checkpoint_ptq_and_trained_qad_zero_ulp(
    group_size: int,
    tmp_path: Path,
):
    num_experts, hidden, inter = 4, 128, 128
    base_dir = tmp_path / f"base_qwen4_g{group_size}"
    orig_tensors = _build_synthetic_sharded_qwen4_bf16_checkpoint(
        base_dir,
        num_experts=num_experts,
        hidden=hidden,
        inter=inter,
    )
    grid_cfg = MixedPrecisionGridConfig(
        bits=4,
        group_size=group_size,
        symmetric=False,
        integer_zero_point=True,
    )

    # 1. Direct PTQ streaming export (via run_qad_pipeline arm="ptq_eval")
    ptq_dir = tmp_path / f"ptq_export_g{group_size}"
    ptq_cfg = Qwen4QADTrainConfig(
        arm="ptq_eval",
        model_path=str(base_dir),
        export_dir=str(ptq_dir),
        group_size=group_size,
        out_summary=str(tmp_path / f"ptq_summary_g{group_size}.json"),
    )
    ptq_summary = run_qad_pipeline(ptq_cfg, dry_run=False)
    assert ptq_summary["status"] == "PASS"
    assert ptq_summary["training"]["mode"] == "direct_streaming_vllm_w4a16_ptq"

    # Untouched PLE-only shard (00001), untouched BF16-only shard (00003), and support files are zero-copy symlinked!
    assert (ptq_dir / "model-00001-of-00003.safetensors").is_symlink()
    assert (ptq_dir / "model-00003-of-00003.safetensors").is_symlink()
    assert (ptq_dir / "encoding_qwen4.py").is_symlink()
    assert (ptq_dir / "tokenizer.json").is_symlink()
    assert not (ptq_dir / "model-00002-of-00003.safetensors").is_symlink()

    # Verify config.json quantization_config matches Perlmutter vllm-openai:qwen4 exact contract!
    out_cfg = json.loads((ptq_dir / "config.json").read_text(encoding="utf-8"))
    qcfg = out_cfg["quantization_config"]
    assert qcfg == build_vllm_compressed_tensors_quant_config(grid_cfg)
    assert qcfg["quant_method"] == "compressed-tensors"
    assert qcfg["format"] == "pack-quantized"
    assert qcfg["quantization_status"] == "compressed"
    assert "Linear" not in qcfg["config_groups"]["group_0"]["targets"]
    assert qcfg["config_groups"]["group_0"]["weights"]["group_size"] == group_size
    assert qcfg["config_groups"]["group_0"]["weights"]["symmetric"] is False

    # Verify rewritten shard 2 has per-expert unfused compressed-tensors keys + exact 0-ULP parity!
    shard2_out = load_file(str(ptq_dir / "model-00002-of-00003.safetensors"))
    assert "model.language_model.layers.0.mlp.experts.gate_up_proj" not in shard2_out
    assert "model.language_model.layers.0.mlp.experts.down_proj" not in shard2_out

    orig_gu = orig_tensors["model.language_model.layers.0.mlp.experts.gate_up_proj"]
    orig_dn = orig_tensors["model.language_model.layers.0.mlp.experts.down_proj"]
    for e in range(num_experts):
        for proj_name, ref_2d in (
            ("gate_proj", orig_gu[e, :inter, :]),
            ("up_proj", orig_gu[e, inter:, :]),
            ("down_proj", orig_dn[e]),
        ):
            pfx = f"model.language_model.layers.0.mlp.experts.{e}.{proj_name}"
            wp = shard2_out[f"{pfx}.weight_packed"]
            ws = shard2_out[f"{pfx}.weight_scale"]
            wzp = shard2_out[f"{pfx}.weight_zero_point"]
            wsh = shard2_out[f"{pfx}.weight_shape"]
            assert wp.dtype == torch.int32
            assert ws.dtype == torch.bfloat16
            assert wzp.dtype == torch.int32
            assert wsh.dtype == torch.int64 and wsh.tolist() == [int(ref_2d.shape[0]), int(ref_2d.shape[1])]
            q_ref, s_ref, z_ref = pack_w4a16_affine(
                ref_2d,
                group_size=group_size,
                symmetric=False,
                integer_zero_point=True,
                scale_dtype=torch.bfloat16,
            )
            w_ref = dequantize_w4a16_affine(q_ref, s_ref, z_ref, symmetric=False, dtype=torch.bfloat16)
            w_vllm = dequantize_compressed_tensors_w4a16(wp, ws, wzp, symmetric=False, dtype=torch.bfloat16)
            assert torch.equal(w_vllm, w_ref), f"PTQ 0-ULP mismatch on {pfx}"

    # Verify EVERY sensitive BF16 tensor in shard 2 was preserved untouched!
    for bf16_key in (
        "model.language_model.layers.0.mlp.gate.weight",
        "model.language_model.layers.0.mlp.shared_expert.gate_proj.weight",
        "model.language_model.layers.0.mlp.shared_expert_gate.weight",
        "model.language_model.layers.0.linear_attn.out_proj.weight",
        "model.language_model.layers.0.attn_hyper_connection.block_inject_weight.weight",
        "model.language_model.layers.1.ple.conv1d.weight",
        "model.language_model.layers.1.ple.ple_embedding.layer_multipliers",
    ):
        assert bf16_key in shard2_out
        assert torch.equal(shard2_out[bf16_key], orig_tensors[bf16_key])

    # 2. Trained Stage 8 QAD expert extraction + streaming export (`extract_trained_qad_experts_streaming`) -> 0-ULP!
    student_wrapper = nn.Module()
    student_wrapper.model = nn.Module()
    student_wrapper.model.language_model = nn.Module()
    student_wrapper.model.language_model.layers = nn.ModuleList([nn.Module()])
    student_wrapper.model.language_model.layers[0].mlp = nn.Module()
    raw_exp = nn.Module()
    raw_exp.gate_up_proj = nn.Parameter(orig_gu.clone())
    raw_exp.down_proj = nn.Parameter(orig_dn.clone())
    student_wrapper.model.language_model.layers[0].mlp.experts = raw_exp

    apply_mixed_precision_fake_quant(
        student_wrapper,
        grid_cfg,
        qa_lora_rank=4,
        qa_lora_alpha=8.0,
        learnable_scales=True,
        freeze_base_weight=True,
    )
    fq_exp = student_wrapper.model.language_model.layers[0].mlp.experts
    assert isinstance(fq_exp, FakeQuantW4A16MoEExperts)
    with torch.no_grad():
        for qp in fq_exp.quant_params.values():
            qp.lora_B.normal_(std=0.08)
            qp.scales.mul_(0.93)

    expected_trained_fq = fq_exp.quantized_weights()
    staging_dir = tmp_path / f"staging_g{group_size}"
    overrides = extract_trained_qad_experts_streaming(
        student_wrapper,
        staging_dir,
        grid_cfg=grid_cfg,
        rank=0,
    )
    assert len(overrides) == 2

    qad_export_dir = tmp_path / f"qad_export_g{group_size}"
    export_streaming_vllm_w4a16_checkpoint(
        base_dir,
        qad_export_dir,
        grid_cfg,
        trained_expert_weights=overrides,
    )
    qad_shard2 = load_file(str(qad_export_dir / "model-00002-of-00003.safetensors"))
    trained_gu = expected_trained_fq["gate_up_proj"].detach()
    trained_dn = expected_trained_fq["down_proj"].detach()
    for e in range(num_experts):
        for proj_name, exp_2d in (
            ("gate_proj", trained_gu[e, :inter, :]),
            ("up_proj", trained_gu[e, inter:, :]),
            ("down_proj", trained_dn[e]),
        ):
            pfx = f"model.language_model.layers.0.mlp.experts.{e}.{proj_name}"
            w_vllm = dequantize_compressed_tensors_w4a16(
                qad_shard2[f"{pfx}.weight_packed"],
                qad_shard2[f"{pfx}.weight_scale"],
                qad_shard2[f"{pfx}.weight_zero_point"],
                symmetric=False,
                dtype=torch.bfloat16,
            )
            assert torch.equal(w_vllm, exp_2d), f"Trained QAD 0-ULP mismatch on {pfx}"


def test_multimodal_qad_turn_loading_and_on_the_fly_forwarding(tmp_path: Path):
    from PIL import Image

    images_dir = tmp_path / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    sha_hex = "a" * 64
    img1 = images_dir / f"{sha_hex}.png"
    img2 = images_dir / "custom_screen.png"
    Image.new("RGB", (32, 32), color=(12, 34, 56)).save(img1)
    Image.new("RGB", (32, 32), color=(90, 80, 70)).save(img2)

    jsonl_path = tmp_path / "mm_trajectories.jsonl"
    row = {
        "episode_id": "ep_mm_0",
        "turns": [
            {
                "turn_id": "mm_t0",
                "prompt_token_ids": [5, 248056, 248056, 11],
                "output_token_ids": [20, 21, 22],
                "image_sha256s": [sha_hex],
            },
            {
                "turn_id": "mm_t1",
                "prompt_token_ids": [7, 248056, 13],
                "output_token_ids": [30, 31],
                "image_paths": ["custom_screen.png"],
            },
        ],
    }
    jsonl_path.write_text(json.dumps(row) + "\n", encoding="utf-8")

    class _MockProcessor:
        image_token_id = 248056

        def __init__(self) -> None:
            self.image_calls = 0

        def tokenizer(self, *args: Any, **kwargs: Any) -> Any:
            raise AssertionError("Text tokenizer MUST NEVER be called during exact-token QAD loading!")

        def image_processor(self, *, images: list[Any], return_tensors: str = "pt") -> dict[str, torch.Tensor]:
            assert return_tensors == "pt"
            self.image_calls += 1
            n = len(images)
            return {
                "pixel_values": torch.ones((n * 4, 12), dtype=torch.float32),
                "image_grid_thw": torch.tensor([[1, 2, 2]] * n, dtype=torch.long),
            }

    # 1. Pre-materialized load with processor + images_dir.
    proc = _MockProcessor()
    samples = load_qad_turn_samples_from_jsonl(jsonl_path, images_dir=images_dir, processor=proc)
    assert len(samples) == 2
    assert proc.image_calls == 2
    assert samples[0].image_paths == [str(img1)]
    assert samples[1].image_paths == [str(img2)]
    assert "pixel_values" in samples[0].extra_model_kwargs
    assert "image_grid_thw" in samples[0].extra_model_kwargs
    assert "mm_token_type_ids" in samples[0].extra_model_kwargs
    assert samples[0].extra_model_kwargs["mm_token_type_ids"].tolist() == [[0, 1, 1, 0, 0, 0, 0]]

    # 2. Lazy load (processor=None) -> on-the-fly materialization inside forward_qad_response_logits.
    lazy_samples = load_qad_turn_samples_from_jsonl(jsonl_path, images_dir=images_dir, processor=None)
    assert lazy_samples[0].extra_model_kwargs == {}
    assert lazy_samples[0].image_paths == [str(img1)]

    seen_kwargs: list[dict[str, Any]] = []

    class _MockMMModel(nn.Module):
        def __init__(self, vocab: int = 64) -> None:
            super().__init__()
            self.embed = nn.Embedding(260000, 8)
            self.head = nn.Linear(8, vocab, bias=False)

        def forward(
            self,
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor | None = None,
            pixel_values: torch.Tensor | None = None,
            image_grid_thw: torch.Tensor | None = None,
            mm_token_type_ids: torch.Tensor | None = None,
        ) -> SimpleNamespace:
            seen_kwargs.append(
                {
                    "input_ids": input_ids,
                    "pixel_values": pixel_values,
                    "image_grid_thw": image_grid_thw,
                    "mm_token_type_ids": mm_token_type_ids,
                }
            )
            return SimpleNamespace(logits=self.head(self.embed(input_ids)))

    mm_model = _MockMMModel()
    proc2 = _MockProcessor()
    logits = forward_qad_response_logits(
        mm_model,
        lazy_samples[0],
        torch.device("cpu"),
        processor=proc2,
        image_cache={},
    )
    assert logits.shape == (3, 64)
    assert proc2.image_calls == 1
    assert seen_kwargs[0]["pixel_values"] is not None
    assert seen_kwargs[0]["image_grid_thw"] is not None
    assert seen_kwargs[0]["mm_token_type_ids"] is not None
