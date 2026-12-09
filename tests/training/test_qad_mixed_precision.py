"""Unit tests for Stage 8 Mixed-Precision 4-Bit On-Policy QAD grid, STE, QA-LoRA, objective, and loop metrics."""
from __future__ import annotations

import math

import pytest
import torch
import torch.nn as nn

from g1.training.opd.objective import ReverseKLLoss, TopKTailJSDLoss, pack_teacher_topk
from g1.training.qad import (
    FakeQuantW4A16Linear,
    MixedPrecisionGridConfig,
    QADConfig,
    classify_qwen4_quant_layer,
    compute_qad_turn_loss,
    compute_repetition_loop_metrics,
    dequantize_w4a16_affine,
    estimate_mixed_precision_footprint,
    fake_quantize_w4a16_ste,
    pack_w4a16_affine,
)


@pytest.mark.parametrize("shape", [(32, 128), (16, 256), (4, 16, 128), (8, 12, 256)])
@pytest.mark.parametrize("group_size", [64, 128])
@pytest.mark.parametrize("symmetric", [False, True])
def test_bit_exact_forward_parity_2d_and_3d_moe(shape, group_size, symmetric):
    """fake_quantize_w4a16_ste must match dequantize_w4a16_affine(*pack_w4a16_affine(...)) bit-identically."""
    torch.manual_seed(42)
    w = torch.randn(shape, dtype=torch.float32) * 0.5
    # Inject edge-case groups: all-zero group, positive constant group, negative constant group.
    if w.ndim == 2:
        w[0, :group_size] = 0.0
        w[1, :group_size] = 2.75
        w[2, :group_size] = -1.25
    else:
        w[0, 0, :group_size] = 0.0
        w[1, 0, :group_size] = 3.25
        w[2, 0, :group_size] = -2.5

    q_int, scales, zeros = pack_w4a16_affine(w, group_size=group_size, symmetric=symmetric)
    assert q_int.shape == w.shape
    assert scales.shape == (*w.shape[:-1], w.shape[-1] // group_size)
    assert zeros.shape == scales.shape
    assert scales.dtype == torch.float32
    assert zeros.dtype == torch.float32

    if symmetric:
        assert q_int.dtype == torch.int8
        assert int(q_int.min().item()) >= -8
        assert int(q_int.max().item()) <= 7
        assert torch.equal(zeros, torch.zeros_like(zeros))
    else:
        assert q_int.dtype == torch.uint8
        assert int(q_int.min().item()) >= 0
        assert int(q_int.max().item()) <= 15

    w_dq = dequantize_w4a16_affine(q_int, scales, zeros, symmetric=symmetric)
    w_ste_auto = fake_quantize_w4a16_ste(w, group_size=group_size, symmetric=symmetric)
    w_ste_learn = fake_quantize_w4a16_ste(
        w, group_size=group_size, symmetric=symmetric, learnable_scales=scales.clone()
    )

    # Bit-for-bit equality (0 ULP drift!) on both on-the-fly and learnable-scale paths.
    assert torch.equal(w_ste_auto, w_dq)
    assert torch.equal(w_ste_learn, w_dq)

    # Constant and zero groups must reconstruct accurately without NaN/Inf.
    assert torch.isfinite(w_dq).all()
    if w.ndim == 2:
        assert torch.allclose(w_dq[0, :group_size], torch.zeros(group_size), atol=1e-7)
        if not symmetric:
            assert torch.allclose(w_dq[1, :group_size], torch.full((group_size,), 2.75), atol=1e-5)
            assert torch.allclose(w_dq[2, :group_size], torch.full((group_size,), -1.25), atol=1e-5)


def test_bfloat16_forward_parity_and_validation_errors():
    torch.manual_seed(11)
    w_bf16 = (torch.randn(16, 128) * 0.25).to(torch.bfloat16)
    q_int, scales, zeros = pack_w4a16_affine(w_bf16, group_size=64, symmetric=False)
    w_dq_bf16 = dequantize_w4a16_affine(q_int, scales, zeros, symmetric=False, dtype=torch.bfloat16)
    w_ste_bf16 = fake_quantize_w4a16_ste(w_bf16, group_size=64, symmetric=False)
    assert w_ste_bf16.dtype == torch.bfloat16
    assert torch.equal(w_ste_bf16, w_dq_bf16)

    # Non-multiple in_features, invalid group_size, and bad ranks must fail closed.
    with pytest.raises(ValueError, match="multiple of group_size"):
        pack_w4a16_affine(torch.randn(8, 100), group_size=64)
    with pytest.raises(ValueError, match="group_size"):
        pack_w4a16_affine(torch.randn(8, 128), group_size=32)
    with pytest.raises(ValueError, match="Expected 2D"):
        pack_w4a16_affine(torch.randn(128), group_size=64)
    with pytest.raises(ValueError, match="learnable_scales shape"):
        fake_quantize_w4a16_ste(torch.randn(8, 128), group_size=64, learnable_scales=torch.ones(8, 4))


@pytest.mark.parametrize("shape", [(16, 128), (4, 8, 128)])
@pytest.mark.parametrize("symmetric", [False, True])
def test_ste_exact_gradients_weights_and_learnable_scales(shape, symmetric):
    """Verify exact STE identity gradients into weights and LSQ gradients into learnable scales."""
    torch.manual_seed(7)
    w_base = torch.randn(shape, dtype=torch.float32) * 0.6
    upstream = torch.randn(shape, dtype=torch.float32)

    # 1. On-the-fly scales: exact identity STE dL/dw == upstream.
    w1 = w_base.clone().requires_grad_(True)
    y1 = fake_quantize_w4a16_ste(w1, group_size=64, symmetric=symmetric)
    (y1 * upstream).sum().backward()
    assert w1.grad is not None
    assert torch.equal(w1.grad, upstream)

    # 2. Learnable scales: exact STE into weights + exact analytical LSQ gradient into scales.
    _, init_scales, init_zeros = pack_w4a16_affine(w_base, group_size=64, symmetric=symmetric)
    w2 = w_base.clone().requires_grad_(True)
    s2 = init_scales.clone().requires_grad_(True)
    y2 = fake_quantize_w4a16_ste(w2, group_size=64, symmetric=symmetric, learnable_scales=s2)
    (y2 * upstream).sum().backward()

    assert w2.grad is not None and torch.isfinite(w2.grad).all()
    assert s2.grad is not None and torch.isfinite(s2.grad).all()
    # All elements are inside the quantization range at init_scales -> exact weight STE = upstream.
    assert torch.allclose(w2.grad, upstream, atol=1e-6, rtol=1e-6)
    # Scale gradients are strictly non-zero and match exact analytical LSQ derivative sum(c * (q - u)).
    assert (s2.grad.abs() > 0).all()

    num_groups = shape[-1] // 64
    w_grp = w_base.reshape(*shape[:-1], num_groups, 64)
    c_grp = upstream.reshape(*shape[:-1], num_groups, 64)
    if symmetric:
        u = w_grp / init_scales.unsqueeze(-1)
        q = torch.clamp(torch.round(u), -8.0, 7.0)
    else:
        u = (w_grp - w_grp.amin(dim=-1, keepdim=True)) / init_scales.unsqueeze(-1)
        q = torch.clamp(torch.round(u), 0.0, 15.0)
    expected_s_grad = (c_grp * (q - u)).sum(dim=-1)
    assert torch.allclose(s2.grad, expected_s_grad, atol=1e-5, rtol=1e-5)

    # 3. Shrunk scales cause clipping -> clipped weights get zero weight grad, non-zero scale grad.
    w3 = w_base.clone().requires_grad_(True)
    s3 = (init_scales * 0.5).detach().clone().requires_grad_(True)
    y3 = fake_quantize_w4a16_ste(w3, group_size=64, symmetric=symmetric, learnable_scales=s3)
    loss3 = 0.5 * ((y3 - w_base) ** 2).sum()
    loss3.backward()
    assert w3.grad is not None and (w3.grad == 0).any()
    assert s3.grad is not None and torch.isfinite(s3.grad).all()
    assert s3.grad.abs().sum().item() > 0.0

    # 4. Affine all-negative clipped group must produce negative dL/ds (gradient descent increases scale).
    if not symmetric:
        w_neg = torch.linspace(-10.0, -8.0, 64).unsqueeze(0)
        s_too_small = torch.tensor([[0.10]], requires_grad=True)  # exact range/15 = 0.1333
        y_neg = fake_quantize_w4a16_ste(w_neg, group_size=64, symmetric=False, learnable_scales=s_too_small)
        (0.5 * ((y_neg - w_neg) ** 2).sum()).backward()
        assert s_too_small.grad is not None
        assert s_too_small.grad.item() < -1.0


def test_fake_quant_w4a16_linear_qalora_gradients_and_export_parity():
    """Verify FakeQuantW4A16Linear QA-LoRA zero-init parity, gradients, frozen-base mode, and export."""
    torch.manual_seed(19)
    base_linear = nn.Linear(128, 32, bias=True)
    x = torch.randn(5, 128)

    # Wrap with QA-LoRA + learnable scales + frozen base weights (low-VRAM Stage 8 mode).
    fq = FakeQuantW4A16Linear.from_linear(
        base_linear,
        group_size=64,
        symmetric=False,
        learnable_scales=True,
        lora_rank=4,
        lora_alpha=8.0,
        freeze_base_weight=True,
    )
    assert not fq.weight.requires_grad
    assert fq.bias is not None and not fq.bias.requires_grad
    assert fq.scales is not None and fq.scales.requires_grad
    assert fq.lora_A is not None and fq.lora_A.shape == (4, 2) and fq.lora_A.requires_grad
    assert fq.lora_B is not None and fq.lora_B.shape == (32, 4) and fq.lora_B.requires_grad

    # Step 0 (lora_B == 0): bit-exact match to direct packed+dequantized base weights.
    q0, s0, z0 = pack_w4a16_affine(base_linear.weight, group_size=64, symmetric=False)
    w0_dq = dequantize_w4a16_affine(q0, s0, z0, symmetric=False)
    assert torch.equal(fq.quantized_weight().detach(), w0_dq)

    # Step 0 backward: lora_B and scales get non-zero gradients; base weight stays frozen (grad is None).
    opt = torch.optim.Adam([p for p in fq.parameters() if p.requires_grad], lr=5e-2)
    target = torch.randn(5, 32)
    loss0 = ((fq(x) - target) ** 2).mean()
    loss0.backward()
    assert fq.weight.grad is None
    assert fq.scales.grad is not None and fq.scales.grad.abs().sum().item() > 0.0
    assert fq.lora_B.grad is not None and fq.lora_B.grad.abs().sum().item() > 0.0
    opt.step()
    opt.zero_grad()

    # Step 1 backward (now lora_B != 0): BOTH lora_A and lora_B AND scales get non-zero gradients!
    loss1 = ((fq(x) - target) ** 2).mean()
    loss1.backward()
    assert fq.weight.grad is None
    assert fq.lora_A.grad is not None and fq.lora_A.grad.abs().sum().item() > 0.0
    assert fq.lora_B.grad is not None and fq.lora_B.grad.abs().sum().item() > 0.0
    assert fq.scales.grad is not None and fq.scales.grad.abs().sum().item() > 0.0
    opt.step()

    # After QA-LoRA + scale updates, export_packed() MUST match forward quantized_weight() bit-identically!
    q_exp, s_exp, z_exp = fq.export_packed()
    w_exp = dequantize_w4a16_affine(q_exp, s_exp, z_exp, symmetric=False)
    assert torch.equal(fq.quantized_weight().detach(), w_exp)

    # Verify QA-LoRA affine lossless fold: with fixed scales, group-constant delta preserves q_int!
    fq_fixed_s = FakeQuantW4A16Linear.from_linear(
        base_linear,
        group_size=64,
        symmetric=False,
        learnable_scales=False,
        lora_rank=4,
        lora_alpha=4.0,
        freeze_base_weight=True,
    )
    q_before, s_before, z_before = fq_fixed_s.export_packed()
    with torch.no_grad():
        fq_fixed_s.lora_B.fill_(0.25)
    q_after, s_after, z_after = fq_fixed_s.export_packed()
    assert torch.equal(q_before, q_after)
    assert torch.allclose(s_before, s_after, atol=1e-6)
    delta_grp = fq_fixed_s.qa_lora_group_delta()
    assert delta_grp is not None
    assert torch.allclose(z_after, z_before - delta_grp / s_before, atol=1e-5)


def test_mixed_precision_config_invariants_and_layer_classification():
    """Verify fail-closed invariants: Vision and MoE router gate ALWAYS stay BF16."""
    cfg = MixedPrecisionGridConfig()
    cfg.validate()

    # Hard invariants must raise ValueError.
    with pytest.raises(ValueError, match="preserve_vision_bf16"):
        MixedPrecisionGridConfig(preserve_vision_bf16=False).validate()
    with pytest.raises(ValueError, match="preserve_router_gate_bf16"):
        MixedPrecisionGridConfig(preserve_router_gate_bf16=False).validate()
    with pytest.raises(ValueError, match="bits"):
        MixedPrecisionGridConfig(bits=8).validate()
    with pytest.raises(ValueError, match="group_size"):
        MixedPrecisionGridConfig(group_size=32).validate()

    # classify_qwen4_quant_layer must also fail closed on unvalidated invalid configs.
    with pytest.raises(ValueError, match="preserve_vision_bf16"):
        classify_qwen4_quant_layer("model.visual.blocks.0.attn.qkv", MixedPrecisionGridConfig(preserve_vision_bf16=False))
    with pytest.raises(ValueError, match="preserve_router_gate_bf16"):
        classify_qwen4_quant_layer("model.layers.0.mlp.gate", MixedPrecisionGridConfig(preserve_router_gate_bf16=False))

    # Vision encoder & projector -> ALWAYS bf16_preserved (even with adversarial expert naming).
    for name in (
        "visual.blocks.0.attn.qkv",
        "model.visual.blocks.26.mlp.linear_fc1",
        "model.visual.merger.mlp.0",
        "vision_tower.blocks.1.mlp.fc2",
        "mmproj.linear_1",
        "model.visual.blocks.0.mlp.experts.0.gate_proj",
    ):
        assert classify_qwen4_quant_layer(name, cfg) == "bf16_preserved", name

    # MoE router gate & shared expert gate -> ALWAYS bf16_preserved.
    for name in (
        "model.layers.0.mlp.gate",
        "model.language_model.layers.19.mlp.gate",
        "model.layers.5.mlp.gate.weight",
        "model.layers.5.block_sparse_moe.gate",
        "model.layers.5.mlp.router",
        "model.layers.5.mlp.shared_expert_gate",
    ):
        assert classify_qwen4_quant_layer(name, cfg) == "bf16_preserved", name

    # Shared expert, DeltaNet, Attention, LM head, embeddings, norms, MTP -> bf16_preserved.
    for name in (
        "model.layers.0.mlp.shared_expert.gate_proj",
        "model.layers.0.mlp.shared_expert.up_proj",
        "model.layers.0.mlp.shared_expert.down_proj",
        "model.layers.0.mlp.shared_experts.down_proj",
        "model.layers.0.linear_attn.in_proj_qkvz",
        "model.layers.0.linear_attn.out_proj",
        "model.layers.3.self_attn.q_proj",
        "model.layers.3.self_attn.o_proj",
        "lm_head",
        "model.embed_tokens",
        "model.layers.0.input_layernorm",
        "mtp.layers.0.mlp.experts.0.gate_proj",
    ):
        assert classify_qwen4_quant_layer(name, cfg) == "bf16_preserved", name

    # Routed MoE experts (individual & fused 3D) -> w4_routed_expert.
    for name in (
        "model.layers.0.mlp.experts.0.gate_proj",
        "model.layers.0.mlp.experts.127.up_proj",
        "model.layers.39.mlp.experts.255.down_proj",
        "model.language_model.layers.12.mlp.experts.gate_up_proj",
        "model.language_model.layers.12.mlp.experts.down_proj",
        "base_model.model.model.layers.4.mlp.experts.7.gate_proj.base_layer",
    ):
        assert classify_qwen4_quant_layer(name, cfg) == "w4_routed_expert", name

    # Layer-2 PLE / Engram table -> w4_ple_table.
    for name in (
        "model.layers.2.engram.table",
        "model.language_model.layers.2.engram.embeddings",
        "model.engram_table",
        "model.layers.2.ple.table",
        "model.ple_embeddings",
        "model.per_layer_embedding",
    ):
        assert classify_qwen4_quant_layer(name, cfg) == "w4_ple_table", name

    # Non-PLE words containing "ple" and unknown/dense layers must fail-closed to bf16_preserved!
    for name in (
        "model.layers.0.example_proj",
        "model.layers.0.simple_gate_proj",
        "model.layers.0.mlp.gate_proj",
        "custom.unknown.module",
    ):
        assert classify_qwen4_quant_layer(name, cfg) == "bf16_preserved", name

    # Disabling routed experts or PLE quantization cleanly falls back to bf16_preserved.
    cfg_no_exp = MixedPrecisionGridConfig(quantize_routed_experts=False)
    assert classify_qwen4_quant_layer("model.layers.0.mlp.experts.0.gate_proj", cfg_no_exp) == "bf16_preserved"
    assert classify_qwen4_quant_layer("model.layers.2.engram.table", cfg_no_exp) == "w4_ple_table"

    cfg_no_ple = MixedPrecisionGridConfig(quantize_ple_table=False)
    assert classify_qwen4_quant_layer("model.layers.2.engram.table", cfg_no_ple) == "bf16_preserved"
    assert classify_qwen4_quant_layer("model.layers.0.mlp.experts.0.gate_proj", cfg_no_ple) == "w4_routed_expert"


def test_estimate_mixed_precision_footprint_matches_qwen4_budget():
    fp64 = estimate_mixed_precision_footprint(group_size=64)
    assert math.isclose(fp64["effective_bits_per_quant_param"], 4.5, abs_tol=1e-9)
    assert math.isclose(fp64["bf16_gpu_gb"], 72.7, abs_tol=1e-6)
    assert math.isclose(fp64["bf16_ram_gb"], 41.0, abs_tol=1e-6)
    assert math.isclose(fp64["w4_sensitive_gpu_gb"], 8.3, abs_tol=1e-6)
    assert math.isclose(fp64["w4_gpu_gb"], 26.4125, abs_tol=1e-4)
    assert math.isclose(fp64["w4_ram_gb"], 11.53125, abs_tol=1e-4)
    assert 24.0 < fp64["w4_gpu_gib"] < 25.5
    assert 10.5 < fp64["w4_ram_gib"] < 11.2
    assert fp64["gpu_compression_ratio"] > 2.7
    assert fp64["ram_compression_ratio"] > 3.5

    fp128 = estimate_mixed_precision_footprint(group_size=128)
    assert math.isclose(fp128["effective_bits_per_quant_param"], 4.25, abs_tol=1e-9)
    assert math.isclose(fp128["w4_gpu_gb"], 25.40625, abs_tol=1e-4)
    assert math.isclose(fp128["w4_ram_gb"], 10.890625, abs_tol=1e-4)
    assert fp128["w4_gpu_gb"] < fp64["w4_gpu_gb"]
    assert fp128["w4_ram_gb"] < fp64["w4_ram_gb"]

    with pytest.raises(ValueError, match="group_size"):
        estimate_mixed_precision_footprint(group_size=32)
    with pytest.raises(ValueError, match="non-negative"):
        estimate_mixed_precision_footprint(routed_expert_params=-1)


def test_qad_config_and_hybrid_objective_reuses_opd_exactly():
    """Verify QADConfig validation and exact numerical match against g1.training.opd.objective."""
    QADConfig().validate()
    for arm in ("ptq_eval", "static_qad", "on_policy_qad"):
        for loss_name in ("reverse_kl", "jsd_0.5", "hybrid_rkl_jsd"):
            QADConfig(arm=arm, distill_loss=loss_name).validate()

    with pytest.raises(ValueError, match="arm"):
        QADConfig(arm="invalid").validate()
    with pytest.raises(ValueError, match="distill_loss"):
        QADConfig(distill_loss="ce_loss").validate()
    with pytest.raises(ValueError, match="topk"):
        QADConfig(topk=0).validate()
    with pytest.raises(ValueError, match="tau"):
        QADConfig(tau=0.0).validate()
    with pytest.raises(ValueError, match="rkl_weight"):
        QADConfig(rkl_weight=1.5).validate()

    torch.manual_seed(123)
    L, V, K = 10, 48, 12
    teacher_logits = torch.randn(L, V)
    student_logits = torch.randn(L, V, requires_grad=True)
    target_ids = torch.randint(0, V, (L,))
    targets = pack_teacher_topk(teacher_logits, target_ids, k=K, tau=1.0)

    rkl_ref = ReverseKLLoss().compute_turn_loss(student_logits, targets)
    jsd_ref = TopKTailJSDLoss(beta=0.5).compute_turn_loss(student_logits, targets)

    out_rkl = compute_qad_turn_loss(student_logits, targets, QADConfig(distill_loss="reverse_kl", topk=K))
    out_jsd = compute_qad_turn_loss(student_logits, targets, QADConfig(distill_loss="jsd_0.5", topk=K))
    out_hyb = compute_qad_turn_loss(
        student_logits, targets, QADConfig(distill_loss="hybrid_rkl_jsd", topk=K, rkl_weight=0.7)
    )

    assert torch.allclose(out_rkl.loss, rkl_ref.loss, atol=1e-7)
    assert torch.allclose(out_jsd.loss, jsd_ref.loss, atol=1e-7)
    expected_hyb = 0.7 * rkl_ref.loss + 0.3 * jsd_ref.loss
    assert torch.allclose(out_hyb.loss, expected_hyb, atol=1e-6)
    assert math.isclose(out_hyb.mean_jsd, float(out_hyb.loss.item()), rel_tol=1e-6, abs_tol=1e-6)

    # Temperature mismatch must fail closed.
    with pytest.raises(ValueError, match="Temperature mismatch"):
        compute_qad_turn_loss(student_logits, targets, QADConfig(tau=1.5))


class _ToyTeacherNet(nn.Module):
    def __init__(self, d_model: int = 128, vocab_size: int = 48):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_model, bias=True)
        self.fc2 = nn.Linear(d_model, d_model, bias=True)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.nn.functional.gelu(self.fc1(x))
        h = torch.nn.functional.gelu(self.fc2(h))
        return self.lm_head(h)


class _ToyFakeQuantStudentNet(nn.Module):
    """Simulates mixed-precision QAD: W4A16 routed expert MLPs (fc1/fc2) + BF16/FP32 lm_head."""

    def __init__(self, teacher: _ToyTeacherNet, *, group_size: int = 64, lora_rank: int = 8):
        super().__init__()
        self.fc1 = FakeQuantW4A16Linear.from_linear(
            teacher.fc1,
            group_size=group_size,
            symmetric=False,
            learnable_scales=True,
            lora_rank=lora_rank,
            lora_alpha=float(lora_rank),
            freeze_base_weight=False,
        )
        self.fc2 = FakeQuantW4A16Linear.from_linear(
            teacher.fc2,
            group_size=group_size,
            symmetric=False,
            learnable_scales=True,
            lora_rank=lora_rank,
            lora_alpha=float(lora_rank),
            freeze_base_weight=False,
        )
        # Preserve lm_head in full precision, matching MixedPrecisionGridConfig.
        self.lm_head = nn.Linear(teacher.lm_head.in_features, teacher.lm_head.out_features, bias=True)
        with torch.no_grad():
            self.lm_head.weight.copy_(teacher.lm_head.weight)
            self.lm_head.bias.copy_(teacher.lm_head.bias)
        self.lm_head.weight.requires_grad_(False)
        self.lm_head.bias.requires_grad_(False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.nn.functional.gelu(self.fc1(x))
        h = torch.nn.functional.gelu(self.fc2(h))
        return self.lm_head(h)


@pytest.mark.parametrize("distill_loss", ["reverse_kl", "jsd_0.5", "hybrid_rkl_jsd"])
def test_end_to_end_toy_qad_monotonically_reduces_divergence(distill_loss):
    """A 4-bit fake-quant student trained with QAD monotonically reduces Reverse-KL / JSD toward frozen teacher."""
    torch.manual_seed(2026)
    L, d_model, vocab_size = 24, 128, 48
    teacher = _ToyTeacherNet(d_model=d_model, vocab_size=vocab_size).eval()
    # Heavy-tailed channel outliers (realistic MoE routed experts) create a clear initial PTQ gap.
    with torch.no_grad():
        teacher.fc1.weight.mul_(2.0)
        teacher.fc1.weight[:, 0] *= 8.0
        teacher.fc1.weight[:, 64] *= 8.0
        teacher.fc2.weight.mul_(2.0)
        teacher.fc2.weight[:, 0] *= 8.0
        teacher.fc2.weight[:, 64] *= 8.0
        teacher.lm_head.weight.mul_(2.0)

    x = torch.randn(L, d_model)
    with torch.no_grad():
        teacher_logits = teacher(x)
        target_ids = torch.argmax(teacher_logits, dim=-1)
        teacher_targets = pack_teacher_topk(teacher_logits, target_ids, k=16, tau=1.0)

    student = _ToyFakeQuantStudentNet(teacher, group_size=64, lora_rank=8)
    cfg = QADConfig(arm="on_policy_qad", distill_loss=distill_loss, topk=16, tau=1.0, rkl_weight=0.7)
    weight_params = [
        p for n, p in student.named_parameters() if p.requires_grad and not n.endswith(".scales")
    ]
    scale_params = [
        p for n, p in student.named_parameters() if p.requires_grad and n.endswith(".scales")
    ]
    optimizer = torch.optim.Adam(
        [
            {"params": weight_params, "lr": 3e-4},
            {"params": scale_params, "lr": 1.5e-5},
        ]
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=30, eta_min=1e-6)

    history: list[float] = []
    for _ in range(30):
        optimizer.zero_grad()
        out = compute_qad_turn_loss(student(x), teacher_targets, cfg)
        assert torch.isfinite(out.loss)
        history.append(float(out.loss.item()))
        out.loss.backward()
        optimizer.step()
        scheduler.step()

    # Substantial initial PTQ gap reduced by >80% with strictly monotonic 5-step window descent.
    assert history[0] > 5e-3, f"Expected non-trivial initial PTQ divergence, got {history[0]}"
    assert history[-1] < history[0] * 0.20, (
        f"Expected QAD ({distill_loss}) to cut divergence by >80%, got {history[0]:.5f} -> {history[-1]:.5f}"
    )
    window_means = [sum(history[i : i + 5]) / 5.0 for i in range(0, 30, 5)]
    for prev, curr in zip(window_means, window_means[1:]):
        assert curr < prev, f"Expected strictly monotonic QAD descent across windows, got {window_means}"

    # Exported packed W4A16 weights must reproduce the trained fake-quant student's loss bit-identically!
    with torch.no_grad():
        q1, s1, z1 = student.fc1.export_packed()
        q2, s2, z2 = student.fc2.export_packed()
        w1_exp = dequantize_w4a16_affine(q1, s1, z1, symmetric=False)
        w2_exp = dequantize_w4a16_affine(q2, s2, z2, symmetric=False)
        h1 = torch.nn.functional.gelu(torch.nn.functional.linear(x, w1_exp, student.fc1.bias))
        h2 = torch.nn.functional.gelu(torch.nn.functional.linear(h1, w2_exp, student.fc2.bias))
        exported_logits = student.lm_head(h2)
        exported_out = compute_qad_turn_loss(exported_logits, teacher_targets, cfg)
        student_out = compute_qad_turn_loss(student(x), teacher_targets, cfg)
    assert math.isclose(exported_out.mean_jsd, student_out.mean_jsd, rel_tol=1e-6, abs_tol=1e-7)


def test_repetition_loop_metrics_separates_normal_vs_collapse_traces():
    """Verify repetition-loop detector cleanly separates normal turns from looping / runaway <think>."""
    think_end = 248069

    # 1. Concise normal turn: 40 unique reasoning tokens + </think> + 20 unique action tokens.
    normal_tokens = list(range(100, 140)) + [think_end] + list(range(200, 220))
    m_norm = compute_repetition_loop_metrics(normal_tokens, think_end_token_id=think_end, ngram=8)
    assert m_norm["total_tokens"] == 61
    assert m_norm["think_tokens"] == 40
    assert m_norm["has_closed_think"] is True
    assert math.isclose(m_norm["unique_ngram_ratio"], 1.0, abs_tol=1e-9)
    assert math.isclose(m_norm["repeated_ngram_frac"], 0.0, abs_tol=1e-9)
    assert m_norm["is_loop_collapse"] is False

    # 2. Looping 4-bit <think> collapse: 12-token reasoning motif repeated 10 times before </think>.
    motif = list(range(500, 512))
    loop_tokens = motif * 10 + [think_end] + list(range(900, 910))
    m_loop = compute_repetition_loop_metrics(loop_tokens, think_end_token_id=think_end, ngram=8)
    assert m_loop["total_tokens"] == 131
    assert m_loop["think_tokens"] == 120
    assert m_loop["has_closed_think"] is True
    assert m_loop["repeated_ngram_frac"] >= 0.75
    assert math.isclose(m_loop["unique_ngram_ratio"] + m_loop["repeated_ngram_frac"], 1.0, abs_tol=1e-9)
    assert m_loop["is_loop_collapse"] is True

    # 3. Unclosed runaway <think> (>2048 unique tokens, no </think>) -> flagged as collapse even without repeats.
    runaway_tokens = list(range(1000, 1000 + 2100))
    m_runaway = compute_repetition_loop_metrics(runaway_tokens, think_end_token_id=think_end, ngram=8)
    assert m_runaway["total_tokens"] == 2100
    assert m_runaway["think_tokens"] == 2100
    assert m_runaway["has_closed_think"] is False
    assert math.isclose(m_runaway["repeated_ngram_frac"], 0.0, abs_tol=1e-9)
    assert m_runaway["is_loop_collapse"] is True

    # 4. Long but closed non-repeating <think> (2100 tokens + </think> + 10 action tokens) -> NOT collapse.
    long_valid_tokens = list(range(1000, 1000 + 2100)) + [think_end] + list(range(5000, 5010))
    m_long_valid = compute_repetition_loop_metrics(long_valid_tokens, think_end_token_id=think_end, ngram=8)
    assert m_long_valid["has_closed_think"] is True
    assert m_long_valid["think_tokens"] == 2100
    assert m_long_valid["is_loop_collapse"] is False

    # 5. Short (< ngram), empty, and 1D Tensor inputs.
    m_empty = compute_repetition_loop_metrics([], think_end_token_id=think_end, ngram=8)
    assert m_empty == {
        "total_tokens": 0,
        "think_tokens": 0,
        "has_closed_think": False,
        "unique_ngram_ratio": 1.0,
        "repeated_ngram_frac": 0.0,
        "is_loop_collapse": False,
    }
    m_tensor = compute_repetition_loop_metrics(torch.tensor(normal_tokens, dtype=torch.long))
    assert m_tensor == m_norm

    with pytest.raises(ValueError, match="ngram"):
        compute_repetition_loop_metrics(normal_tokens, ngram=0)
