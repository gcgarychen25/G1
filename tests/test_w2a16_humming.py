"""Unit tests for Stage 10 Extreme 2-Bit (W2A16) Hadamard + Lloyd-Max + Hybrid Optimizer + Humming Exporter."""
from __future__ import annotations

import json
import math
from pathlib import Path

from safetensors.torch import save_file as safetensors_save_file
import torch
import torch.nn as nn

from g1.training.qad.w2a16_humming import (
    FakeQuantW2A16HadamardMoEExperts,
    FakeQuantW2A16HadamardTensor3D,
    W2A16HybridOptimizer,
    _bf16_stochastic_round_,
    apply_w2a16_hadamard_fake_quant,
    build_vllm_humming_w2a16_quant_config,
    dequantize_w2a16_humming,
    export_streaming_vllm_humming_w2a16_checkpoint,
    fake_quantize_w2a16_ste,
    fwht_last_dim,
    is_bf16_recovery_param,
    lloyd_max_init_w2a16,
    pack_humming_uint2_lsb,
    unpack_humming_uint2_lsb,
)


def test_fwht_orthogonality_and_self_inverse() -> None:
    torch.manual_seed(0)
    x = torch.randn(8, 256, dtype=torch.float32)
    for blk in (32, 64, 128, 256):
        y = fwht_last_dim(x, blk)
        x_rec = fwht_last_dim(y, blk)
        assert torch.allclose(x, x_rec, atol=1e-5), f"FWHT not self-inverse for blk={blk}"
        assert torch.allclose(x.norm(dim=-1), y.norm(dim=-1), atol=1e-5), f"FWHT not norm-preserving for blk={blk}"


def test_pack_unpack_uint2_lsb_roundtrip() -> None:
    torch.manual_seed(1)
    q = torch.randint(0, 4, (4, 32, 128), dtype=torch.uint8)
    packed = pack_humming_uint2_lsb(q)
    assert packed.dtype == torch.int32
    assert packed.shape == (4, 32, 8)
    unpacked = unpack_humming_uint2_lsb(packed)
    assert torch.equal(q, unpacked)


def test_lloyd_max_beats_minmax_and_zero_ulp_train_to_export_parity() -> None:
    torch.manual_seed(2)
    # Heavy-tailed weight distribution with outliers (realistic MoE expert)
    w = torch.randn(4, 64, 128, dtype=torch.bfloat16) * 0.03
    w[:, :, 0] *= 8.0  # channel outlier
    w_rot = fwht_last_dim(w, 64)
    q_u8, s_bf16, z_bf16 = lloyd_max_init_w2a16(w_rot, group_size=64, iters=10)

    # Compare Lloyd-Max MSE vs naive MinMax on unrotated weights
    w_dq_lm = dequantize_w2a16_humming(q_u8, s_bf16, z_bf16, group_size=64, hadamard_block_size=64)
    mse_lm = ((w.float() - w_dq_lm) ** 2).mean().item()

    wg = w.float().reshape(4, 64, 2, 64)
    s_mm = ((wg.amax(-1, keepdim=True) - wg.amin(-1, keepdim=True)) / 3.0).clamp(min=1e-6)
    z_mm = -wg.amin(-1, keepdim=True) / s_mm
    q_mm = torch.clamp(torch.round(wg / s_mm + z_mm), 0.0, 3.0)
    w_dq_mm = ((q_mm - z_mm) * s_mm).reshape_as(w)
    mse_mm = ((w.float() - w_dq_mm) ** 2).mean().item()
    assert mse_lm < mse_mm * 0.65, f"Expected Hadamard+Lloyd-Max MSE ({mse_lm}) << MinMax MSE ({mse_mm})"

    # Verify 0-ULP parity between FakeQuantW2A16HadamardTensor3D.quantized_weight() and export_humming_packed()
    mod = FakeQuantW2A16HadamardTensor3D(w, group_size=64, hadamard_block_size=64)
    w_train_eff = mod.quantized_weight().float()
    wp, ws, wz = mod.export_humming_packed()
    w_export_eff = dequantize_w2a16_humming(
        unpack_humming_uint2_lsb(wp), ws, wz, group_size=64, hadamard_block_size=64
    ).to(torch.bfloat16).float()
    assert torch.equal(w_train_eff, w_export_eff), "Train forward != Exported Humming W2A16!"

    # Verify exact mathematical equivalence: x @ W_eff^T == (x @ H) @ W_q_rot^T
    x = torch.randn(5, 128, dtype=torch.bfloat16)
    y_train = x.float() @ w_train_eff[0].T
    x_h = fwht_last_dim(x, 64)
    w_q_rot = dequantize_w2a16_humming(unpack_humming_uint2_lsb(wp[0]), ws[0], wz[0], group_size=64, hadamard_block_size=0)
    y_humming = x_h @ w_q_rot.T
    assert torch.allclose(y_train, y_humming, atol=5e-3, rtol=1e-2)


def test_ste_gradients_and_stochastic_rounding_unbiased() -> None:
    torch.manual_seed(3)
    w = torch.randn(2, 32, 64, dtype=torch.bfloat16) * 0.05
    mod = FakeQuantW2A16HadamardTensor3D(w, group_size=64, hadamard_block_size=64)
    g_out = torch.randn_like(w)

    # Compare fused chunked autograd Function against reference eager autograd!
    out_fused = mod.quantized_weight()
    (out_fused * g_out).sum().backward()
    gw_f, gs_f, gz_f = mod.weight.grad.clone(), mod.scales.grad.clone(), mod.zeros.grad.clone()
    assert gw_f.abs().sum() > 0 and gs_f.abs().sum() > 0 and gz_f.abs().sum() > 0

    w_ref = mod.weight.detach().clone().requires_grad_(True)
    s_ref = mod.scales.detach().clone().requires_grad_(True)
    z_ref = mod.zeros.detach().clone().requires_grad_(True)
    out_ref = fwht_last_dim(fake_quantize_w2a16_ste(w_ref, s_ref, z_ref, group_size=64), 64).to(torch.bfloat16)
    assert torch.equal(out_fused.detach(), out_ref.detach()), "Fused forward != eager forward!"
    (out_ref * g_out).sum().backward()
    assert torch.allclose(gw_f.float(), w_ref.grad.float(), atol=1e-2, rtol=2e-2), "grad_w mismatch"
    assert torch.allclose(gs_f.float(), s_ref.grad.float(), atol=2e-2, rtol=3e-2), "grad_s mismatch"
    assert torch.allclose(gz_f.float(), z_ref.grad.float(), atol=1e-2, rtol=2e-2), "grad_z mismatch"

    # Verify BF16 stochastic rounding is unbiased for both positive and negative sub-ULP deltas
    for base_val in (0.05, -0.05):
        target = base_val + 2e-5  # far smaller than BF16 ULP (~2.4e-4 at 0.05)
        src = torch.full((200_000,), target, dtype=torch.float32)
        dst = torch.empty_like(src, dtype=torch.bfloat16)
        _bf16_stochastic_round_(dst, src)
        mean_val = dst.float().mean().item()
        assert abs(mean_val - target) < 5e-6, f"Biased SR for {base_val}: got {mean_val} vs {target}"


def test_sensitive_layer_freeze_and_streaming_humming_export(tmp_path: Path) -> None:
    # Check policy classification
    assert is_bf16_recovery_param("model.language_model.layers.0.mlp.shared_expert.gate_proj.weight")
    assert is_bf16_recovery_param("model.language_model.layers.0.linear_attn.out_proj.weight")
    assert is_bf16_recovery_param("model.language_model.layers.3.self_attn.q_proj.weight")
    assert not is_bf16_recovery_param("model.visual.blocks.0.attn.qkv.weight")
    assert not is_bf16_recovery_param("model.language_model.layers.0.mlp.gate.weight")
    assert not is_bf16_recovery_param("model.language_model.layers.0.mlp.shared_expert_gate.weight")
    assert not is_bf16_recovery_param("model.language_model.layers.1.ple.key_proj.weight")
    assert not is_bf16_recovery_param("lm_head.weight")
    assert not is_bf16_recovery_param("mtp.layers.0.self_attn.q_proj.weight")

    # End-to-end streaming Humming W2A16 checkpoint export on a tiny synthetic Qwen4-shaped checkpoint
    base_dir = tmp_path / "base"
    out_dir = tmp_path / "export"
    base_dir.mkdir()
    (base_dir / "config.json").write_text(json.dumps({"architectures": ["Qwen4MoeForConditionalGeneration"]}))
    shard_tensors = {
        "model.language_model.layers.0.mlp.experts.gate_up_proj": torch.randn(4, 128, 128, dtype=torch.bfloat16),
        "model.language_model.layers.0.mlp.experts.down_proj": torch.randn(4, 128, 64, dtype=torch.bfloat16),
        "model.language_model.layers.0.mlp.gate.weight": torch.randn(4, 128, dtype=torch.bfloat16),
        "model.visual.blocks.0.proj.weight": torch.randn(16, 16, dtype=torch.bfloat16),
    }
    safetensors_save_file(shard_tensors, str(base_dir / "model-00001-of-00001.safetensors"))
    (base_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": {k: "model-00001-of-00001.safetensors" for k in shard_tensors}})
    )

    manifest = export_streaming_vllm_humming_w2a16_checkpoint(
        base_dir, out_dir, group_size=64, hadamard_block_size=64, lloyd_max_iters=6
    )
    assert manifest["counts"]["quantized_expert_projections"] == 12  # 4 experts x (gate, up, down)
    assert manifest["counts"]["sensitive_layer_violations"] == 0
    assert abs(manifest["footprint"]["effective_bpp_routed_experts"] - 2.5) < 0.01

    cfg = json.loads((out_dir / "config.json").read_text())
    assert cfg["quantization_config"]["quant_method"] == "humming"
    assert cfg["quantization_config"]["b_dtype"] == "uint2"
    assert cfg["quantization_config"]["hadamard_block_size"] == 64
    assert cfg["quantization_config"]["is_fp_zero_point"] is True

    idx = json.loads((out_dir / "model.safetensors.index.json").read_text())
    wm = idx["weight_map"]
    assert "model.language_model.layers.0.mlp.experts.0.gate_proj.weight" in wm
    assert "model.language_model.layers.0.mlp.experts.0.gate_proj.weight_scale" in wm
    assert "model.language_model.layers.0.mlp.experts.0.gate_proj.zero_point" in wm
    assert "model.language_model.layers.0.mlp.gate.weight" in wm
    assert "model.visual.blocks.0.proj.weight" in wm


def test_hybrid_optimizer_reduces_loss_on_toy_moe() -> None:
    torch.manual_seed(7)

    class _ToyExperts(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.down_proj = nn.Parameter(torch.randn(2, 64, 64, dtype=torch.bfloat16) * 0.05)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.einsum("bi,oi->bo", x, self.down_proj[0])

    class _ToyModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.mlp = nn.Module()
            self.mlp.experts = _ToyExperts()
            self.mlp.shared_expert = nn.Linear(64, 64, bias=False, dtype=torch.bfloat16)
            self.mlp.gate = nn.Linear(64, 2, bias=False, dtype=torch.bfloat16)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.mlp.experts(x) + self.mlp.shared_expert(x)

    model = _ToyModel()
    x = torch.randn(4, 64, dtype=torch.bfloat16)
    with torch.no_grad():
        y_teacher = model(x).float().detach()

    audit = apply_w2a16_hadamard_fake_quant(model, group_size=64, hadamard_block_size=64, lloyd_max_iters=6)
    assert audit["wrapped_moe_modules"] == 1
    assert audit["sensitive_violations"] == 0
    assert not model.mlp.gate.weight.requires_grad
    assert model.mlp.shared_expert.weight.requires_grad

    opt = W2A16HybridOptimizer(model, expert_lr=2e-3, scale_lr=2e-3, zero_lr=5e-3, backbone_lr=2e-3)
    losses = []
    for _ in range(15):
        opt.zero_grad()
        pred = model(x).float()
        loss = ((pred - y_teacher) ** 2).mean()
        losses.append(loss.item())
        loss.backward()
        opt.clip_grad_norm_(1.0)
        opt.step()
    assert losses[-1] < losses[0] * 0.5, f"Expected hybrid optimizer to reduce loss sharply: {losses[0]:.4f} -> {losses[-1]:.4f}"


def test_atomic_rolling_checkpoint_save_and_resume(tmp_path):
    """Verify atomic rolling checkpoint writes COMPLETE.json and resumes weights bit-for-bit."""
    from g1.training.qad.w2a16_humming import (
        _load_latent_resume_into_fsdp2,
        save_latent_checkpoint_atomic,
    )

    torch.manual_seed(77)

    class _MiniModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.experts = nn.Module()
            self.experts.gate_up_proj = nn.Parameter(torch.randn(4, 128, 128, dtype=torch.bfloat16) * 0.05)
            self.experts.down_proj = nn.Parameter(torch.randn(4, 128, 64, dtype=torch.bfloat16) * 0.05)
            self.shared_expert = nn.Linear(128, 128, bias=False, dtype=torch.bfloat16)

    m1 = _MiniModel()
    apply_w2a16_hadamard_fake_quant(m1, group_size=64, hadamard_block_size=64, lloyd_max_iters=4)
    for mod in m1.modules():
        if hasattr(mod, "init_hadamard_and_lloyd_max_local"):
            mod.init_hadamard_and_lloyd_max_local()

    ckpt_dir = tmp_path / "rolling_ckpt"
    save_latent_checkpoint_atomic(m1, ckpt_dir, rank=0, step=40, probe_loss=0.0085)
    sentinel = json.loads((ckpt_dir / "COMPLETE.json").read_text())
    assert sentinel["step"] == 40
    assert sentinel["num_expert_files"] == 2
    assert (ckpt_dir / "bf16_recovery_weights.safetensors").is_file()
    assert not (tmp_path / ".rolling_ckpt.tmp").exists()

    # Create fresh model with different weights, resume, and verify exact match
    torch.manual_seed(99)
    m2 = _MiniModel()
    apply_w2a16_hadamard_fake_quant(m2, group_size=64, hadamard_block_size=64, lloyd_max_iters=4)
    res = _load_latent_resume_into_fsdp2(m2, ckpt_dir, device=torch.device("cpu"))
    assert res["latent_experts_loaded"] == 2
    assert res["bf16_recovery_loaded"] == 1
    assert torch.equal(m1.shared_expert.weight, m2.shared_expert.weight)
    for pname in ("gate_up_proj", "down_proj"):
        q1 = m1.experts.quant_params[pname]
        q2 = m2.experts.quant_params[pname]
        assert torch.equal(q1.weight.to(torch.bfloat16), q2.weight.to(torch.bfloat16))
        assert torch.equal(q1.scales.to(torch.bfloat16), q2.scales.to(torch.bfloat16))
        assert torch.equal(q1.zeros.to(torch.bfloat16), q2.zeros.to(torch.bfloat16))
