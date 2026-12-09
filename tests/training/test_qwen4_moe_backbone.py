"""Comprehensive CPU unit tests for Stage 7B/7C Qwen4-35B-A3B FSDP2 + PLE MoE Backbone."""
from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch
import warnings

from PIL import Image
import pytest
from safetensors.torch import load_file, save_file
import torch
import torch.nn as nn
import torch.nn.functional as F

from g1.training.qwen4_moe.fsdp2_runtime import (
    PLEOffloadReport,
    _materialize_non_ple_to_empty,
    apply_qwen4_fsdp2,
    build_exact_token_turn_tensors,
    compute_sequence_policy_entropy,
    gather_response_logprobs,
    load_lora_adapter_into_fsdp2,
    load_qwen4_fsdp2_model,
    load_safetensors_into_qwen4_fsdp2,
    save_fsdp2_lora_adapter,
    verify_ple_cpu_offload,
)
from g1.training.qwen4_moe.lora_targets import (
    PARAM_CATEGORIES,
    assert_safe_qwen4_lora_targets,
    classify_qwen4_param,
    discover_qwen4_lora_targets,
    is_ple_cpu_offload_param,
    is_ple_engram_module,
    split_qwen4_lora_targets,
    summarize_trainable_params,
)
from g1.training.qwen4_moe.rl_learner import (
    Qwen4MoERLConfig,
    main as run_rl_cli,
    prepare_moe_rl_turns,
    run_moe_rl_update,
)
from g1.training.qwen4_moe.sft_trainer import (
    Qwen4MoESFTConfig,
    _prepare_sft_turn_tensors,
    compute_cosine_lr,
    compute_entropy_audit_checkpoints,
    map_entropy_audit_checkpoints,
    normalize_qwen4_prompt,
    normalize_sft_trajectories,
    plan_superblock_steps,
    resolve_sft_image_paths,
    run_qwen4_sft,
    run_sft_cli,
)


# ---------------------------------------------------------------------------
# Realistic Mock Qwen4-35B-A3B Module Tree (CPU, fast forward/backward)
# ---------------------------------------------------------------------------


class MockVisionBlock(nn.Module):
    def __init__(self, d: int) -> None:
        super().__init__()
        self.attn = nn.Module()
        self.attn.qkv = nn.Linear(d, 3 * d, bias=False)
        self.attn.proj = nn.Linear(d, d, bias=False)


class MockVisualEncoder(nn.Module):
    def __init__(self, d: int) -> None:
        super().__init__()
        self.blocks = nn.ModuleList([MockVisionBlock(d)])
        self.merger = nn.Module()
        self.merger.linear_fc1 = nn.Linear(d, d, bias=False)
        self.merger.linear_fc2 = nn.Linear(d, d, bias=False)


class MockDeltaNetAttn(nn.Module):
    """Gated DeltaNet linear attention block (3 of 4 layers in Qwen4)."""

    def __init__(self, d: int) -> None:
        super().__init__()
        self.in_proj_qkv = nn.Linear(d, d, bias=False)
        self.in_proj_z = nn.Linear(d, d, bias=False)
        self.in_proj_a = nn.Linear(d, d, bias=False)
        self.in_proj_b = nn.Linear(d, d, bias=False)
        self.conv1d = nn.Conv1d(d, d, kernel_size=3, padding=1, groups=d, bias=False)
        self.out_proj = nn.Linear(d, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.in_proj_qkv(x) + 0.1 * self.in_proj_z(x) + 0.05 * (self.in_proj_a(x) + self.in_proj_b(x))
        h = self.conv1d(h.transpose(1, 2)).transpose(1, 2)
        return self.out_proj(h)


class MockQSAAttn(nn.Module):
    """Full QSA self-attention block (1 of 4 layers in Qwen4)."""

    def __init__(self, d: int) -> None:
        super().__init__()
        self.q_proj = nn.Linear(d, d, bias=False)
        self.k_proj = nn.Linear(d, d, bias=False)
        self.v_proj = nn.Linear(d, d, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)
        self.q_norm = nn.LayerNorm(d)
        self.k_norm = nn.LayerNorm(d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q = self.q_norm(self.q_proj(x))
        k = self.k_norm(self.k_proj(x))
        v = self.v_proj(x)
        # Lightweight differentiable surrogate preserving gradients on all 4 projections.
        return self.o_proj(v + 0.1 * (q + k))


class MockExpertFFN(nn.Module):
    def __init__(self, d: int, inter: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(d, inter, bias=False)
        self.up_proj = nn.Linear(d, inter, bias=False)
        self.down_proj = nn.Linear(inter, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class MockMoEMLP(nn.Module):
    def __init__(self, d: int, inter: int, num_experts: int = 8) -> None:
        super().__init__()
        self.gate = nn.Linear(d, num_experts, bias=False)  # MoE Router Gate (MUST BE FROZEN!)
        self.shared_expert = MockExpertFFN(d, inter)
        self.experts = nn.ModuleList([MockExpertFFN(d, inter) for _ in range(num_experts)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        router_w = F.softmax(self.gate(x), dim=-1)  # [B, T, E]
        out = self.shared_expert(x)
        for i, exp in enumerate(self.experts):
            out = out + router_w[..., i : i + 1] * exp(x)
        return out


class MockEngramPLETable(nn.Module):
    """Layer-2 CPU-offloaded PLE N-gram embedding table (frozen on CPU)."""

    def __init__(self, table_size: int = 64, d: int = 16) -> None:
        super().__init__()
        self.table = nn.Parameter(torch.randn(table_size, d) * 0.02, requires_grad=False)


class MockDecoderLayer(nn.Module):
    def __init__(self, d: int, inter: int, *, is_qsa: bool, has_engram: bool = False, num_experts: int = 8) -> None:
        super().__init__()
        self.input_layernorm = nn.LayerNorm(d)
        self.post_attention_layernorm = nn.LayerNorm(d)
        if is_qsa:
            self.self_attn = MockQSAAttn(d)
        else:
            self.linear_attn = MockDeltaNetAttn(d)
        self.mlp = MockMoEMLP(d, inter, num_experts=num_experts)
        if has_engram:
            self.engram = MockEngramPLETable(table_size=64, d=d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attn_mod = self.self_attn if hasattr(self, "self_attn") else self.linear_attn
        x = x + attn_mod(self.input_layernorm(x))
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x


class MockMTPHead(nn.Module):
    def __init__(self, d: int, vocab: int) -> None:
        super().__init__()
        self.fc = nn.Linear(d, d, bias=False)
        self.self_attn = MockQSAAttn(d)
        self.norm = nn.LayerNorm(d)
        self.lm_head = nn.Linear(d, vocab, bias=False)


class MockQwen4LanguageModel(nn.Module):
    def __init__(self, vocab: int, d: int, inter: int, num_experts: int = 8) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab, d)
        self.layers = nn.ModuleList(
            [
                MockDecoderLayer(d, inter, is_qsa=False, has_engram=False, num_experts=num_experts),
                MockDecoderLayer(d, inter, is_qsa=False, has_engram=False, num_experts=num_experts),
                MockDecoderLayer(d, inter, is_qsa=False, has_engram=True, num_experts=num_experts),
                MockDecoderLayer(d, inter, is_qsa=True, has_engram=False, num_experts=num_experts),
            ]
        )
        self.norm = nn.LayerNorm(d)


class _MockHFConfig(SimpleNamespace):
    def get(self, key: str, default: Any = None) -> Any:
        return getattr(self, key, default)

    def to_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


class MockQwen4MoEModel(nn.Module):
    """Realistic mini Qwen4-35B-A3B module tree with PEFT + logits_to_keep compatibility."""

    def __init__(self, vocab: int = 64, d: int = 16, inter: int = 12, num_experts: int = 8) -> None:
        super().__init__()
        self.config = _MockHFConfig(
            use_cache=True,
            model_type="qwen4_moe",
            vocab_size=vocab,
            hidden_size=d,
            tie_word_embeddings=False,
        )
        self.visual = MockVisualEncoder(d)
        self.language_model = MockQwen4LanguageModel(vocab, d, inter, num_experts=num_experts)
        self.lm_head = nn.Linear(d, vocab, bias=False)
        self.mtp = MockMTPHead(d, vocab)
        self.grad_ckpt_calls: list[dict[str, Any]] = []
        self.last_logits_to_keep: int | None = None

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs: dict[str, Any] | None = None) -> None:
        self.grad_ckpt_calls.append(dict(gradient_checkpointing_kwargs or {}))

    def prepare_inputs_for_generation(self, input_ids: torch.Tensor, **kwargs: Any) -> dict[str, Any]:
        return {"input_ids": input_ids, **kwargs}

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        pixel_values: torch.Tensor | None = None,
        image_grid_thw: torch.Tensor | None = None,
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


class MockFused3DExpertLinear(nn.Module):
    def __init__(self, num_experts: int, out_f: int, in_f: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.randn(num_experts, out_f, in_f) * 0.02)


class MockFused3DSubmoduleExperts(nn.Module):
    """Fused 3D experts represented as child modules (`gate_up_proj`, `down_proj`)."""

    def __init__(self, num_experts: int, d: int, inter: int) -> None:
        super().__init__()
        self.gate_up_proj = MockFused3DExpertLinear(num_experts, 2 * inter, d)
        self.down_proj = MockFused3DExpertLinear(num_experts, d, inter)


class MockFused3DDirectParamExperts(nn.Module):
    """Fused 3D experts represented as direct 3D nn.Parameters on `mlp.experts`."""

    def __init__(self, num_experts: int, d: int, inter: int) -> None:
        super().__init__()
        self.gate_up_proj = nn.Parameter(torch.randn(num_experts, 2 * inter, d) * 0.02)
        self.down_proj = nn.Parameter(torch.randn(num_experts, d, inter) * 0.02)


class StrictNoRetokenizeProcessor:
    """Mock processor that FAILS if text tokenization is ever invoked."""

    def __init__(self) -> None:
        self.image_processor_calls = 0

        def _image_processor(images: list[Any], return_tensors: str = "pt") -> dict[str, torch.Tensor]:
            assert return_tensors == "pt"
            self.image_processor_calls += 1
            n = len(images)
            return {
                "pixel_values": torch.ones((n * 4, 3), dtype=torch.float32),
                "image_grid_thw": torch.tensor([[1, 2, 2]] * n, dtype=torch.long),
            }

        self.image_processor = _image_processor

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        raise AssertionError("Must NEVER invoke processor(...) text re-tokenization!")

    @property
    def tokenizer(self) -> Any:
        raise AssertionError("Must NEVER touch processor.tokenizer during exact-token turn construction!")


# ---------------------------------------------------------------------------
# 1. LoRA Targets & Fail-Closed Safety Invariants
# ---------------------------------------------------------------------------


def test_lora_targets_shared_backbone_and_deltanet_in_proj():
    model = MockQwen4MoEModel(num_experts=8)

    # Default shared_backbone: QSA (4) + 3x DeltaNet out_proj (3) + 4x shared_expert (12) = 19 modules.
    targets = discover_qwen4_lora_targets(model, profile="shared_backbone", include_deltanet_in_proj=False)
    assert len(targets) == 4 + 3 + 4 * 3
    assert "language_model.layers.3.self_attn.q_proj" in targets
    assert "language_model.layers.3.self_attn.o_proj" in targets
    assert "language_model.layers.0.linear_attn.out_proj" in targets
    assert "language_model.layers.2.mlp.shared_expert.gate_proj" in targets
    assert not any("in_proj_" in t for t in targets)
    assert not any(".experts." in t for t in targets)
    assert not any(t.endswith(".gate") for t in targets)
    assert not any("visual" in t or "engram" in t or "mtp" in t or "lm_head" in t for t in targets)

    # With include_deltanet_in_proj=True: adds 3 layers * 4 in_proj_* = +12 modules (total 31).
    targets_in = discover_qwen4_lora_targets(model, profile="shared_backbone", include_deltanet_in_proj=True)
    assert len(targets_in) == 19 + 12
    assert "language_model.layers.0.linear_attn.in_proj_qkv" in targets_in
    assert "language_model.layers.2.linear_attn.in_proj_b" in targets_in
    assert not any(".experts." in t for t in targets_in)


def test_lora_targets_all_linear_moe_unfused_and_fused_3d():
    # Case 1: Unfused per-expert nn.Linear (4 layers * 8 experts * 3 projs = 96 expert modules + 19 shared = 115).
    model = MockQwen4MoEModel(num_experts=8)
    targets = discover_qwen4_lora_targets(model, profile="all_linear_moe", include_deltanet_in_proj=False)
    assert len(targets) == 19 + 4 * 8 * 3
    assert "language_model.layers.0.mlp.experts.0.gate_proj" in targets
    assert "language_model.layers.3.mlp.experts.7.down_proj" in targets
    assert "language_model.layers.0.mlp.gate" not in targets

    # Case 2: Fused 3D child submodules (`mlp.experts.gate_up_proj`, `mlp.experts.down_proj`).
    fused_sub = MockQwen4MoEModel(num_experts=8)
    for layer in fused_sub.language_model.layers:
        layer.mlp.experts = MockFused3DSubmoduleExperts(8, 16, 12)
    targets_fsub = discover_qwen4_lora_targets(fused_sub, profile="all_linear_moe")
    assert len(targets_fsub) == 19 + 4 * 2
    assert "language_model.layers.1.mlp.experts.gate_up_proj" in targets_fsub
    assert "language_model.layers.1.mlp.experts.down_proj" in targets_fsub

    # Case 3: Fused 3D direct nn.Parameter attributes on `mlp.experts`.
    fused_param = MockQwen4MoEModel(num_experts=8)
    for layer in fused_param.language_model.layers:
        layer.mlp.experts = MockFused3DDirectParamExperts(8, 16, 12)
    targets_fparam = discover_qwen4_lora_targets(fused_param, profile="all_linear_moe")
    assert len(targets_fparam) == 19 + 4 * 2
    assert "language_model.layers.2.mlp.experts.gate_up_proj" in targets_fparam
    assert "language_model.layers.2.mlp.experts.down_proj" in targets_fparam

    # Invalid profile must fail closed.
    with pytest.raises(ValueError, match="Unsupported Qwen4 LoRA profile"):
        discover_qwen4_lora_targets(model, profile="unsafe_everything")


def test_assert_safe_qwen4_lora_targets_fail_closed_all_forbidden_and_gate_distinction():
    # Allowed FFN gate_proj and gate_up_proj MUST pass!
    safe_list = [
        "language_model.layers.0.linear_attn.out_proj",
        "language_model.layers.3.self_attn.q_proj",
        "language_model.layers.0.mlp.shared_expert.gate_proj",
        "language_model.layers.0.mlp.experts.0.gate_proj",
        "language_model.layers.0.mlp.experts.gate_up_proj",
        "language_model.layers.0.mlp.experts.0.down_proj",
    ]
    assert assert_safe_qwen4_lora_targets(safe_list) == safe_list

    # Empty list must fail.
    with pytest.raises(ValueError, match="must not be empty"):
        assert_safe_qwen4_lora_targets([])

    # Every single forbidden family MUST fail closed!
    forbidden_cases = [
        # Vision encoder & multimodal projectors
        ("visual.blocks.0.attn.qkv", "vision_encoder"),
        ("vision_tower.encoder.layers.0.q_proj", "vision_encoder"),
        ("vision_model.blocks.0.proj", "vision_encoder"),
        ("visual.merger.linear_fc1", "vision_encoder"),
        ("multi_modal_projector.linear_1", "vision_encoder"),
        # MoE Router Gate (must reject bare gate / router / shared_expert_gate)
        ("language_model.layers.0.mlp.gate", "moe_router_gate"),
        ("language_model.layers.0.block_sparse_moe.gate", "moe_router_gate"),
        ("language_model.layers.0.mlp.router", "moe_router_gate"),
        ("language_model.layers.0.mlp.router.linear", "moe_router_gate"),
        ("language_model.layers.0.mlp.shared_expert_gate", "moe_router_gate"),
        ("gate", "moe_router_gate"),
        # lm_head, embed_tokens, engram, ple, mtp, norms
        ("lm_head", "lm_head_or_embed_tokens"),
        ("language_model.embed_tokens", "lm_head_or_embed_tokens"),
        ("language_model.layers.2.engram.table", "ple_engram"),
        ("language_model.layers.2.ple_table", "ple_engram"),
        ("mtp.fc", "mtp_head"),
        ("mtp.self_attn.q_proj", "mtp_head"),
        ("language_model.layers.0.input_layernorm", "norm_layer"),
        ("language_model.layers.3.self_attn.q_norm", "norm_layer"),
        ("language_model.norm", "norm_layer"),
    ]
    for bad_name, expected_tag in forbidden_cases:
        with pytest.raises(ValueError, match=expected_tag):
            assert_safe_qwen4_lora_targets([*safe_list, bad_name])


def test_summarize_trainable_params_peft_and_violation_detection():
    from peft import LoraConfig, get_peft_model

    base = MockQwen4MoEModel(num_experts=8)
    targets = discover_qwen4_lora_targets(base, profile="all_linear_moe")
    peft_model = get_peft_model(
        base,
        LoraConfig(r=4, lora_alpha=8, lora_dropout=0.0, target_modules=targets, bias="none", task_type="CAUSAL_LM"),
        adapter_name="policy",
    )

    summary = summarize_trainable_params(peft_model, strict=True)
    assert set(summary["by_category"].keys()) == set(PARAM_CATEGORIES)
    assert summary["router_gate_trainable"] == 0
    assert summary["vision_trainable"] == 0
    assert summary["ple_engram_trainable"] == 0
    assert summary["router_gate_frozen"] is True
    assert summary["vision_frozen"] is True
    assert summary["safe"] is True
    assert summary["by_category"]["attention"]["trainable"] > 0
    assert summary["by_category"]["deltanet"]["trainable"] > 0
    assert summary["by_category"]["shared_expert"]["trainable"] > 0
    assert summary["by_category"]["routed_experts"]["trainable"] > 0
    assert summary["by_category"]["router_gate"]["frozen"] > 0
    assert summary["by_category"]["vision"]["frozen"] > 0
    assert summary["by_category"]["ple_engram"]["frozen"] > 0

    # Intentionally unfreezing router gate must be caught!
    peft_model.base_model.model.language_model.layers[0].mlp.gate.weight.requires_grad_(True)
    bad_summary = summarize_trainable_params(peft_model, strict=False)
    assert bad_summary["router_gate_trainable"] > 0
    assert bad_summary["router_gate_frozen"] is False
    assert bad_summary["safe"] is False
    with pytest.raises(ValueError, match="router_gate_trainable"):
        summarize_trainable_params(peft_model, strict=True)


# ---------------------------------------------------------------------------
# 2. FSDP2 + PLE Offload Runtime, Atomic LoRA Save, Entropy & Exact Tokens
# ---------------------------------------------------------------------------


def test_verify_ple_cpu_offload_clean_trainable_cuda_and_ram_overflow():
    model = MockQwen4MoEModel()
    report = verify_ple_cpu_offload(model, host_ram_gb=256.0, world_size=4, strict=True)
    assert isinstance(report, PLEOffloadReport)
    assert report.ok is True
    assert report.num_ple_tensors == 1
    assert report.num_ple_params == 64 * 16
    assert report.per_rank_ple_bytes == 64 * 16 * 4  # float32
    assert report.cuda_misplaced_params == []
    assert report.trainable_ple_params == []
    assert report.fits_host_ram is True
    assert report.total_host_ram_ple_gb == pytest.approx(report.per_rank_ple_gb * 4, rel=1e-4)

    # Host RAM overflow triggers warning + fits_host_ram=False.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        tiny_ram_report = verify_ple_cpu_offload(model, host_ram_gb=1e-9, world_size=4, strict=True)
    assert tiny_ram_report.fits_host_ram is False
    assert tiny_ram_report.ok is False
    assert any("exceeds host_ram_gb" in str(w.message) for w in caught)

    # Trainable PLE param -> raises in strict mode, warns in non-strict mode.
    model.language_model.layers[2].engram.table.requires_grad_(True)
    with pytest.raises(RuntimeError, match="requires_grad=False"):
        verify_ple_cpu_offload(model, host_ram_gb=256.0, world_size=4, strict=True)
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        non_strict = verify_ple_cpu_offload(model, host_ram_gb=256.0, world_size=4, strict=False)
    assert non_strict.ok is False
    assert len(non_strict.trainable_ple_params) == 1
    model.language_model.layers[2].engram.table.requires_grad_(False)

    # Simulated CUDA-misplaced PLE parameter (works on CPU-only Mac via fake parameter object).
    class _FakeCudaParam:
        device = SimpleNamespace(type="cuda")
        requires_grad = False

        def numel(self) -> int:
            return 1024

        def element_size(self) -> int:
            return 2

    class _FakeCudaModel(nn.Module):
        def named_parameters(self, prefix: str = "", recurse: bool = True, remove_duplicate: bool = True):
            yield ("language_model.layers.2.engram.table", _FakeCudaParam())

    with pytest.raises(RuntimeError, match="misplaced on CUDA"):
        verify_ple_cpu_offload(_FakeCudaModel(), host_ram_gb=256.0, world_size=4, strict=True)
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        cuda_warn = verify_ple_cpu_offload(_FakeCudaModel(), host_ram_gb=256.0, world_size=4, strict=False)
    assert cuda_warn.ok is False
    assert cuda_warn.cuda_misplaced_params == ["language_model.layers.2.engram.table"]


def test_apply_qwen4_fsdp2_cpu_no_dist_and_mocked_distributed_skips_ple():
    # Part A: Without distributed init (standard unit test CPU environment) -> clean no-op sharding + grad ckpt.
    model = MockQwen4MoEModel()
    returned = apply_qwen4_fsdp2(model, mp_dtype=torch.bfloat16, reshard_after_forward=True, enable_grad_ckpt=True)
    assert returned is model
    assert model.config.use_cache is False
    assert model.grad_ckpt_calls == [{"use_reentrant": False}]
    rep = model._qwen4_fsdp2_report
    assert rep.distributed_active is False
    assert len(rep.discovered_layer_names) == 4
    assert rep.sharded_layer_names == []
    assert any("engram" in m for m in rep.skipped_ple_modules)
    assert rep.ignored_ple_param_count == 1

    # Part B: Simulated initialized process group -> calls fully_shard per decoder layer, skipping Layer-2 PLE param!
    model2 = MockQwen4MoEModel()
    ple_param = model2.language_model.layers[2].engram.table
    shard_calls: list[tuple[nn.Module, dict[str, Any]]] = []

    def _fake_fully_shard(mod: nn.Module, *, mp_policy=None, reshard_after_forward=True, ignored_params=None, mesh=None):
        shard_calls.append(
            (
                mod,
                {
                    "mp_policy": mp_policy,
                    "reshard_after_forward": reshard_after_forward,
                    "ignored_params": ignored_params,
                    "mesh": mesh,
                },
            )
        )
        return mod

    with (
        patch("g1.training.qwen4_moe.fsdp2_runtime.dist.is_available", return_value=True),
        patch("g1.training.qwen4_moe.fsdp2_runtime.dist.is_initialized", return_value=True),
        patch("torch.distributed.fsdp.fully_shard", side_effect=_fake_fully_shard),
    ):
        apply_qwen4_fsdp2(model2, mp_dtype=torch.bfloat16, reshard_after_forward=True, enable_grad_ckpt=True)

    rep2 = model2._qwen4_fsdp2_report
    assert rep2.distributed_active is True
    assert len(rep2.sharded_layer_names) == 4
    assert rep2.root_sharded is True
    # 4 decoder layers + 1 root call = 5 calls total.
    assert len(shard_calls) == 5
    for mod, kw in shard_calls:
        assert kw["mp_policy"].param_dtype == torch.bfloat16
        assert kw["mp_policy"].reduce_dtype == torch.float32
        assert kw["reshard_after_forward"] is True
    # Layer 2 (index 2) MUST pass its CPU engram parameter in ignored_params!
    assert shard_calls[2][1]["ignored_params"] == {ple_param}
    # Root call MUST also ignore the CPU engram parameter!
    assert shard_calls[4][1]["ignored_params"] == {ple_param}
    # Layers 0, 1, 3 have no PLE params so ignored_params is None.
    assert shard_calls[0][1]["ignored_params"] is None
    assert shard_calls[1][1]["ignored_params"] is None
    assert shard_calls[3][1]["ignored_params"] is None


def test_save_fsdp2_lora_adapter_dtensor_unwrap_atomic_and_rank_gating(tmp_path: Path):
    from peft import LoraConfig, get_peft_model
    from peft.utils.save_and_load import load_peft_weights

    base = MockQwen4MoEModel(num_experts=4)
    targets = discover_qwen4_lora_targets(base, profile="shared_backbone")
    peft_model = get_peft_model(
        base,
        LoraConfig(r=4, lora_alpha=8, lora_dropout=0.0, target_modules=targets, bias="none", task_type="CAUSAL_LM"),
        adapter_name="policy",
    )

    out_dir = tmp_path / "flat_lora"
    receipt = save_fsdp2_lora_adapter(peft_model, out_dir, adapter_name="policy", rank=0)
    assert receipt["written_by_rank"] is True
    assert (out_dir / "adapter_model.safetensors").is_file()
    assert (out_dir / "adapter_config.json").is_file()

    cfg_loaded = json.loads((out_dir / "adapter_config.json").read_text(encoding="utf-8"))
    assert cfg_loaded["r"] == 4
    assert cfg_loaded["lora_alpha"] == 8
    assert isinstance(cfg_loaded["target_modules"], list)

    weights_loaded = load_peft_weights(str(out_dir), device="cpu")
    assert len(weights_loaded) == receipt["num_tensors"]
    assert all(".policy." not in k for k in weights_loaded)  # flat vLLM format!

    # Test DTensor .full_tensor() unwrapping + rank != 0 collective safety (unwraps without writing files).
    unwrap_count = 0

    class _FakeDTensor:
        def __init__(self, t: torch.Tensor) -> None:
            self._t = t

        def full_tensor(self) -> torch.Tensor:
            nonlocal unwrap_count
            unwrap_count += 1
            return self._t

    class _FakeFSDP2LoraModel:
        def named_parameters(self):
            return [
                ("base_model.model.layers.0.linear_attn.out_proj.lora_A.policy.weight", _FakeDTensor(torch.ones(4, 16))),
                ("base_model.model.layers.0.linear_attn.out_proj.lora_B.policy.weight", _FakeDTensor(torch.zeros(16, 4))),
            ]

    rank1_dir = tmp_path / "rank1_should_not_write"
    rec1 = save_fsdp2_lora_adapter(_FakeFSDP2LoraModel(), rank1_dir, adapter_name="policy", rank=1)
    assert unwrap_count == 2  # rank 1 STILL participated in .full_tensor() collective!
    assert rec1["written_by_rank"] is False
    assert not rank1_dir.exists()

    rank0_dir = tmp_path / "rank0_dtensor"
    rec0 = save_fsdp2_lora_adapter(_FakeFSDP2LoraModel(), rank0_dir, adapter_name="policy", rank=0)
    assert rec0["written_by_rank"] is True
    assert rec0["sha256"] == rec1["sha256"]
    reloaded_dt = load_file(str(rank0_dir / "adapter_model.safetensors"))
    assert "base_model.model.layers.0.linear_attn.out_proj.lora_A.weight" in reloaded_dt
    assert torch.equal(reloaded_dt["base_model.model.layers.0.linear_attn.out_proj.lora_A.weight"], torch.ones(4, 16))


def test_compute_sequence_policy_entropy_exact_masked_chunked_and_neginf():
    vocab = 16
    # Uniform logits -> exact H = ln(16) nats
    uniform = torch.zeros((2, 5, vocab), dtype=torch.bfloat16)
    h_unif, n_unif = compute_sequence_policy_entropy(uniform)
    assert n_unif == 10
    assert h_unif == pytest.approx(math.log(vocab), abs=1e-5)

    # One-hot peaked logits -> H = 0.0 nats
    peaked = torch.full((4, vocab), -1e4, dtype=torch.float32)
    peaked[:, 3] = 1e4
    h_peak, n_peak = compute_sequence_policy_entropy(peaked)
    assert n_peak == 4
    assert h_peak == pytest.approx(0.0, abs=1e-6)

    # Binary support with -inf masked vocab entries -> exact ln(2) nats, zero NaN!
    binary = torch.full((1, 6, vocab), float("-inf"), dtype=torch.float32)
    binary[0, :, 0] = 0.0
    binary[0, :, 1] = 0.0
    # Corrupt positions 0 and 1 with totally different entropy, then mask them out.
    binary[0, 0, :] = 0.0
    binary[0, 1, :] = 0.0
    mask = torch.tensor([[0, 0, 1, 1, 1, 1]], dtype=torch.bool)
    h_bin_c1, n_c1 = compute_sequence_policy_entropy(binary, mask=mask, chunk_size=1)
    h_bin_c128, n_c128 = compute_sequence_policy_entropy(binary, mask=mask, chunk_size=128)
    assert n_c1 == n_c128 == 4
    assert h_bin_c1 == pytest.approx(math.log(2.0), abs=1e-5)
    assert h_bin_c1 == pytest.approx(h_bin_c128, abs=1e-6)

    # All-False mask -> (0.0, 0)
    h_empty, n_empty = compute_sequence_policy_entropy(uniform, mask=torch.zeros((2, 5), dtype=torch.bool))
    assert (h_empty, n_empty) == (0.0, 0)


def test_build_exact_token_turn_tensors_verbatim_no_retokenization_and_multimodal(tmp_path: Path):
    proc = StrictNoRetokenizeProcessor()
    prompt_ids = [10, 20, 30, 40, 50]
    output_ids = [7, 8, 9]

    # Text-only: NEVER calls processor(...) or processor.tokenizer or image_processor!
    inputs_txt, p_len, r_len = build_exact_token_turn_tensors(
        proc, prompt_ids, output_ids, [], device="cpu"
    )
    assert p_len == 5 and r_len == 3
    assert proc.image_processor_calls == 0
    assert inputs_txt["input_ids"].tolist() == [prompt_ids + output_ids]
    assert inputs_txt["attention_mask"].tolist() == [[1] * 8]
    assert "pixel_values" not in inputs_txt

    # Multimodal with real PNG + image_cache reuse: calls ONLY processor.image_processor!
    img_path = tmp_path / "screen.png"
    Image.new("RGB", (16, 16), color=(12, 34, 56)).save(img_path)
    cache: dict[str, Any] = {}
    inputs_mm, p_len2, r_len2 = build_exact_token_turn_tensors(
        proc, prompt_ids, output_ids, [str(img_path)], device="cpu", image_cache=cache
    )
    assert p_len2 == 5 and r_len2 == 3
    assert proc.image_processor_calls == 1
    assert str(img_path) in cache
    assert inputs_mm["input_ids"].tolist() == [prompt_ids + output_ids]
    assert tuple(inputs_mm["pixel_values"].shape) == (4, 3)
    assert inputs_mm["image_grid_thw"].tolist() == [[1, 2, 2]]

    # Sequence exceeding max_seq_len must fail closed (never silently truncate!).
    with pytest.raises(ValueError, match="exceeds max_seq_len"):
        build_exact_token_turn_tensors(proc, prompt_ids, output_ids, [], device="cpu", max_seq_len=6)


# ---------------------------------------------------------------------------
# 3. Stage 7C SFT Config, Entropy Audit Schedule, Super-Block Plan & Dry/CPU Run
# ---------------------------------------------------------------------------


def test_sft_config_validation_and_entropy_audit_checkpoints():
    cfg = Qwen4MoESFTConfig(
        model_path="/models/Qwen4-35B-A3B",
        train_jsonl="/data/train.jsonl",
        output_dir="/out/sft",
    )
    cfg.validate()

    # Invalid profile / LR / graceful_stop_seconds rejected
    with pytest.raises(ValueError, match="lora_profile"):
        Qwen4MoESFTConfig(model_path="m", train_jsonl="t", output_dir="o", lora_profile="bad").validate()
    with pytest.raises(ValueError, match="learning_rate"):
        Qwen4MoESFTConfig(model_path="m", train_jsonl="t", output_dir="o", learning_rate=0.0).validate()
    with pytest.raises(ValueError, match="graceful_stop_seconds"):
        Qwen4MoESFTConfig(model_path="m", train_jsonl="t", output_dir="o", graceful_stop_seconds=-5.0).validate()

    # Exact Stage 7C 0.25 / 0.5 / 1.0 / 2.0 ep checkpoint schedule
    assert compute_entropy_audit_checkpoints(314, fractions=(0.25, 0.5, 1.0, 2.0), num_epochs=2) == [39, 78, 157, 314]
    assert compute_entropy_audit_checkpoints(100, fractions=(0.25, 0.5, 1.0, 2.0), num_epochs=2) == [12, 25, 50, 100]
    assert compute_entropy_audit_checkpoints(8, fractions=(0.25, 0.5, 1.0, 2.0), num_epochs=2) == [1, 2, 4, 8]
    # 1-epoch run skips 2.0 fraction cleanly
    assert compute_entropy_audit_checkpoints(40, fractions=(0.25, 0.5, 1.0, 2.0), num_epochs=1) == [10, 20, 40]
    mapped = map_entropy_audit_checkpoints(8, fractions=(0.25, 0.5, 1.0, 2.0), num_epochs=2)
    assert mapped == {1: 0.25, 2: 0.5, 4: 1.0, 8: 2.0}


def test_plan_superblock_steps_4rank_length_matched_and_cosine_lr():
    # 16 variable-length trajectories across 4 ranks, MBS=1, GA=2, 2 epochs -> 4 steps total (2/epoch).
    rows = []
    for i in range(16):
        n_turns = 1 + (i % 4)
        for t in range(n_turns):
            rows.append(
                {
                    "trajectory_id": f"traj_{i:02d}",
                    "trajectory_step_index": t,
                    "trajectory_step_count": n_turns,
                    "prompt_tokens": 10 + t,
                    "supervised_tokens": 4,
                    "prompt_token_ids": [1, 2, 3, 4, 5],
                    "output_token_ids": [6, 7, 8, 9],
                    "image_paths": [],
                }
            )
    trajectories = normalize_sft_trajectories(rows)
    plans = [
        plan_superblock_steps(
            trajectories,
            world_size=4,
            microbatch_size=1,
            gradient_accumulation_steps=2,
            num_epochs=2,
            seed=42,
            rank=r,
        )
        for r in range(4)
    ]

    # All 4 ranks MUST agree identically on step count, global trajectories, global tokens, and audit steps.
    for r in range(1, 4):
        assert plans[r]["total_steps"] == plans[0]["total_steps"] == 4
        assert plans[r]["steps_per_epoch"] == 2
        assert plans[r]["audit_steps"] == [1, 2, 4]
        for s0, sr in zip(plans[0]["steps"], plans[r]["steps"]):
            assert s0["global_trajectories"] == sr["global_trajectories"] == 8
            assert s0["global_supervised_tokens"] == sr["global_supervised_tokens"]
            # Length-matched super-block invariant: every rank gets identical turn count on each microbatch!
            for mb_idx in range(s0["microbatches_in_step"]):
                len0 = len(trajectories[s0["local_microbatches"][mb_idx][0]]["steps"])
                lenr = len(trajectories[sr["local_microbatches"][mb_idx][0]]["steps"])
                assert len0 == lenr

    # Cosine LR warmup + decay check
    assert compute_cosine_lr(1, 100, 1e-4, warmup_ratio=0.1, min_lr_ratio=0.1) == pytest.approx(1e-5)
    assert compute_cosine_lr(10, 100, 1e-4, warmup_ratio=0.1, min_lr_ratio=0.1) == pytest.approx(1e-4)
    assert compute_cosine_lr(100, 100, 1e-4, warmup_ratio=0.1, min_lr_ratio=0.1) == pytest.approx(1e-5)


def test_sft_dry_run_and_end_to_end_cpu_train_with_entropy_audit(tmp_path: Path):
    train_jsonl = tmp_path / "train_sft.jsonl"
    rows = []
    for i in range(4):
        rows.append(
            {
                "sample_id": f"s_{i}",
                "prompt_token_ids": [1, 2, 3, 4 + i, 5],
                "output_token_ids": [6, 7, 8 + i],
                "image_paths": [],
            }
        )
    train_jsonl.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    out_dir = tmp_path / "sft_out"
    cfg = Qwen4MoESFTConfig(
        model_path="/mock/qwen4",
        train_jsonl=str(train_jsonl),
        output_dir=str(out_dir),
        lora_profile="all_linear_moe",
        lora_r=4,
        lora_alpha=8,
        num_epochs=2,
        microbatch_size=1,
        gradient_accumulation_steps=2,
        learning_rate=1e-2,
        mp_dtype="bfloat16",
        entropy_audit_fractions=(0.25, 0.5, 1.0, 2.0),
    )

    # 1. Dry-run validates config, super-block plan, PLE offload, and LoRA discovery.
    model_dry = MockQwen4MoEModel(num_experts=4)
    dry_res = run_qwen4_sft(cfg, model=model_dry, processor=StrictNoRetokenizeProcessor(), dry_run=True)
    assert dry_res["status"] == "PASS"
    assert dry_res["total_steps"] == 4
    assert dry_res["audit_steps"] == [1, 2, 4]
    assert dry_res["ple_offload"]["ok"] is True
    assert dry_res["lora_target_count"] == 19 + 4 * 4 * 3

    # 2. Full CPU end-to-end 2-epoch SFT run on MockQwen4MoEModel.
    torch.manual_seed(0)
    model = MockQwen4MoEModel(num_experts=4)
    router_before = model.language_model.layers[0].mlp.gate.weight.detach().clone()
    visual_before = model.visual.blocks[0].attn.qkv.weight.detach().clone()
    ple_before = model.language_model.layers[2].engram.table.detach().clone()

    proc = StrictNoRetokenizeProcessor()
    summary = run_qwen4_sft(cfg, model=model, processor=proc, dry_run=False)
    assert summary["status"] == "PASS"
    assert summary["completed_steps"] == 4
    assert summary["trainable_params"]["router_gate_trainable"] == 0
    assert summary["trainable_params"]["vision_trainable"] == 0
    assert summary["trainable_params"]["ple_engram_trainable"] == 0
    # Verify logits_to_keep was exercised (r_len + 1 == 4).
    assert model.last_logits_to_keep == 4
    # Frozen weights MUST be bit-identical after training!
    assert torch.equal(model.language_model.layers[0].mlp.gate.weight.detach(), router_before)
    assert torch.equal(model.visual.blocks[0].attn.qkv.weight.detach(), visual_before)
    assert torch.equal(model.language_model.layers[2].engram.table.detach(), ple_before)
    # Entropy Audit JSONL & checkpoints written at steps [1, 2, 4] + final adapter!
    assert len(summary["entropy_audits"]) == 3
    audit_lines = [
        json.loads(ln)
        for ln in (out_dir / "entropy-audit.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    assert [a["step"] for a in audit_lines] == [1, 2, 4]
    assert all(a["mean_entropy_nats"] > 0.0 and a["tokens_audited"] > 0 for a in audit_lines)
    assert (out_dir / "adapter" / "adapter_model.safetensors").is_file()
    assert (out_dir / "adapter" / "adapter_config.json").is_file()
    assert (out_dir / "optimizer.pt").is_file()


# ---------------------------------------------------------------------------
# 4. Stage 7B/7C MoE Online RL Learner, Direct Zero-RL Format Blending & Drift Guard
# ---------------------------------------------------------------------------


def _make_mock_rl_episodes(
    *,
    vllm_logprobs_override: list[float] | None = None,
    all_zero_env_return: bool = False,
) -> list[dict[str, Any]]:
    good_resp = "<think>click OK</think>\n<tool_call><function=click><parameter=x>100</parameter></function></tool_call>"
    bad_resp = '{"function": "click", "x": 100}'  # raw JSON leakage -> format reward 0.0!
    lps = vllm_logprobs_override if vllm_logprobs_override is not None else [-4.15, -4.15, -4.15]
    return [
        {
            "task_id": "task_alpha",
            "sample_idx": 0,
            "valid": True,
            "all_turns_matched": True,
            "episode_return": 0.0 if all_zero_env_return else 1.0,
            "turns": [
                {
                    "turn_idx": 0,
                    "prompt_token_ids": [1, 2, 3, 4, 5],
                    "output_token_ids": [10, 11, 12],
                    "output_logprobs": list(lps),
                    "response_text": good_resp,
                    "image_paths": [],
                }
            ],
        },
        {
            "task_id": "task_alpha",
            "sample_idx": 1,
            "valid": True,
            "all_turns_matched": True,
            "episode_return": 0.0,
            "turns": [
                {
                    "turn_idx": 0,
                    "prompt_token_ids": [1, 2, 3, 4, 6],
                    "output_token_ids": [13, 14, 15],
                    "output_logprobs": list(lps),
                    "response_text": bad_resp,
                    "image_paths": [],
                }
            ],
        },
    ]


def test_rl_config_validation_and_prepare_turns_with_direct_zero_rl_format_reward(tmp_path: Path):
    cfg = Qwen4MoERLConfig(
        model_path="/mock/qwen4",
        joined_jsonl=str(tmp_path / "joined.jsonl"),
        images_dir=str(tmp_path),
        output_adapter_dir=str(tmp_path / "out_lora"),
    )
    cfg.validate()
    moe_cfg = cfg.to_moe_rl_config()
    assert moe_cfg.policy_loss_mode == "gspo"
    assert moe_cfg.tim_correction_mode == "score_centering"

    # Invalid RL hyperparameters fail closed
    with pytest.raises(ValueError, match="policy_loss_mode"):
        Qwen4MoERLConfig(
            model_path="m", joined_jsonl="j", images_dir="i", output_adapter_dir="o", policy_loss_mode="bad"
        ).validate()
    with pytest.raises(ValueError, match="format_reward_weight"):
        Qwen4MoERLConfig(
            model_path="m", joined_jsonl="j", images_dir="i", output_adapter_dir="o", format_reward_weight=1.5
        ).validate()

    # All-zero env_return task: dropped when format_reward_weight=0.0, RESCUED when format_reward_weight=0.1!
    dead_eps = _make_mock_rl_episodes(all_zero_env_return=True)
    turns_no_fmt, stats_no_fmt = prepare_moe_rl_turns(dead_eps, tmp_path, cfg)
    assert len(turns_no_fmt) == 0
    assert stats_no_fmt["n_tasks_dropped_zero_var"] == 1

    cfg_zero_rl = Qwen4MoERLConfig(
        model_path="/mock/qwen4",
        joined_jsonl=str(tmp_path / "joined.jsonl"),
        images_dir=str(tmp_path),
        output_adapter_dir=str(tmp_path / "out_lora"),
        format_reward_weight=0.1,
    )
    turns_fmt, stats_fmt = prepare_moe_rl_turns(dead_eps, tmp_path, cfg_zero_rl)
    assert len(turns_fmt) == 2
    assert stats_fmt["n_tasks_active"] == 1
    assert stats_fmt["mean_format_reward"] == pytest.approx(0.5)
    # Well-formed XML rollout gets positive advantage; broken JSON rollout gets negative advantage!
    assert turns_fmt[0].advantage > 0.0
    assert turns_fmt[1].advantage < 0.0
    assert turns_fmt[0].prompt_token_ids == [1, 2, 3, 4, 5]


def test_rl_dry_run_and_end_to_end_cpu_wave_with_persistent_adamw_and_tim_centering(tmp_path: Path):
    torch.manual_seed(7)
    model = MockQwen4MoEModel(vocab=32, d=16, inter=12, num_experts=4)
    base_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    # Pre-compute exact model logprobs on the two turns plus a small constant engine bias (-0.05)
    # so Score Centering (`estimate_batch_tim_bias`) cancels the constant bias cleanly!
    base_eps = _make_mock_rl_episodes()
    model.eval()
    with torch.no_grad():
        for ep in base_eps:
            t = ep["turns"][0]
            full_ids = torch.tensor([t["prompt_token_ids"] + t["output_token_ids"]], dtype=torch.long)
            out = model(full_ids, logits_to_keep=len(t["output_token_ids"]) + 1)
            lps = gather_response_logprobs(out.logits, full_ids, len(t["prompt_token_ids"]), len(t["output_token_ids"]))
            # Inject constant +0.05 trainer-vs-vLLM offset (vllm_lp = trainer_lp - 0.05)
            t["output_logprobs"] = [float(x) - 0.05 for x in lps.tolist()]

    joined_jsonl = tmp_path / "wave1.jsonl"
    joined_jsonl.write_text("\n".join(json.dumps(ep) for ep in base_eps) + "\n", encoding="utf-8")

    out_adapter_w1 = tmp_path / "adapters" / "rl_step_1"
    opt_w1 = tmp_path / "opt" / "optim_w1.pt"
    cfg_w1 = Qwen4MoERLConfig(
        model_path="/mock/qwen4",
        joined_jsonl=str(joined_jsonl),
        images_dir=str(tmp_path),
        output_adapter_dir=str(out_adapter_w1),
        output_optimizer=str(opt_w1),
        lora_profile="all_linear_moe",
        lora_r=4,
        lora_alpha=8,
        lr=1e-2,
        ppo_epochs=1,
        tasks_per_step=1,
        policy_loss_mode="gspo",
        tim_correction_mode="score_centering",
        beta_kl=0.002,
        format_reward_weight=0.1,
        max_engine_logp_drift=0.25,
    )

    # 1. Dry-run check
    dry = run_moe_rl_update(cfg_w1, model=model, processor=StrictNoRetokenizeProcessor(), dry_run=True)
    assert dry["status"] == "PASS"
    assert dry["num_minibatches"] == 1
    assert dry["total_local_turns"] == 2
    assert dry["ple_offload"]["ok"] is True

    # 2. Wave 1 real CPU Direct Zero-RL update (empty init_adapter -> frozen base KL ref!)
    router_before = model.language_model.layers[0].mlp.gate.weight.detach().clone()
    visual_before = model.visual.blocks[0].attn.qkv.weight.detach().clone()
    ple_before = model.language_model.layers[2].engram.table.detach().clone()

    res_w1 = run_moe_rl_update(cfg_w1, model=model, processor=StrictNoRetokenizeProcessor(), dry_run=False)
    assert res_w1["status"] == "PASS"
    assert res_w1["optimizer_loaded"] is False
    assert res_w1["integrity"]["changed_adapter_weights"] is True
    assert res_w1["integrity"]["router_gate_frozen"] is True
    assert res_w1["integrity"]["vision_frozen"] is True
    assert res_w1["integrity"]["ple_engram_frozen"] is True
    assert res_w1["engine_parity"]["mean_abs_trainer_vs_vllm_logp_diff"] == pytest.approx(0.05, abs=1e-3)
    assert res_w1["engine_parity"]["batch_tim_bias"] == pytest.approx(0.05, abs=1e-3)
    # Score Centering cancels constant bias -> mean_tim_correction == 1.0!
    assert res_w1["steps"][0]["mean_tim_correction"] == pytest.approx(1.0, abs=1e-3)
    assert res_w1["steps"][0]["mean_entropy_nats"] > 0.0
    assert (out_adapter_w1 / "adapter_model.safetensors").is_file()
    assert (out_adapter_w1 / "adapter_config.json").is_file()
    assert opt_w1.is_file()
    # Frozen base tensors bit-unchanged!
    assert torch.equal(model.language_model.layers[0].mlp.gate.weight.detach(), router_before)
    assert torch.equal(model.visual.blocks[0].attn.qkv.weight.detach(), visual_before)
    assert torch.equal(model.language_model.layers[2].engram.table.detach(), ple_before)

    # 3. Wave 2: reload Wave-1 flat adapter + persistent AdamW optimizer state (CISPO mode)!
    model_w2 = MockQwen4MoEModel(vocab=32, d=16, inter=12, num_experts=4)
    model_w2.load_state_dict(base_state)
    out_adapter_w2 = tmp_path / "adapters" / "rl_step_2"
    cfg_w2 = Qwen4MoERLConfig(
        model_path="/mock/qwen4",
        joined_jsonl=str(joined_jsonl),
        images_dir=str(tmp_path),
        init_adapter=str(out_adapter_w1),
        ref_adapter=str(out_adapter_w1),
        output_adapter_dir=str(out_adapter_w2),
        init_optimizer=str(opt_w1),
        output_optimizer=str(tmp_path / "opt" / "optim_w2.pt"),
        lora_profile="all_linear_moe",
        lora_r=4,
        lora_alpha=8,
        lr=1e-2,
        policy_loss_mode="cispo",
        tim_correction_mode="tis",
        max_engine_logp_drift=0.50,
    )
    res_w2 = run_moe_rl_update(cfg_w2, model=model_w2, processor=StrictNoRetokenizeProcessor(), dry_run=False)
    assert res_w2["status"] == "PASS"
    assert res_w2["optimizer_loaded"] is True
    assert (out_adapter_w2 / "adapter_model.safetensors").is_file()


def test_rl_hard_drift_abort_guard_blocks_update(tmp_path: Path):
    torch.manual_seed(11)
    model = MockQwen4MoEModel(vocab=32, d=16, inter=12, num_experts=4)
    # Huge synthetic vLLM logprob mismatch (-20.0 vs ~-3.5) MUST trigger hard drift abort!
    bad_eps = _make_mock_rl_episodes(vllm_logprobs_override=[-20.0, -20.0, -20.0])
    joined_jsonl = tmp_path / "bad_drift.jsonl"
    joined_jsonl.write_text("\n".join(json.dumps(ep) for ep in bad_eps) + "\n", encoding="utf-8")

    out_dir = tmp_path / "should_not_save"
    cfg = Qwen4MoERLConfig(
        model_path="/mock/qwen4",
        joined_jsonl=str(joined_jsonl),
        images_dir=str(tmp_path),
        output_adapter_dir=str(out_dir),
        lora_profile="shared_backbone",
        lora_r=4,
        lora_alpha=8,
        max_engine_logp_drift=0.25,
    )
    with pytest.raises(RuntimeError, match="ABORT: FSDP2-vs-vLLM mean"):
        run_moe_rl_update(cfg, model=model, processor=StrictNoRetokenizeProcessor(), dry_run=False)
    assert not (out_dir / "adapter_model.safetensors").exists()


def test_sft_graceful_stop_and_cli_dry_run_entrypoints(tmp_path: Path):
    train_jsonl = tmp_path / "train_sft.jsonl"
    rows = [
        {"sample_id": f"s_{i}", "prompt_token_ids": [1, 2, 3, 4], "output_token_ids": [5, 6, 7], "image_paths": []}
        for i in range(6)
    ]
    train_jsonl.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    # Test SFT CLI dry-run
    sft_cli_res = run_sft_cli(
        [
            "--model-path", "/mock/qwen4",
            "--train-jsonl", str(train_jsonl),
            "--output-dir", str(tmp_path / "sft_cli_out"),
            "--lora-profile", "shared_backbone",
            "--num-epochs", "2",
            "--gradient-accumulation-steps", "2",
            "--dry-run",
        ]
    )
    assert sft_cli_res["mode"] == "dry_run"
    assert sft_cli_res["status"] == "PASS"
    assert sft_cli_res["total_steps"] == 6

    # Test graceful_stop_seconds halts cleanly after step 1 and still saves resumable adapter + optimizer!
    out_gs = tmp_path / "sft_graceful"
    cfg_gs = Qwen4MoESFTConfig(
        model_path="/mock/qwen4",
        train_jsonl=str(train_jsonl),
        output_dir=str(out_gs),
        lora_profile="shared_backbone",
        lora_r=4,
        lora_alpha=8,
        num_epochs=2,
        microbatch_size=1,
        gradient_accumulation_steps=2,
        graceful_stop_seconds=1e-9,
    )
    gs_res = run_qwen4_sft(cfg_gs, model=MockQwen4MoEModel(num_experts=4), processor=StrictNoRetokenizeProcessor())
    assert gs_res["status"] == "GRACEFUL_STOP"
    assert gs_res["graceful_stopped"] is True
    assert gs_res["completed_steps"] == 1
    assert (out_gs / "adapter" / "adapter_model.safetensors").is_file()
    assert (out_gs / "optimizer.pt").is_file()

    # Test RL CLI dry-run
    rl_jsonl = tmp_path / "rl_cli.jsonl"
    rl_jsonl.write_text("\n".join(json.dumps(ep) for ep in _make_mock_rl_episodes()) + "\n", encoding="utf-8")
    rl_cli_res = run_rl_cli(
        [
            "--model-path", "/mock/qwen4",
            "--joined-jsonl", str(rl_jsonl),
            "--images-dir", str(tmp_path),
            "--output-adapter-dir", str(tmp_path / "rl_cli_out"),
            "--policy-loss-mode", "gspo",
            "--tim-correction-mode", "score_centering",
            "--format-reward-weight", "0.1",
            "--dry-run",
        ]
    )
    assert rl_cli_res["mode"] == "dry_run"
    assert rl_cli_res["status"] == "PASS"
    assert rl_cli_res["total_local_turns"] == 2


# ---------------------------------------------------------------------------
# 5. Real Qwen4-35B-A3B Schema Hardening: 3D PEFT target_parameters,
#    Real PLE Layer Selective Offload, Zero-CPU-OOM Streaming + Mmap Loader,
#    and Stage 1 SFT Export Support
# ---------------------------------------------------------------------------


class MockRealQwen4RotaryEmbedding(nn.Module):
    def __init__(self, config: Any) -> None:
        super().__init__()
        dim = int(getattr(config, "head_dim", 8))
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, dim, 2, dtype=torch.float32) / float(dim)))
        self.register_buffer("inv_freq", inv_freq, persistent=False)


class MockRealQwen4NGramEmbedding(nn.Module):
    """Matches real `Qwen4MoeTextNGramEmbedding` (CPU table + CUDA lookup buffers)."""

    def __init__(self, config: Any) -> None:
        super().__init__()
        vocab = int(getattr(config, "ple_vocab_size", 64))
        d = int(getattr(config, "hidden_size", 16))
        self.ngram_embedding = nn.Embedding(vocab, d)
        self.ngram_embedding.weight.requires_grad_(False)
        self.register_buffer("layer_multipliers", torch.tensor([31, 37, 41, 43], dtype=torch.long), persistent=False)
        self.register_buffer(
            "ngram_heads_vocab_sizes", torch.tensor([16, 16, 16, 16], dtype=torch.long), persistent=False
        )
        self.register_buffer("ngram_heads_offsets", torch.tensor([0, 16, 32, 48], dtype=torch.long), persistent=False)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        exec_dev = self.ngram_embedding.weight.device
        idx = (token_ids.long() * self.layer_multipliers[0]) % self.ngram_heads_vocab_sizes[0] + self.ngram_heads_offsets[0]
        return self.ngram_embedding(idx.to(exec_dev)).to(token_ids.device)


class MockRealQwen4PLELayer(nn.Module):
    """Matches real `Qwen4MoeTextPLELayer` on Layer 2 (`ple_embedding` + small CUDA projections)."""

    def __init__(self, config: Any) -> None:
        super().__init__()
        d = int(getattr(config, "hidden_size", 16))
        self.ple_embedding = MockRealQwen4NGramEmbedding(config)
        self.key_proj = nn.Linear(d, d, bias=False)
        self.value_proj = nn.Linear(d, d, bias=False)
        self.norm_key = nn.LayerNorm(d)
        self.norm_query = nn.LayerNorm(d)
        self.norm_conv = nn.LayerNorm(d)
        self.conv1d = nn.Conv1d(d, d, kernel_size=3, padding=1, groups=d, bias=False)

    def forward(self, x: torch.Tensor, token_ids: torch.Tensor) -> torch.Tensor:
        emb = self.ple_embedding(token_ids).to(dtype=x.dtype)
        k = self.norm_key(self.key_proj(emb))
        v = self.value_proj(emb)
        q = self.norm_query(x)
        gate = torch.sigmoid((q * k).mean(dim=-1, keepdim=True))
        gated = gate * v
        conv = self.conv1d(self.norm_conv(gated).transpose(1, 2)).transpose(1, 2)
        return x + gated + 0.1 * conv


class MockRealQwen4Experts3D(nn.Module):
    """Matches real `Qwen4MoeTextExperts`: 3D `gate_up_proj` + `down_proj` nn.Parameters."""

    def __init__(self, num_experts: int, d: int, inter: int) -> None:
        super().__init__()
        self.gate_up_proj = nn.Parameter(torch.randn(num_experts, 2 * inter, d) * 0.02)
        self.down_proj = nn.Parameter(torch.randn(num_experts, d, inter) * 0.02)

    def forward(self, x: torch.Tensor, router_w: torch.Tensor) -> torch.Tensor:
        # Differentiable routed matmul exercising both 3D parameters for PEFT ParamWrapper backward.
        gu = torch.einsum("btd,eid->btei", x, self.gate_up_proj)
        g, u = gu.chunk(2, dim=-1)
        act = F.silu(g) * u
        per_exp = torch.einsum("btei,edi->bted", act, self.down_proj)
        return (per_exp * router_w.unsqueeze(-1)).sum(dim=2)


class MockRealQwen4MoEMLP(nn.Module):
    def __init__(self, d: int, inter: int, num_experts: int = 4) -> None:
        super().__init__()
        self.gate = nn.Linear(d, num_experts, bias=False)
        self.shared_expert = MockExpertFFN(d, inter)
        self.shared_expert_gate = nn.Linear(d, 1, bias=False)
        self.experts = MockRealQwen4Experts3D(num_experts, d, inter)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        router_w = F.softmax(self.gate(x), dim=-1)
        shared_scale = torch.sigmoid(self.shared_expert_gate(x))
        return shared_scale * self.shared_expert(x) + self.experts(x, router_w)


class MockRealQwen4DecoderLayer(nn.Module):
    def __init__(self, config: Any, *, is_qsa: bool, has_ple: bool = False) -> None:
        super().__init__()
        d = int(config.hidden_size)
        inter = int(config.moe_intermediate_size)
        num_experts = int(config.num_experts)
        self.input_layernorm = nn.LayerNorm(d)
        self.post_attention_layernorm = nn.LayerNorm(d)
        if is_qsa:
            self.self_attn = MockQSAAttn(d)
        else:
            self.linear_attn = MockDeltaNetAttn(d)
        self.mlp = MockRealQwen4MoEMLP(d, inter, num_experts=num_experts)
        if has_ple:
            self.ple = MockRealQwen4PLELayer(config)

    def forward(self, x: torch.Tensor, token_ids: torch.Tensor) -> torch.Tensor:
        if hasattr(self, "ple"):
            x = self.ple(x, token_ids)
        attn_mod = self.self_attn if hasattr(self, "self_attn") else self.linear_attn
        x = x + attn_mod(self.input_layernorm(x))
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x


class MockRealQwen4Model(nn.Module):
    """Mini real-schema `Qwen4MoeForConditionalGeneration` (`model.language_model.layers.{i}`)."""

    def __init__(self, config: Any | None = None) -> None:
        super().__init__()
        if config is None:
            config = _MockHFConfig(
                use_cache=True,
                model_type="qwen4_moe",
                vocab_size=32,
                hidden_size=16,
                moe_intermediate_size=12,
                num_experts=4,
                ple_vocab_size=64,
                head_dim=8,
                tie_word_embeddings=False,
            )
        self.config = config
        d = int(config.hidden_size)
        vocab = int(config.vocab_size)
        self.model = nn.Module()
        self.model.visual = MockVisualEncoder(d)
        self.model.language_model = nn.Module()
        self.model.language_model.embed_tokens = nn.Embedding(vocab, d)
        self.model.language_model.rotary_emb = MockRealQwen4RotaryEmbedding(config)
        self.model.language_model.layers = nn.ModuleList(
            [
                MockRealQwen4DecoderLayer(config, is_qsa=False, has_ple=False),
                MockRealQwen4DecoderLayer(config, is_qsa=False, has_ple=False),
                MockRealQwen4DecoderLayer(config, is_qsa=False, has_ple=True),
                MockRealQwen4DecoderLayer(config, is_qsa=True, has_ple=False),
            ]
        )
        self.model.language_model.norm = nn.LayerNorm(d)
        self.lm_head = nn.Linear(d, vocab, bias=False)
        self.grad_ckpt_calls: list[dict[str, Any]] = []
        self.last_logits_to_keep: int | None = None

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs: dict[str, Any] | None = None) -> None:
        self.grad_ckpt_calls.append(dict(gradient_checkpointing_kwargs or {}))

    def prepare_inputs_for_generation(self, input_ids: torch.Tensor, **kwargs: Any) -> dict[str, Any]:
        return {"input_ids": input_ids, **kwargs}

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        pixel_values: torch.Tensor | None = None,
        image_grid_thw: torch.Tensor | None = None,
        logits_to_keep: int | None = None,
        use_cache: bool = False,
        **kwargs: Any,
    ) -> SimpleNamespace:
        self.last_logits_to_keep = logits_to_keep
        h = self.model.language_model.embed_tokens(input_ids)
        for layer in self.model.language_model.layers:
            h = layer(h, input_ids)
        h = self.model.language_model.norm(h)
        if logits_to_keep is not None and logits_to_keep > 0:
            h = h[:, -logits_to_keep:, :]
        return SimpleNamespace(logits=self.lm_head(h))


def test_peft_3d_target_parameters_split_audit_save_and_training(tmp_path: Path):
    from peft import LoraConfig, get_peft_model

    model = MockRealQwen4Model()

    # 1. split_qwen4_lora_targets separates nn.Linear target_modules from 3D target_parameters in exact order!
    mods_all, params_all = split_qwen4_lora_targets(model, profile="all_linear_moe", include_deltanet_in_proj=False)
    assert len(mods_all) == 4 + 3 + 4 * 3  # QSA(4) + 3x DeltaNet out_proj + 4x shared_expert(3)
    assert params_all == ["mlp.experts.gate_up_proj", "mlp.experts.down_proj"]
    assert not any("ple" in m or "visual" in m or m.endswith(".gate") or "shared_expert_gate" in m for m in mods_all)

    mods_shared, params_shared = split_qwen4_lora_targets(model, profile="shared_backbone")
    assert mods_shared == mods_all
    assert params_shared == []

    # 2. Wrap with PEFT target_modules + target_parameters and verify parameter classification & export!
    peft_model = get_peft_model(
        model,
        LoraConfig(
            r=4,
            lora_alpha=8,
            lora_dropout=0.0,
            target_modules=mods_all,
            target_parameters=params_all,
            bias="none",
            task_type="CAUSAL_LM",
        ),
        adapter_name="policy",
    )
    param_names = [n for n, _ in peft_model.named_parameters()]
    assert any("mlp.experts.base_layer.lora_A.policy.weight" in n for n in param_names)
    assert any("mlp.experts.lora_A.policy.weight" in n for n in param_names)

    # Direct classification check on flat vLLM / PEFT 0.22 3D expert keys.
    assert (
        classify_qwen4_param("base_model.model.model.language_model.layers.0.mlp.experts.base_layer.lora_A.weight")
        == "routed_experts"
    )
    assert (
        classify_qwen4_param("base_model.model.model.language_model.layers.0.mlp.experts.lora_A.weight")
        == "routed_experts"
    )

    summary = summarize_trainable_params(peft_model, strict=True)
    assert summary["safe"] is True
    assert summary["router_gate_trainable"] == 0
    assert summary["vision_trainable"] == 0
    assert summary["ple_engram_trainable"] == 0
    assert summary["by_category"]["routed_experts"]["trainable"] > 0
    assert summary["by_category"]["shared_expert"]["trainable"] > 0
    assert summary["by_category"]["attention"]["trainable"] > 0
    assert summary["by_category"]["deltanet"]["trainable"] > 0

    # Export flat vLLM-compatible LoRA adapter & verify exact key layout + config target_parameters order!
    out_lora = tmp_path / "lora_3d_flat"
    receipt = save_fsdp2_lora_adapter(peft_model, out_lora, adapter_name="policy", rank=0)
    assert receipt["written_by_rank"] is True
    saved_cfg = json.loads((out_lora / "adapter_config.json").read_text(encoding="utf-8"))
    assert saved_cfg["target_parameters"] == ["mlp.experts.gate_up_proj", "mlp.experts.down_proj"]
    saved_w = load_file(str(out_lora / "adapter_model.safetensors"))
    assert "base_model.model.model.language_model.layers.0.mlp.experts.base_layer.lora_A.weight" in saved_w
    assert "base_model.model.model.language_model.layers.0.mlp.experts.lora_A.weight" in saved_w

    # 3. End-to-end RL wave with 3D target_parameters AND separate ref_adapter (tests deferred Pass 0b swap!).
    torch.manual_seed(13)
    m_rl = MockRealQwen4Model()
    eps = _make_mock_rl_episodes()
    m_rl.eval()
    with torch.no_grad():
        for ep in eps:
            t = ep["turns"][0]
            full_ids = torch.tensor([t["prompt_token_ids"] + t["output_token_ids"]], dtype=torch.long)
            out = m_rl(full_ids, logits_to_keep=len(t["output_token_ids"]) + 1)
            lps = gather_response_logprobs(out.logits, full_ids, len(t["prompt_token_ids"]), len(t["output_token_ids"]))
            t["output_logprobs"] = [float(x) for x in lps.tolist()]
    joined_jsonl = tmp_path / "rl_3d.jsonl"
    joined_jsonl.write_text("\n".join(json.dumps(ep) for ep in eps) + "\n", encoding="utf-8")

    rl_out = tmp_path / "rl_3d_out"
    rl_cfg = Qwen4MoERLConfig(
        model_path="/mock/qwen4",
        joined_jsonl=str(joined_jsonl),
        images_dir=str(tmp_path),
        ref_adapter=str(out_lora),
        output_adapter_dir=str(rl_out),
        lora_profile="all_linear_moe",
        lora_r=4,
        lora_alpha=8,
        lr=1e-2,
        beta_kl=0.002,
        max_engine_logp_drift=0.5,
    )
    rl_res = run_moe_rl_update(rl_cfg, model=m_rl, processor=StrictNoRetokenizeProcessor(), dry_run=False)
    assert rl_res["status"] == "PASS"
    assert rl_res["lora_target_parameters"] == ["mlp.experts.gate_up_proj", "mlp.experts.down_proj"]
    assert rl_res["trainable_params"]["by_category"]["routed_experts"]["trainable"] > 0
    assert rl_res["integrity"]["router_gate_frozen"] is True
    assert rl_res["integrity"]["ple_engram_frozen"] is True


def test_real_ple_layer_selective_cpu_offload_and_fsdp2_ignored_params():
    model = MockRealQwen4Model()
    # Freeze all PLE params as required in real Qwen4 training.
    for n, p in model.named_parameters():
        if is_ple_engram_module(n):
            p.requires_grad_(False)

    # All ple.* modules remain forbidden for LoRA (`is_ple_engram_module`),
    # while ONLY `ngram_embedding.weight` is CPU-offloaded (`is_ple_cpu_offload_param`)!
    assert is_ple_engram_module("model.language_model.layers.2.ple.key_proj.weight") is True
    assert is_ple_engram_module("model.language_model.layers.2.ple.ple_embedding.ngram_embedding.weight") is True
    assert is_ple_cpu_offload_param("model.language_model.layers.2.ple.key_proj.weight") is False
    assert is_ple_cpu_offload_param("model.language_model.layers.2.ple.value_proj.weight") is False
    assert is_ple_cpu_offload_param("model.language_model.layers.2.ple.conv1d.weight") is False
    assert is_ple_cpu_offload_param("model.language_model.layers.2.ple.ple_embedding.ngram_embedding.weight") is True

    ngram_param = model.model.language_model.layers[2].ple.ple_embedding.ngram_embedding.weight
    shard_calls: list[tuple[nn.Module, dict[str, Any]]] = []

    def _fake_fully_shard(mod: nn.Module, *, mp_policy=None, reshard_after_forward=True, ignored_params=None, mesh=None):
        shard_calls.append((mod, {"ignored_params": ignored_params}))
        return mod

    with (
        patch("g1.training.qwen4_moe.fsdp2_runtime.dist.is_available", return_value=True),
        patch("g1.training.qwen4_moe.fsdp2_runtime.dist.is_initialized", return_value=True),
        patch("torch.distributed.fsdp.fully_shard", side_effect=_fake_fully_shard),
    ):
        apply_qwen4_fsdp2(model, mp_dtype=torch.bfloat16, reshard_after_forward=True, enable_grad_ckpt=True)

    # Layer 2 & root MUST ignore ONLY ngram_embedding.weight, letting ple.key_proj/conv1d live on CUDA!
    assert len(shard_calls) == 5
    assert shard_calls[2][1]["ignored_params"] == {ngram_param}
    assert shard_calls[4][1]["ignored_params"] == {ngram_param}
    assert model._qwen4_fsdp2_report.ignored_ple_param_count == 1

    # Verify verify_ple_cpu_offload ALLOWS small ple.key_proj on CUDA (frozen),
    # while REJECTING ngram_embedding.weight on CUDA or any trainable ple param!
    class _FakeParam:
        def __init__(self, dev_type: str, req_grad: bool = False, n: int = 128) -> None:
            self.device = SimpleNamespace(type=dev_type)
            self.requires_grad = req_grad
            self._n = n

        def numel(self) -> int:
            return self._n

        def element_size(self) -> int:
            return 2

    class _FakeHybridPLEModel(nn.Module):
        def __init__(self, *, ngram_dev: str = "cpu", ngram_grad: bool = False) -> None:
            super().__init__()
            self._entries = [
                ("model.language_model.layers.2.ple.ple_embedding.ngram_embedding.weight", _FakeParam(ngram_dev, ngram_grad, 1024)),
                ("model.language_model.layers.2.ple.key_proj.weight", _FakeParam("cuda", False, 256)),
                ("model.language_model.layers.2.ple.conv1d.weight", _FakeParam("cuda", False, 64)),
            ]

        def named_parameters(self, prefix: str = "", recurse: bool = True, remove_duplicate: bool = True):
            yield from self._entries

    rep_ok = verify_ple_cpu_offload(_FakeHybridPLEModel(ngram_dev="cpu", ngram_grad=False), shared_mmap=True, strict=True)
    assert rep_ok.ok is True
    assert rep_ok.num_ple_tensors == 1
    assert rep_ok.ple_param_names == ["model.language_model.layers.2.ple.ple_embedding.ngram_embedding.weight"]

    with pytest.raises(RuntimeError, match="misplaced on CUDA"):
        verify_ple_cpu_offload(_FakeHybridPLEModel(ngram_dev="cuda"), strict=True)

    with pytest.raises(RuntimeError, match="requires_grad=False"):
        verify_ple_cpu_offload(_FakeHybridPLEModel(ngram_dev="cpu", ngram_grad=True), strict=True)


def test_streaming_safetensors_ple_shard_mmap_and_load_qwen4_fsdp2_model(tmp_path: Path):
    from peft import LoraConfig, get_peft_model

    torch.manual_seed(123)
    cfg = _MockHFConfig(
        use_cache=True,
        model_type="qwen4_moe",
        vocab_size=32,
        hidden_size=16,
        moe_intermediate_size=12,
        num_experts=4,
        ple_vocab_size=64,
        head_dim=8,
        tie_word_embeddings=False,
    )
    # Build a BF16 reference real-schema Qwen4 model (keeping FP32 non-persistent inv_freq intact)
    # and serialize it into a multi-shard safetensors checkpoint with split Layer-2 PLE `ngram_embedding.shard_{0..3}.weight`!
    prev_ref_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.bfloat16)
        ref_model = MockRealQwen4Model(cfg)
    finally:
        torch.set_default_dtype(prev_ref_dtype)
    ref_sd = {k: v.detach().cpu().contiguous() for k, v in ref_model.state_dict().items()}
    ple_key = "model.language_model.layers.2.ple.ple_embedding.ngram_embedding.weight"
    assert ple_key in ref_sd
    ple_full = ref_sd[ple_key]
    ple_shards = torch.chunk(ple_full, 4, dim=0)
    assert len(ple_shards) == 4 and all(tuple(s.shape) == (16, 16) for s in ple_shards)

    ckpt_dir = tmp_path / "qwen4_ckpt"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    shard1: dict[str, torch.Tensor] = {}
    shard2: dict[str, torch.Tensor] = {}
    shard3: dict[str, torch.Tensor] = {}

    non_ple_keys = [k for k in sorted(ref_sd) if k != ple_key]
    mid = len(non_ple_keys) // 2
    for k in non_ple_keys[:mid]:
        shard1[k] = ref_sd[k]
    for k in non_ple_keys[mid:]:
        shard2[k] = ref_sd[k]
    # Spread the 4 PLE shards across shard2 and shard3, plus add an ignored MTP auxiliary key!
    ple_prefix = ple_key[: -len(".weight")]
    shard2[f"{ple_prefix}.shard_0.weight"] = ple_shards[0].contiguous()
    shard2[f"{ple_prefix}.shard_1.weight"] = ple_shards[1].contiguous()
    shard3[f"{ple_prefix}.shard_2.weight"] = ple_shards[2].contiguous()
    shard3[f"{ple_prefix}.shard_3.weight"] = ple_shards[3].contiguous()
    shard3["mtp.fc.weight"] = torch.ones((16, 16), dtype=torch.bfloat16)

    save_file(shard1, str(ckpt_dir / "model-00001-of-00003.safetensors"))
    save_file(shard2, str(ckpt_dir / "model-00002-of-00003.safetensors"))
    save_file(shard3, str(ckpt_dir / "model-00003-of-00003.safetensors"))

    weight_map: dict[str, str] = {}
    for k in shard1:
        weight_map[k] = "model-00001-of-00003.safetensors"
    for k in shard2:
        weight_map[k] = "model-00002-of-00003.safetensors"
    for k in shard3:
        weight_map[k] = "model-00003-of-00003.safetensors"
    (ckpt_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 0}, "weight_map": weight_map}, indent=2),
        encoding="utf-8",
    )

    # Part A: Direct `load_safetensors_into_qwen4_fsdp2` on a meta PEFT 3D model!
    prev_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.bfloat16)
        with torch.device("meta"):
            meta_base = MockRealQwen4Model(cfg)
    finally:
        torch.set_default_dtype(prev_dtype)

    t_mods, t_params = split_qwen4_lora_targets(meta_base, profile="all_linear_moe")
    meta_peft = get_peft_model(
        meta_base,
        LoraConfig(
            r=4,
            lora_alpha=8,
            target_modules=t_mods,
            target_parameters=t_params,
            bias="none",
            task_type="CAUSAL_LM",
        ),
        adapter_name="policy",
    )
    _materialize_non_ple_to_empty(meta_peft, torch.device("cpu"))
    ple_cache = tmp_path / "ple-cache-bf16.bin"
    load_rep = load_safetensors_into_qwen4_fsdp2(
        meta_peft,
        ckpt_dir,
        ple_cache_path=ple_cache,
        device="cpu",
        rank=0,
        world_size=1,
    )
    assert ple_cache.is_file()
    assert ple_cache.stat().st_size == ple_full.numel() * ple_full.element_size()
    assert load_rep["missing_param_keys"] == []
    assert load_rep["ple_loaded_keys"] == [ple_key]
    assert load_rep["unexpected_keys_count"] == 1  # mtp.fc.weight cleanly ignored!

    # Zero meta parameters remain!
    assert all(p.device.type != "meta" for _, p in meta_peft.named_parameters())

    # Exact bit-for-bit equality for PLE table AND every single base parameter (including double-wrapped 3D experts)!
    loaded_ple = meta_peft.base_model.model.model.language_model.layers[2].ple.ple_embedding.ngram_embedding.weight
    assert loaded_ple.device.type == "cpu"
    assert loaded_ple.requires_grad is False
    assert torch.equal(loaded_ple, ple_full)

    loaded_base_checked = 0
    for pname, param in meta_peft.named_parameters():
        if "lora_" in pname:
            continue
        canon = pname.removeprefix("base_model.model.")
        while ".base_layer." in canon:
            canon = canon.replace(".base_layer.", ".")
        assert canon in ref_sd, f"Unexpected param {pname} -> {canon}"
        assert torch.equal(param.detach().cpu(), ref_sd[canon]), f"Bit mismatch on {pname} ({canon})"
        loaded_base_checked += 1
    assert loaded_base_checked == len(ref_sd)

    # Part B: Full `load_qwen4_fsdp2_model` pipeline (meta -> PEFT 3D -> FSDP2 -> to_empty ->
    # streaming safetensors -> PLE mmap cache reuse -> non-persistent buffer recompute -> init_adapter)!
    saved_init_dir = tmp_path / "init_lora_3d"
    # Perturb LoRA weights and save as init_adapter to verify load_lora_adapter_into_fsdp2 roundtrip.
    with torch.no_grad():
        for n, p in meta_peft.named_parameters():
            if "lora_" in n:
                p.fill_(0.03125)
    save_fsdp2_lora_adapter(meta_peft, saved_init_dir, adapter_name="policy", rank=0)

    def _fake_from_config(config_obj: Any, **kwargs: Any) -> nn.Module:
        return MockRealQwen4Model(config_obj)

    with (
        patch("transformers.AutoConfig.from_pretrained", return_value=cfg),
        patch("transformers.AutoModelForImageTextToText.from_config", side_effect=_fake_from_config),
    ):
        loaded_model = load_qwen4_fsdp2_model(
            ckpt_dir,
            lora_profile="all_linear_moe",
            lora_r=4,
            lora_alpha=8,
            adapter_name="policy",
            init_adapter=str(saved_init_dir),
            mp_dtype=torch.bfloat16,
            ple_cache_path=ple_cache,
            device="cpu",
        )

    assert all(p.device.type != "meta" for _, p in loaded_model.named_parameters())
    assert all(b.device.type != "meta" for _, b in loaded_model.named_buffers() if b is not None)
    assert loaded_model._qwen4_ple_report.ok is True
    assert loaded_model._qwen4_param_summary["safe"] is True
    assert loaded_model._qwen4_lora_target_parameters == ["mlp.experts.gate_up_proj", "mlp.experts.down_proj"]

    # Non-persistent buffers (`inv_freq`, `layer_multipliers`, `ngram_heads_*`) MUST be recomputed bit-exact!
    inner = loaded_model.base_model.model
    assert torch.equal(
        inner.model.language_model.rotary_emb.inv_freq,
        ref_model.model.language_model.rotary_emb.inv_freq,
    )
    ple_emb_loaded = inner.model.language_model.layers[2].ple.ple_embedding
    ple_emb_ref = ref_model.model.language_model.layers[2].ple.ple_embedding
    assert torch.equal(ple_emb_loaded.layer_multipliers, ple_emb_ref.layer_multipliers)
    assert torch.equal(ple_emb_loaded.ngram_heads_vocab_sizes, ple_emb_ref.ngram_heads_vocab_sizes)
    assert torch.equal(ple_emb_loaded.ngram_heads_offsets, ple_emb_ref.ngram_heads_offsets)
    assert torch.equal(ple_emb_loaded.ngram_embedding.weight, ple_full)

    # Verify init_adapter weights loaded into LoRA tensors & forward produces finite logits!
    for n, p in loaded_model.named_parameters():
        if "lora_" in n:
            assert torch.allclose(p.detach().float(), torch.full_like(p.detach().float(), 0.03125))
    out = loaded_model(input_ids=torch.tensor([[1, 2, 3, 4]], dtype=torch.long))
    assert torch.isfinite(out.logits).all()


def test_qwen4_sft_prompt_normalization_relative_images_and_stage1_export(tmp_path: Path):
    # 1. Verify Qwen4 prompt normalization matches serve_qwen4_vllm.normalize_qwen4_prompt + idempotency.
    raw_prompt = "<|im_start|>user\nClick OK.<|im_end|>\n<|im_start|>assistant\n<think>\n"
    norm_once = normalize_qwen4_prompt(raw_prompt, reasoning_effort="high")
    assert norm_once.startswith("<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n")
    assert norm_once.endswith("<|im_start|>assistant\n<think>")
    assert normalize_qwen4_prompt(norm_once, reasoning_effort="high") == norm_once

    # 2. Build Stage 1 `export-gpt55-5k-reasoning/train.jsonl`-schema fixture with relative image_paths.
    export_dir = tmp_path / "export-gpt55-5k-reasoning"
    img_dir = export_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    img_file = img_dir / "shot_0.png"
    Image.new("RGB", (16, 16), color=(20, 40, 60)).save(img_file)

    assert resolve_sft_image_paths(["images/shot_0.png"], base_dir=export_dir) == [str(img_file.resolve())]

    train_jsonl = export_dir / "train.jsonl"
    export_rows = [
        {
            "sample_id": f"stage1_{i}",
            "trajectory_id": f"traj_{i}",
            "trajectory_step_index": 0,
            "trajectory_step_count": 1,
            "prompt": raw_prompt,
            "response": "mismatched text that would fail Qwen3.5 ActionCollator strict decode check!",
            "response_tokens": [7, 8, 9 + i],
            "tokenization": "native_prompt_response_concat_v1",
            "prompt_tokens": 5,
            "supervised_tokens": 3,
            "image_paths": ["images/shot_0.png"],
        }
        for i in range(2)
    ]
    train_jsonl.write_text("\n".join(json.dumps(r) for r in export_rows) + "\n", encoding="utf-8")

    class _MockQwen4VLProcessor:
        def __init__(self) -> None:
            self.calls: list[dict[str, Any]] = []

        def __call__(
            self,
            *,
            text: str,
            images: list[Any] | None = None,
            return_tensors: str = "pt",
            padding: bool = False,
            truncation: bool = False,
            add_special_tokens: bool = False,
        ) -> dict[str, torch.Tensor]:
            assert return_tensors == "pt"
            assert padding is False and truncation is False and add_special_tokens is False
            self.calls.append({"text": text, "num_images": len(images or [])})
            return {
                "input_ids": torch.tensor([[1, 2, 3, 4, 5]], dtype=torch.long),
                "attention_mask": torch.ones((1, 5), dtype=torch.long),
                "token_type_ids": torch.tensor([[0, 1, 1, 0, 0]], dtype=torch.long),
                "mm_token_type_ids": torch.tensor([[0, 1, 1, 0, 0]], dtype=torch.long),
                "pixel_values": torch.ones((4, 3), dtype=torch.float32),
                "image_grid_thw": torch.tensor([[1, 2, 2]], dtype=torch.long),
            }

        @property
        def tokenizer(self) -> Any:
            raise AssertionError("Should concatenate response_tokens directly without invoking tokenizer decode!")

    proc = _MockQwen4VLProcessor()
    img_cache: dict[str, Any] = {}
    inputs, p_len, r_len = _prepare_sft_turn_tensors(
        proc,
        export_rows[0],
        torch.device("cpu"),
        max_seq_len=64,
        image_cache=img_cache,
        image_base_dir=export_dir,
        reasoning_effort="high",
    )
    assert p_len == 5 and r_len == 3
    assert proc.calls[0]["text"] == norm_once
    assert proc.calls[0]["num_images"] == 1
    assert str(img_file.resolve()) in img_cache
    assert inputs["input_ids"].tolist() == [[1, 2, 3, 4, 5, 7, 8, 9]]
    assert inputs["attention_mask"].tolist() == [[1, 1, 1, 1, 1, 1, 1, 1]]
    assert inputs["token_type_ids"].tolist() == [[0, 1, 1, 0, 0, 0, 0, 0]]
    assert inputs["mm_token_type_ids"].tolist() == [[0, 1, 1, 0, 0, 0, 0, 0]]
    assert tuple(inputs["pixel_values"].shape) == (4, 3)

    # Full end-to-end SFT run on the Stage 1 export JSONL with 3D MockRealQwen4Model!
    out_dir = tmp_path / "sft_stage1_out"
    sft_cfg = Qwen4MoESFTConfig(
        model_path="/mock/qwen4",
        train_jsonl=str(train_jsonl),
        output_dir=str(out_dir),
        lora_profile="all_linear_moe",
        lora_r=4,
        lora_alpha=8,
        num_epochs=1,
        microbatch_size=1,
        gradient_accumulation_steps=2,
        learning_rate=1e-2,
        entropy_audit_fractions=(1.0,),
    )
    sft_res = run_qwen4_sft(sft_cfg, model=MockRealQwen4Model(), processor=proc, dry_run=False)
    assert sft_res["status"] == "PASS"
    assert sft_res["completed_steps"] == 1
    assert sft_res["lora_target_parameters"] == ["mlp.experts.gate_up_proj", "mlp.experts.down_proj"]
    assert sft_res["trainable_params"]["by_category"]["routed_experts"]["trainable"] > 0
    assert sft_res["trainable_params"]["router_gate_trainable"] == 0
    assert sft_res["trainable_params"]["ple_engram_trainable"] == 0

    # 3. Verify trust_remote_code=True & load_qwen4_fsdp2_model wiring when model=None in SFT!
    seen_proc_kwargs: list[dict[str, Any]] = []
    seen_load_kwargs: list[dict[str, Any]] = []

    def _fake_auto_proc(model_path: str, **kwargs: Any) -> Any:
        seen_proc_kwargs.append({"model_path": model_path, **kwargs})
        return _MockQwen4VLProcessor()

    def _fake_load_qwen4(model_path: str, **kwargs: Any) -> nn.Module:
        seen_load_kwargs.append({"model_path": model_path, **kwargs})
        from peft import LoraConfig, get_peft_model

        m = MockRealQwen4Model()
        for n, p in m.named_parameters():
            if is_ple_engram_module(n):
                p.requires_grad_(False)
        tm, tp = split_qwen4_lora_targets(m, profile=kwargs["lora_profile"])
        pm = get_peft_model(
            m,
            LoraConfig(
                r=kwargs["lora_r"],
                lora_alpha=kwargs["lora_alpha"],
                target_modules=tm,
                target_parameters=tp or None,
                bias="none",
                task_type="CAUSAL_LM",
            ),
            adapter_name=kwargs["adapter_name"],
        )
        pm._qwen4_ple_report = verify_ple_cpu_offload(pm, strict=True)
        pm._qwen4_param_summary = summarize_trainable_params(pm, strict=True)
        pm._qwen4_lora_target_modules = tm
        pm._qwen4_lora_target_parameters = tp
        return pm

    with (
        patch("transformers.AutoProcessor.from_pretrained", side_effect=_fake_auto_proc),
        patch("g1.training.qwen4_moe.sft_trainer.load_qwen4_fsdp2_model", side_effect=_fake_load_qwen4),
    ):
        sft_auto_res = run_qwen4_sft(
            Qwen4MoESFTConfig(
                model_path="/mock/qwen4-real",
                train_jsonl=str(train_jsonl),
                output_dir=str(tmp_path / "sft_auto_out"),
                lora_profile="all_linear_moe",
                lora_r=4,
                lora_alpha=8,
                num_epochs=1,
                microbatch_size=1,
                gradient_accumulation_steps=2,
                entropy_audit_fractions=(1.0,),
            ),
            model=None,
            processor=None,
            dry_run=False,
        )
    assert sft_auto_res["status"] == "PASS"
    assert seen_proc_kwargs[0]["trust_remote_code"] is True
    assert seen_load_kwargs[0]["model_path"] == "/mock/qwen4-real"
    assert seen_load_kwargs[0]["lora_profile"] == "all_linear_moe"


def test_streaming_safetensors_single_file_and_dtensor_sharded_copy(tmp_path: Path):
    # 1. Single-file `model.safetensors` checkpoint (without index.json) + unsplit PLE mmap!
    torch.manual_seed(99)
    cfg = _MockHFConfig(
        use_cache=True,
        model_type="qwen4_moe",
        vocab_size=32,
        hidden_size=16,
        moe_intermediate_size=12,
        num_experts=4,
        ple_vocab_size=32,
        head_dim=8,
        tie_word_embeddings=False,
    )
    prev_dt = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.bfloat16)
        ref = MockRealQwen4Model(cfg)
    finally:
        torch.set_default_dtype(prev_dt)

    single_dir = tmp_path / "single_ckpt"
    single_dir.mkdir(parents=True, exist_ok=True)
    ref_sd = {k: v.detach().cpu().contiguous() for k, v in ref.state_dict().items()}
    save_file(ref_sd, str(single_dir / "model.safetensors"))

    try:
        torch.set_default_dtype(torch.bfloat16)
        with torch.device("meta"):
            meta_m = MockRealQwen4Model(cfg)
    finally:
        torch.set_default_dtype(prev_dt)

    ple_cache = tmp_path / "single-ple.bin"
    rep = load_safetensors_into_qwen4_fsdp2(meta_m, single_dir, ple_cache_path=ple_cache, device="cpu")
    assert rep["num_shard_files"] == 1
    assert rep["missing_param_keys"] == []
    assert all(p.device.type != "meta" for _, p in meta_m.named_parameters())
    for k, v in ref_sd.items():
        loaded_p = meta_m.get_parameter(k)
        assert torch.equal(loaded_p.detach().cpu(), v), f"Single-file mismatch on {k}"

    # 2. Verify DTensor uneven dim-0 local slice copy across simulated 2 ranks (both 2D and 3D!).
    from g1.training.qwen4_moe.fsdp2_runtime import _copy_full_tensor_into_target

    class _FakeMesh:
        def __init__(self, world: int, rank_idx: int) -> None:
            self._world = world
            self._rank = rank_idx

        def size(self, dim: int = 0) -> int:
            return self._world

        def get_local_rank(self, dim: int = 0) -> int:
            return self._rank

    class _FakeShard0:
        dim = 0

    class _FakeDTensorParam:
        def __init__(self, global_shape: tuple[int, ...], local_tensor: torch.Tensor, world: int, rank_idx: int) -> None:
            self.shape = torch.Size(global_shape)
            self._local_tensor = local_tensor
            self.placements = (_FakeShard0(),)
            self.device_mesh = _FakeMesh(world, rank_idx)

    full_2d = torch.randn(17, 8, dtype=torch.bfloat16)
    full_3d = torch.randn(7, 10, 8, dtype=torch.bfloat16)
    r0_2d = _FakeDTensorParam((17, 8), torch.empty((9, 8), dtype=torch.bfloat16), 2, 0)
    r1_2d = _FakeDTensorParam((17, 8), torch.empty((8, 8), dtype=torch.bfloat16), 2, 1)
    r0_3d = _FakeDTensorParam((7, 10, 8), torch.empty((4, 10, 8), dtype=torch.bfloat16), 2, 0)
    r1_3d = _FakeDTensorParam((7, 10, 8), torch.empty((3, 10, 8), dtype=torch.bfloat16), 2, 1)

    dummy_parent = nn.Module()
    _copy_full_tensor_into_target(r0_2d, full_2d, dummy_parent, "w2d")  # type: ignore[arg-type]
    _copy_full_tensor_into_target(r1_2d, full_2d, dummy_parent, "w2d")  # type: ignore[arg-type]
    _copy_full_tensor_into_target(r0_3d, full_3d, dummy_parent, "w3d")  # type: ignore[arg-type]
    _copy_full_tensor_into_target(r1_3d, full_3d, dummy_parent, "w3d")  # type: ignore[arg-type]

    assert torch.equal(torch.cat([r0_2d._local_tensor, r1_2d._local_tensor], dim=0), full_2d)
    assert torch.equal(torch.cat([r0_3d._local_tensor, r1_3d._local_tensor], dim=0), full_3d)


def test_rl_learner_model_none_trust_remote_code_and_load_qwen4_fsdp2_model(tmp_path: Path):
    from peft import LoraConfig, get_peft_model

    torch.manual_seed(29)
    base_m = MockRealQwen4Model()
    for n, p in base_m.named_parameters():
        if is_ple_engram_module(n):
            p.requires_grad_(False)

    eps = _make_mock_rl_episodes()
    base_m.eval()
    with torch.no_grad():
        for ep in eps:
            t = ep["turns"][0]
            full_ids = torch.tensor([t["prompt_token_ids"] + t["output_token_ids"]], dtype=torch.long)
            out = base_m(full_ids, logits_to_keep=len(t["output_token_ids"]) + 1)
            lps = gather_response_logprobs(out.logits, full_ids, len(t["prompt_token_ids"]), len(t["output_token_ids"]))
            t["output_logprobs"] = [float(x) for x in lps.tolist()]
    joined_jsonl = tmp_path / "rl_auto.jsonl"
    joined_jsonl.write_text("\n".join(json.dumps(ep) for ep in eps) + "\n", encoding="utf-8")

    seen_proc_kwargs: list[dict[str, Any]] = []
    seen_load_kwargs: list[dict[str, Any]] = []

    def _fake_auto_proc(model_path: str, **kwargs: Any) -> Any:
        seen_proc_kwargs.append({"model_path": model_path, **kwargs})
        return StrictNoRetokenizeProcessor()

    def _fake_load_qwen4(model_path: str, **kwargs: Any) -> nn.Module:
        seen_load_kwargs.append({"model_path": model_path, **kwargs})
        tm, tp = split_qwen4_lora_targets(base_m, profile=kwargs["lora_profile"])
        pm = get_peft_model(
            base_m,
            LoraConfig(
                r=kwargs["lora_r"],
                lora_alpha=kwargs["lora_alpha"],
                target_modules=tm,
                target_parameters=tp or None,
                bias="none",
                task_type="CAUSAL_LM",
            ),
            adapter_name=kwargs["adapter_name"],
        )
        pm._qwen4_ple_report = verify_ple_cpu_offload(pm, strict=True)
        pm._qwen4_param_summary = summarize_trainable_params(pm, strict=True)
        pm._qwen4_lora_target_modules = tm
        pm._qwen4_lora_target_parameters = tp
        pm._qwen4_deferred_ref_adapter = ""
        return pm

    with (
        patch("transformers.AutoProcessor.from_pretrained", side_effect=_fake_auto_proc),
        patch("g1.training.qwen4_moe.rl_learner.load_qwen4_fsdp2_model", side_effect=_fake_load_qwen4),
    ):
        res = run_moe_rl_update(
            Qwen4MoERLConfig(
                model_path="/mock/qwen4-real",
                joined_jsonl=str(joined_jsonl),
                images_dir=str(tmp_path),
                output_adapter_dir=str(tmp_path / "rl_auto_out"),
                lora_profile="all_linear_moe",
                lora_r=4,
                lora_alpha=8,
                lr=1e-2,
                ple_cache_path=str(tmp_path / "custom-ple.bin"),
                max_engine_logp_drift=0.5,
            ),
            model=None,
            processor=None,
            dry_run=False,
        )

    assert res["status"] == "PASS"
    assert seen_proc_kwargs[0]["trust_remote_code"] is True
    assert seen_load_kwargs[0]["model_path"] == "/mock/qwen4-real"
    assert seen_load_kwargs[0]["ple_cache_path"] == str(tmp_path / "custom-ple.bin")
    assert res["lora_target_parameters"] == ["mlp.experts.gate_up_proj", "mlp.experts.down_proj"]



