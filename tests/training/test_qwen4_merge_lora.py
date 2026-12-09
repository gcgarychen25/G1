"""Comprehensive unit tests for streaming 2D + PEFT 0.22 3D ParamWrapper Qwen4 LoRA merger."""
from __future__ import annotations

import copy
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn as nn
from peft import LoraConfig, get_peft_model
from safetensors import safe_open
from safetensors.torch import load_file, save_file

import g1.training.qwen4_moe.merge_lora as merge_lora_mod
from g1.training.qwen4_moe.lora_targets import split_qwen4_lora_targets
from g1.training.qwen4_moe.merge_lora import (
    ADAPTER_CONFIG_FILENAME,
    ADAPTER_WEIGHTS_FILENAME,
    INDEX_FILENAME,
    RECEIPT_FILENAME,
    SINGLE_WEIGHTS_FILENAME,
    main as merge_lora_main,
    merge_qwen4_lora_streaming,
)


# ---------------------------------------------------------------------------
# Realistic mini Qwen4-35B-A3B model + sharded safetensors builders
# ---------------------------------------------------------------------------


class _MiniVisualEncoder(nn.Module):
    def __init__(self, d: int) -> None:
        super().__init__()
        block = nn.Module()
        block.attn = nn.Module()
        block.attn.q_proj = nn.Linear(d, d, bias=False)
        self.blocks = nn.ModuleList([block])
        self.merger = nn.Module()
        self.merger.proj = nn.Linear(d, d, bias=False)


class _MiniNGramEmbedding(nn.Module):
    """Mirrors real Qwen4-35B-A3B sharded PLE embedding (`shard_0..shard_K`)."""

    def __init__(self, num_shards: int, rows: int, d: int) -> None:
        super().__init__()
        for i in range(num_shards):
            setattr(self, f"shard_{i}", nn.Embedding(rows, d))


class _MiniPLELayer(nn.Module):
    def __init__(self, d: int, num_shards: int = 4) -> None:
        super().__init__()
        self.ple_embedding = nn.Module()
        self.ple_embedding.ngram_embedding = _MiniNGramEmbedding(num_shards, rows=16, d=d)
        self.key_proj = nn.Linear(d, d, bias=False)
        self.value_proj = nn.Linear(d, d, bias=False)


class _MiniSharedExpert(nn.Module):
    def __init__(self, d: int, inter: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(d, inter, bias=False)
        self.up_proj = nn.Linear(d, inter, bias=False)
        self.down_proj = nn.Linear(inter, d, bias=False)


class _MiniQwen4Experts3D(nn.Module):
    """Exact Qwen4MoE 3D expert layout: `gate_up_proj (E, 2*inter, d)` & `down_proj (E, d, inter)`."""

    def __init__(self, num_experts: int, d: int, inter: int) -> None:
        super().__init__()
        # Note: d != 2*inter and d != inter so (E, out, in) vs (E, in, out) is strictly non-square.
        self.gate_up_proj = nn.Parameter(torch.randn(num_experts, 2 * inter, d) * 0.05)
        self.down_proj = nn.Parameter(torch.randn(num_experts, d, inter) * 0.05)


class _MiniMoEMLP(nn.Module):
    def __init__(self, d: int, inter: int, num_experts: int) -> None:
        super().__init__()
        self.gate = nn.Linear(d, num_experts, bias=False)
        self.shared_expert = _MiniSharedExpert(d, inter)
        self.shared_expert_gate = nn.Linear(d, 1, bias=False)
        self.experts = _MiniQwen4Experts3D(num_experts, d, inter)


class _MiniDeltaNetAttn(nn.Module):
    def __init__(self, d: int) -> None:
        super().__init__()
        self.out_proj = nn.Linear(d, d, bias=False)


class _MiniQSAAttn(nn.Module):
    def __init__(self, d: int) -> None:
        super().__init__()
        self.q_proj = nn.Linear(d, d, bias=False)
        self.k_proj = nn.Linear(d, d, bias=False)
        self.v_proj = nn.Linear(d, d, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)


class _MiniDecoderLayer(nn.Module):
    def __init__(self, d: int, inter: int, num_experts: int, *, is_qsa: bool, has_ple: bool) -> None:
        super().__init__()
        self.input_layernorm = nn.LayerNorm(d)
        self.post_attention_layernorm = nn.LayerNorm(d)
        if is_qsa:
            self.self_attn = _MiniQSAAttn(d)
        else:
            self.linear_attn = _MiniDeltaNetAttn(d)
        self.mlp = _MiniMoEMLP(d, inter, num_experts)
        if has_ple:
            self.ple = _MiniPLELayer(d, num_shards=4)


class _MiniQwen4Model(nn.Module):
    """Minimal real-schema Qwen4-35B-A3B checkpoint with 2D linear + 3D MoE experts + PLE + vision."""

    def __init__(self, *, d: int = 24, inter: int = 10, num_experts: int = 6, vocab: int = 32) -> None:
        super().__init__()
        self.model = nn.Module()
        self.model.visual = _MiniVisualEncoder(d)
        self.model.language_model = nn.Module()
        self.model.language_model.embed_tokens = nn.Embedding(vocab, d)
        self.model.language_model.layers = nn.ModuleList(
            [
                _MiniDecoderLayer(d, inter, num_experts, is_qsa=False, has_ple=False),
                _MiniDecoderLayer(d, inter, num_experts, is_qsa=True, has_ple=True),
            ]
        )
        self.model.language_model.norm = nn.LayerNorm(d)
        self.lm_head = nn.Linear(d, vocab, bias=False)


def _write_sharded_qwen4_checkpoint(
    state_dict: dict[str, torch.Tensor],
    base_dir: Path,
) -> dict[str, str]:
    """Write a realistic 4-shard Qwen4 checkpoint separating PLE, vision/embed, layer 0, and layer 1."""
    base_dir.mkdir(parents=True, exist_ok=True)
    shard_names = [
        "model-00001-of-00004.safetensors",  # PLE ngram_embedding shards ONLY (untouched!)
        "model-00002-of-00004.safetensors",  # Vision + embed_tokens + lm_head + final norm (untouched!)
        "model-00003-of-00004.safetensors",  # Layer 0 (modified)
        "model-00004-of-00004.safetensors",  # Layer 1 incl. non-ngram ple.key_proj/value_proj (modified)
    ]
    buckets: dict[str, dict[str, torch.Tensor]] = {s: {} for s in shard_names}
    weight_map: dict[str, str] = {}
    total_size = 0

    for k, v in state_dict.items():
        t = v.detach().cpu().contiguous()
        total_size += t.numel() * t.element_size()
        if "ngram_embedding.shard_" in k:
            shard = shard_names[0]
        elif ".layers.0." in k:
            shard = shard_names[2]
        elif ".layers.1." in k:
            shard = shard_names[3]
        else:
            shard = shard_names[1]
        buckets[shard][k] = t
        weight_map[k] = shard

    for shard_name, tensors in buckets.items():
        assert tensors, f"Expected non-empty shard {shard_name}"
        save_file(tensors, str(base_dir / shard_name), metadata={"format": "pt"})

    index_payload = {
        "metadata": {"total_size": total_size},
        "weight_map": weight_map,
    }
    (base_dir / INDEX_FILENAME).write_text(
        json.dumps(index_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    # Support files mirroring real Qwen4-35B-A3B checkpoint directory
    (base_dir / "config.json").write_text(json.dumps({"model_type": "qwen4_moe"}) + "\n", encoding="utf-8")
    (base_dir / "generation_config.json").write_text(json.dumps({"do_sample": True}) + "\n", encoding="utf-8")
    (base_dir / "encoding_qwen4.py").write_text("# mock qwen4 encoding helper\nVERSION = 4\n", encoding="utf-8")
    (base_dir / "tokenizer.json").write_text(json.dumps({"version": "1.0"}) + "\n", encoding="utf-8")
    (base_dir / "tokenizer_config.json").write_text(json.dumps({"tokenizer_class": "Qwen4Tokenizer"}) + "\n", encoding="utf-8")
    (base_dir / "preprocessor_config.json").write_text(json.dumps({"processor_class": "Qwen4Processor"}) + "\n", encoding="utf-8")
    return weight_map


def _load_sharded_checkpoint(ckpt_dir: Path) -> dict[str, torch.Tensor]:
    index_data = json.loads((ckpt_dir / INDEX_FILENAME).read_text(encoding="utf-8"))
    weight_map: dict[str, str] = index_data["weight_map"]
    merged: dict[str, torch.Tensor] = {}
    for shard_name in sorted(set(weight_map.values())):
        shard_sd = load_file(str(ckpt_dir / shard_name))
        merged.update(shard_sd)
    assert set(merged.keys()) == set(weight_map.keys())
    return merged


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _make_peft_022_adapter(
    base_sd: dict[str, torch.Tensor],
    adapter_dir: Path,
    *,
    r: int = 4,
    lora_alpha: int = 8,
    dtype: torch.dtype = torch.bfloat16,
    target_parameters: list[str] | None = None,
    seed: int = 123,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Create a realistic PEFT 0.22 adapter with exact Qwen4 `(E, out, in)` 3D ParamWrapper shapes."""
    gen = torch.Generator().manual_seed(seed)
    adapter_dir.mkdir(parents=True, exist_ok=True)

    adapter_sd: dict[str, torch.Tensor] = {}
    tp_list = (
        list(target_parameters)
        if target_parameters is not None
        else ["mlp.experts.gate_up_proj", "mlp.experts.down_proj"]
    )

    for k, w in sorted(base_sd.items()):
        if k.endswith(".weight"):
            mod_path = k[: -len(".weight")]
            leaf = mod_path.rsplit(".", 1)[-1]
            # Mirror real Qwen4 target_modules (excluding vision, router gate, ple, lm_head, embed, norms)
            if (
                ".visual." in k
                or ".ple." in k
                or leaf in {"gate", "shared_expert_gate"}
                or leaf not in {"q_proj", "k_proj", "v_proj", "o_proj", "out_proj", "gate_proj", "up_proj", "down_proj"}
            ):
                continue
            out_f, in_f = w.shape
            lora_a = (torch.randn((r, in_f), generator=gen) * 0.1).to(dtype)
            lora_b = (torch.randn((out_f, r), generator=gen) * 0.1).to(dtype)
            adapter_sd[f"base_model.model.{mod_path}.lora_A.weight"] = lora_a
            adapter_sd[f"base_model.model.{mod_path}.lora_B.weight"] = lora_b
        elif k.endswith(".mlp.experts.gate_up_proj"):
            # Innermost ParamWrapper (defined first in Qwen4MoeTextExperts -> `.base_layer.lora_{A,B}`)
            # PEFT 0.22 is_transposed=False: base shape (E, out, in) -> A: (E*r, in), B: (out, E*r)
            container = k[: -len(".gate_up_proj")]
            num_experts, out_f, in_f = w.shape
            lora_a = (torch.randn((num_experts * r, in_f), generator=gen) * 0.1).to(dtype)
            lora_b = (torch.randn((out_f, num_experts * r), generator=gen) * 0.1).to(dtype)
            adapter_sd[f"base_model.model.{container}.base_layer.lora_A.weight"] = lora_a
            adapter_sd[f"base_model.model.{container}.base_layer.lora_B.weight"] = lora_b
        elif k.endswith(".mlp.experts.down_proj"):
            # Outermost ParamWrapper (defined second -> `.lora_{A,B}`)
            # PEFT 0.22 is_transposed=False: base shape (E, out, in) -> A: (E*r, in), B: (out, E*r)
            container = k[: -len(".down_proj")]
            num_experts, out_f, in_f = w.shape
            lora_a = (torch.randn((num_experts * r, in_f), generator=gen) * 0.1).to(dtype)
            lora_b = (torch.randn((out_f, num_experts * r), generator=gen) * 0.1).to(dtype)
            adapter_sd[f"base_model.model.{container}.lora_A.weight"] = lora_a
            adapter_sd[f"base_model.model.{container}.lora_B.weight"] = lora_b

    cfg = {
        "peft_type": "LORA",
        "peft_version": "0.22.0",
        "r": r,
        "lora_alpha": lora_alpha,
        "lora_dropout": 0.0,
        "bias": "none",
        "fan_in_fan_out": False,
        "use_rslora": False,
        "use_dora": False,
        "lora_bias": False,
        "modules_to_save": None,
        "rank_pattern": {},
        "alpha_pattern": {},
        "target_modules": [
            "down_proj",
            "gate_proj",
            "k_proj",
            "o_proj",
            "out_proj",
            "q_proj",
            "up_proj",
            "v_proj",
        ],
        "target_parameters": tp_list,
        "task_type": "CAUSAL_LM",
        "inference_mode": True,
    }
    save_file(adapter_sd, str(adapter_dir / ADAPTER_WEIGHTS_FILENAME), metadata={"format": "pt"})
    (adapter_dir / ADAPTER_CONFIG_FILENAME).write_text(
        json.dumps(cfg, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return adapter_sd, cfg


# ---------------------------------------------------------------------------
# (a) Numerical equivalence tests: real PEFT merge_and_unload() + PEFT 0.22 3D
# ---------------------------------------------------------------------------


def test_exact_numerical_equivalence_against_real_peft_merge_and_unload(tmp_path: Path):
    """Verify exact FP32 (atol=1e-5) and exact bit-for-bit BF16 equivalence against real PEFT merge_and_unload()."""
    torch.manual_seed(42)
    base_model_bf16 = _MiniQwen4Model(d=24, inter=10, num_experts=6, vocab=32).to(torch.bfloat16)

    # Save BOTH FP32 (exact values of BF16 weights) and BF16 sharded base checkpoints
    bf16_sd = {k: v.detach().cpu().clone() for k, v in base_model_bf16.state_dict().items()}
    fp32_sd = {k: v.detach().cpu().float().clone() for k, v in base_model_bf16.state_dict().items()}

    base_fp32_dir = tmp_path / "base_fp32"
    base_bf16_dir = tmp_path / "base_bf16"
    _write_sharded_qwen4_checkpoint(fp32_sd, base_fp32_dir)
    _write_sharded_qwen4_checkpoint(bf16_sd, base_bf16_dir)

    # Record base shard SHA-256 hashes before merge to guarantee base checkpoint is never mutated.
    base_bf16_hashes_before = {
        p.name: _sha256(p) for p in sorted(base_bf16_dir.glob("*.safetensors"))
    }

    # Build REAL PEFT model on FP32 copy (with both 2D target_modules and nested 3D target_parameters)
    ref_model = _MiniQwen4Model(d=24, inter=10, num_experts=6, vocab=32)
    ref_model.load_state_dict(fp32_sd)
    target_mods, target_params = split_qwen4_lora_targets(ref_model, profile="all_linear_moe")
    assert target_params == ["mlp.experts.gate_up_proj", "mlp.experts.down_proj"]

    peft_model = get_peft_model(
        ref_model,
        LoraConfig(
            r=4,
            lora_alpha=12,
            lora_dropout=0.0,
            target_modules=target_mods,
            target_parameters=target_params,
            bias="none",
        ),
    )

    # Populate non-zero BF16-representable random weights for ALL lora_A and lora_B parameters
    with torch.no_grad():
        for name, param in peft_model.named_parameters():
            if "lora_" in name:
                val_bf16 = (torch.randn_like(param) * 0.15).to(torch.bfloat16)
                param.copy_(val_bf16.float())

    # Save adapter via real PEFT save_pretrained (cast adapter tensors to bf16 to mirror Perlmutter export)
    adapter_dir = tmp_path / "peft_adapter"
    peft_model.save_pretrained(str(adapter_dir))
    saved_adapter_sd = load_file(str(adapter_dir / ADAPTER_WEIGHTS_FILENAME))
    save_file(
        {k: v.to(torch.bfloat16) for k, v in saved_adapter_sd.items()},
        str(adapter_dir / ADAPTER_WEIGHTS_FILENAME),
        metadata={"format": "pt"},
    )
    assert any("mlp.experts.base_layer.lora_A.weight" in k for k in saved_adapter_sd)
    assert any("mlp.experts.lora_A.weight" in k for k in saved_adapter_sd)

    # Reference ground truth via real PEFT merge_and_unload() in FP32
    ref_merged_model = copy.deepcopy(peft_model).merge_and_unload(safe_merge=True)
    ref_merged_fp32_sd = {k: v.detach().cpu() for k, v in ref_merged_model.state_dict().items()}

    # 1. Stream-merge FP32 checkpoint and verify atol=1e-5 against PEFT merge_and_unload()
    out_fp32_dir = tmp_path / "merged_fp32"
    receipt_fp32 = merge_qwen4_lora_streaming(
        base_fp32_dir, adapter_dir, out_fp32_dir, expert_chunk_size=2, verbose=False
    )
    assert receipt_fp32["status"] == "PASS"
    assert receipt_fp32["num_merged_2d_linear"] == len(target_mods)
    assert receipt_fp32["num_merged_3d_param_wrapper"] == 4  # 2 layers x (gate_up_proj + down_proj)
    merged_fp32_sd = _load_sharded_checkpoint(out_fp32_dir)

    assert set(merged_fp32_sd.keys()) == set(ref_merged_fp32_sd.keys())
    changed_count = 0
    for k, ref_t in ref_merged_fp32_sd.items():
        got_t = merged_fp32_sd[k]
        assert got_t.dtype == torch.float32
        torch.testing.assert_close(got_t, ref_t, atol=1e-5, rtol=1e-5)
        if not torch.equal(got_t, fp32_sd[k]):
            changed_count += 1
    assert changed_count == receipt_fp32["num_merged_tensors"]

    # 2. Stream-merge BF16 checkpoint (FP32 accumulation -> BF16 cast) and verify EXACT BF16 match!
    out_bf16_dir = tmp_path / "merged_bf16"
    receipt_bf16 = merge_qwen4_lora_streaming(
        base_bf16_dir, adapter_dir, out_bf16_dir, expert_chunk_size=2, verbose=False
    )
    assert receipt_bf16["status"] == "PASS"
    merged_bf16_sd = _load_sharded_checkpoint(out_bf16_dir)

    for k, ref_t_fp32 in ref_merged_fp32_sd.items():
        got_t_bf16 = merged_bf16_sd[k]
        expected_bf16 = ref_t_fp32.to(torch.bfloat16)
        assert got_t_bf16.dtype == torch.bfloat16
        assert torch.equal(got_t_bf16, expected_bf16), (
            f"BF16 mismatch on {k}: max_diff={(got_t_bf16.float() - expected_bf16.float()).abs().max().item()}"
        )

    # Base shards must remain completely unmodified on disk.
    base_bf16_hashes_after = {
        p.name: _sha256(p) for p in sorted(base_bf16_dir.glob("*.safetensors"))
    }
    assert base_bf16_hashes_after == base_bf16_hashes_before


def test_peft_022_qwen4_3d_e_out_in_layout_exact_math_and_chunk_invariance(tmp_path: Path):
    """Verify exact PEFT 0.22 `(E, out_features, in_features)` (`is_transposed=False`) math & chunk invariance."""
    torch.manual_seed(7)
    # Mirror real Qwen4-35B-A3B proportions: gate_up_proj=(E, 2*inter, d), down_proj=(E, d, inter)
    # (scaled down from (256, 1024, 2048) and (256, 2048, 512) -> (16, 64, 128) and (16, 128, 32))
    model = _MiniQwen4Model(d=128, inter=32, num_experts=16, vocab=32).to(torch.bfloat16)
    bf16_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    fp32_sd = {k: v.detach().cpu().float().clone() for k, v in model.state_dict().items()}

    base_bf16_dir = tmp_path / "base_bf16"
    base_fp32_dir = tmp_path / "base_fp32"
    _write_sharded_qwen4_checkpoint(bf16_sd, base_bf16_dir)
    _write_sharded_qwen4_checkpoint(fp32_sd, base_fp32_dir)

    adapter_dir = tmp_path / "adapter_peft022"
    r, alpha = 8, 16
    scaling = alpha / r
    adapter_sd, _ = _make_peft_022_adapter(bf16_sd, adapter_dir, r=r, lora_alpha=alpha, dtype=torch.bfloat16)

    # Sanity-check exact Qwen4 PEFT 0.22 shapes on disk
    assert adapter_sd["base_model.model.model.language_model.layers.0.mlp.experts.base_layer.lora_A.weight"].shape == (16 * r, 128)
    assert adapter_sd["base_model.model.model.language_model.layers.0.mlp.experts.base_layer.lora_B.weight"].shape == (64, 16 * r)
    assert adapter_sd["base_model.model.model.language_model.layers.0.mlp.experts.lora_A.weight"].shape == (16 * r, 32)
    assert adapter_sd["base_model.model.model.language_model.layers.0.mlp.experts.lora_B.weight"].shape == (128, 16 * r)

    # Compute independent ground-truth reference using BOTH PEFT 0.22 einsum AND explicit per-expert matmul!
    expected_fp32: dict[str, torch.Tensor] = {k: v.clone() for k, v in fp32_sd.items()}
    for layer_idx in (0, 1):
        prefix = f"model.language_model.layers.{layer_idx}"
        # 3D gate_up_proj -> base_layer
        gu_key = f"{prefix}.mlp.experts.gate_up_proj"
        a_gu = adapter_sd[f"base_model.model.{prefix}.mlp.experts.base_layer.lora_A.weight"].float()
        b_gu = adapter_sd[f"base_model.model.{prefix}.mlp.experts.base_layer.lora_B.weight"].float()
        w_a_gu = a_gu.reshape(16, r, 128)
        w_b_gu = b_gu.reshape(64, r, 16)
        delta_gu_ein = torch.einsum("o r e, e r i -> e o i", w_b_gu, w_a_gu) * scaling
        # Cross-verify einsum against explicit per-expert B_e @ A_e
        for e in range(16):
            torch.testing.assert_close(delta_gu_ein[e], (w_b_gu[:, :, e] @ w_a_gu[e]) * scaling, atol=1e-6, rtol=1e-6)
        expected_fp32[gu_key] = fp32_sd[gu_key] + delta_gu_ein

        # 3D down_proj -> outer wrapper
        dp_key = f"{prefix}.mlp.experts.down_proj"
        a_dp = adapter_sd[f"base_model.model.{prefix}.mlp.experts.lora_A.weight"].float()
        b_dp = adapter_sd[f"base_model.model.{prefix}.mlp.experts.lora_B.weight"].float()
        w_a_dp = a_dp.reshape(16, r, 32)
        w_b_dp = b_dp.reshape(128, r, 16)
        delta_dp_ein = torch.einsum("o r e, e r i -> e o i", w_b_dp, w_a_dp) * scaling
        expected_fp32[dp_key] = fp32_sd[dp_key] + delta_dp_ein

    # 2D linear reference
    for k in list(expected_fp32.keys()):
        if not k.endswith(".weight"):
            continue
        mod_path = k[: -len(".weight")]
        a_key = f"base_model.model.{mod_path}.lora_A.weight"
        if a_key in adapter_sd:
            b_key = f"base_model.model.{mod_path}.lora_B.weight"
            delta_2d = (adapter_sd[b_key].float() @ adapter_sd[a_key].float()) * scaling
            expected_fp32[k] = fp32_sd[k] + delta_2d

    # Run streaming merge on FP32 & BF16 + check chunk-size invariance (chunk=1, 5, 16)
    out_fp32 = tmp_path / "out_fp32"
    merge_qwen4_lora_streaming(base_fp32_dir, adapter_dir, out_fp32, expert_chunk_size=5, verbose=False)
    merged_fp32 = _load_sharded_checkpoint(out_fp32)
    for k, ref_t in expected_fp32.items():
        torch.testing.assert_close(merged_fp32[k], ref_t, atol=1e-5, rtol=1e-5)

    out_bf16_c1 = tmp_path / "out_bf16_c1"
    out_bf16_c5 = tmp_path / "out_bf16_c5"
    out_bf16_c16 = tmp_path / "out_bf16_c16"
    receipt_c5 = merge_qwen4_lora_streaming(base_bf16_dir, adapter_dir, out_bf16_c5, expert_chunk_size=5, verbose=False)
    merge_qwen4_lora_streaming(base_bf16_dir, adapter_dir, out_bf16_c1, expert_chunk_size=1, verbose=False)
    merge_qwen4_lora_streaming(base_bf16_dir, adapter_dir, out_bf16_c16, expert_chunk_size=16, verbose=False)

    sd_c1 = _load_sharded_checkpoint(out_bf16_c1)
    sd_c5 = _load_sharded_checkpoint(out_bf16_c5)
    sd_c16 = _load_sharded_checkpoint(out_bf16_c16)
    for k, ref_t in expected_fp32.items():
        expected_bf16 = ref_t.to(torch.bfloat16)
        assert torch.equal(sd_c5[k], expected_bf16), f"Exact BF16 mismatch on {k}"
        assert torch.equal(sd_c1[k], sd_c5[k]), f"Chunk invariance mismatch (1 vs 5) on {k}"
        assert torch.equal(sd_c16[k], sd_c5[k]), f"Chunk invariance mismatch (16 vs 5) on {k}"

    assert receipt_c5["merged_counts_by_category"] == {
        "attention": 4,
        "deltanet": 1,
        "shared_expert": 6,
        "routed_experts": 4,
        "router_gate": 0,
        "vision": 0,
        "ple_engram": 0,
        "other": 0,
    }
    assert receipt_c5["param_wrapper_shape_disambiguated_count"] == 0

    # Also test reversed non-canonical target_parameters order -> shape disambiguation resolves cleanly!
    adapter_rev_dir = tmp_path / "adapter_peft022_reversed_tp"
    _make_peft_022_adapter(
        bf16_sd,
        adapter_rev_dir,
        r=r,
        lora_alpha=alpha,
        dtype=torch.bfloat16,
        target_parameters=["mlp.experts.down_proj", "mlp.experts.gate_up_proj"],
    )
    out_rev = tmp_path / "out_bf16_rev"
    receipt_rev = merge_qwen4_lora_streaming(base_bf16_dir, adapter_rev_dir, out_rev, verbose=False)
    assert receipt_rev["param_wrapper_shape_disambiguated_count"] == 4
    sd_rev = _load_sharded_checkpoint(out_rev)
    for k in expected_fp32:
        assert torch.equal(sd_rev[k], sd_c5[k])


def test_rslora_and_single_file_checkpoint_equivalence(tmp_path: Path):
    """Verify use_rslora=True scaling and non-sharded single-file model.safetensors support."""
    torch.manual_seed(99)
    model = nn.Module()
    model.q_proj = nn.Linear(16, 20, bias=False)
    model.o_proj = nn.Linear(20, 16, bias=False)
    base_sd = {k: v.detach().cpu().float().clone() for k, v in model.state_dict().items()}

    base_dir = tmp_path / "single_base"
    base_dir.mkdir()
    save_file(base_sd, str(base_dir / SINGLE_WEIGHTS_FILENAME), metadata={"format": "pt"})
    (base_dir / "config.json").write_text('{"model_type": "qwen4_moe"}\n', encoding="utf-8")

    ref_model = copy.deepcopy(model)
    peft_model = get_peft_model(
        ref_model,
        LoraConfig(r=4, lora_alpha=10, use_rslora=True, target_modules=["q_proj", "o_proj"], bias="none"),
    )
    with torch.no_grad():
        for name, param in peft_model.named_parameters():
            if "lora_" in name:
                param.copy_(torch.randn_like(param) * 0.2)
    adapter_dir = tmp_path / "rslora_adapter"
    peft_model.save_pretrained(str(adapter_dir))
    ref_sd = copy.deepcopy(peft_model).merge_and_unload(safe_merge=True).state_dict()

    out_dir = tmp_path / "single_out"
    receipt = merge_qwen4_lora_streaming(base_dir, adapter_dir, out_dir, verbose=False)
    assert receipt["is_sharded"] is False
    assert receipt["num_total_shards"] == 1
    assert (out_dir / SINGLE_WEIGHTS_FILENAME).is_file()
    assert not (out_dir / INDEX_FILENAME).exists()
    merged_sd = load_file(str(out_dir / SINGLE_WEIGHTS_FILENAME))
    for k, ref_t in ref_sd.items():
        torch.testing.assert_close(merged_sd[k], ref_t, atol=1e-5, rtol=1e-5)


# ---------------------------------------------------------------------------
# (b) Zero-copy symlinking & hardlinking of untouched PLE/vision shards
# ---------------------------------------------------------------------------


def test_zero_copy_symlinking_of_untouched_ple_shards_never_reads_ple_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Verify untouched PLE/vision shards are zero-copy symlinked (abs/rel) & NEVER opened during merge."""
    torch.manual_seed(11)
    model = _MiniQwen4Model(d=24, inter=10, num_experts=6, vocab=32).to(torch.bfloat16)
    base_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    base_dir = tmp_path / "base_qwen4"
    _write_sharded_qwen4_checkpoint(base_sd, base_dir)
    adapter_dir = tmp_path / "adapter"
    _make_peft_022_adapter(base_sd, adapter_dir, r=4, lora_alpha=8)

    # Spy on safetensors.safe_open inside merge_lora to prove PLE/vision shards are NEVER opened!
    opened_files: list[str] = []
    real_safe_open = safe_open

    def _tracking_safe_open(filename: str, *args: Any, **kwargs: Any):
        opened_files.append(Path(filename).name)
        return real_safe_open(filename, *args, **kwargs)

    monkeypatch.setattr(merge_lora_mod, "safe_open", _tracking_safe_open)

    # 1. Default absolute symlink mode
    out_abs = tmp_path / "out_abs"
    receipt_abs = merge_qwen4_lora_streaming(base_dir, adapter_dir, out_abs, verbose=False)

    assert "model-00001-of-00004.safetensors" not in opened_files
    assert "model-00002-of-00004.safetensors" not in opened_files
    assert "model-00003-of-00004.safetensors" in opened_files
    assert "model-00004-of-00004.safetensors" in opened_files

    assert receipt_abs["symlinked_shards"] == [
        "model-00001-of-00004.safetensors",
        "model-00002-of-00004.safetensors",
    ]
    assert receipt_abs["modified_shards"] == [
        "model-00003-of-00004.safetensors",
        "model-00004-of-00004.safetensors",
    ]
    assert receipt_abs["num_symlinked_shards"] == 2
    assert receipt_abs["num_modified_shards"] == 2
    assert receipt_abs["adapter_sha256"] == _sha256(adapter_dir / ADAPTER_WEIGHTS_FILENAME)
    assert receipt_abs["max_abs_delta_w"] > 0.0
    assert receipt_abs["peak_rss_bytes"] > 0
    assert receipt_abs["safety"] == {
        "router_gate_merged": 0,
        "vision_merged": 0,
        "ple_engram_merged": 0,
        "all_adapter_keys_consumed": True,
        "all_planned_base_tensors_merged": True,
        "all_merged_tensors_finite": True,
    }

    for untouched_name in receipt_abs["symlinked_shards"]:
        dst = out_abs / untouched_name
        assert dst.is_symlink()
        raw_target = os.readlink(dst)
        assert os.path.isabs(raw_target)
        assert Path(raw_target) == (base_dir / untouched_name).resolve()

    for mod_name in receipt_abs["modified_shards"]:
        dst = out_abs / mod_name
        assert dst.is_file() and not dst.is_symlink()
        assert dst.stat().st_ino != (base_dir / mod_name).stat().st_ino

    # Support files + index + receipt exist and are readable
    for fname in (
        "config.json",
        "generation_config.json",
        "encoding_qwen4.py",
        "tokenizer.json",
        "tokenizer_config.json",
        "preprocessor_config.json",
        INDEX_FILENAME,
        RECEIPT_FILENAME,
    ):
        assert (out_abs / fname).is_file(), f"Missing output file: {fname}"
    disk_receipt = json.loads((out_abs / RECEIPT_FILENAME).read_text(encoding="utf-8"))
    assert disk_receipt == receipt_abs

    # 2. Relative symlink mode
    out_rel = tmp_path / "nested" / "out_rel"
    receipt_rel = merge_qwen4_lora_streaming(
        base_dir, adapter_dir, out_rel, symlink_mode="relative", verbose=False
    )
    assert receipt_rel["symlink_mode"] == "relative"
    ple_rel = out_rel / "model-00001-of-00004.safetensors"
    assert ple_rel.is_symlink()
    assert not os.path.isabs(os.readlink(ple_rel))
    assert ple_rel.resolve() == (base_dir / "model-00001-of-00004.safetensors").resolve()

    # 3. Hardlink mode
    out_hl = tmp_path / "out_hardlink"
    receipt_hl = merge_qwen4_lora_streaming(
        base_dir, adapter_dir, out_hl, untouched_shard_mode="hardlink", verbose=False
    )
    assert receipt_hl["num_hardlinked_shards"] == 2
    assert receipt_hl["num_symlinked_shards"] == 0
    ple_hl = out_hl / "model-00001-of-00004.safetensors"
    assert not ple_hl.is_symlink()
    assert ple_hl.stat().st_ino == (base_dir / "model-00001-of-00004.safetensors").stat().st_ino


# ---------------------------------------------------------------------------
# (c) Fail-closed error checks: unmatched keys, forbidden targets, shapes, NaNs
# ---------------------------------------------------------------------------


def _setup_valid_base_and_adapter(tmp_path: Path) -> tuple[Path, Path, dict[str, torch.Tensor], dict[str, Any]]:
    torch.manual_seed(5)
    model = _MiniQwen4Model(d=24, inter=10, num_experts=6, vocab=32).to(torch.bfloat16)
    base_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    base_dir = tmp_path / "base"
    _write_sharded_qwen4_checkpoint(base_sd, base_dir)
    adapter_dir = tmp_path / "adapter"
    adapter_sd, adapter_cfg = _make_peft_022_adapter(base_sd, adapter_dir, r=4, lora_alpha=8)
    return base_dir, adapter_dir, adapter_sd, adapter_cfg


def test_fail_closed_unmatched_and_unpaired_lora_keys(tmp_path: Path):
    base_dir, adapter_dir, adapter_sd, _ = _setup_valid_base_and_adapter(tmp_path)

    # 1. Extra unmatched (A, B) pair referencing nonexistent layer
    bad_unmatched = dict(adapter_sd)
    bad_unmatched["base_model.model.model.language_model.layers.99.self_attn.q_proj.lora_A.weight"] = torch.zeros(4, 24, dtype=torch.bfloat16)
    bad_unmatched["base_model.model.model.language_model.layers.99.self_attn.q_proj.lora_B.weight"] = torch.zeros(24, 4, dtype=torch.bfloat16)
    save_file(bad_unmatched, str(adapter_dir / ADAPTER_WEIGHTS_FILENAME))
    with pytest.raises(RuntimeError, match="Unmatched LoRA target"):
        merge_qwen4_lora_streaming(base_dir, adapter_dir, tmp_path / "out1", verbose=False)

    # 2. Orphan lora_A without lora_B
    bad_orphan = dict(adapter_sd)
    del bad_orphan["base_model.model.model.language_model.layers.1.self_attn.q_proj.lora_B.weight"]
    save_file(bad_orphan, str(adapter_dir / ADAPTER_WEIGHTS_FILENAME))
    with pytest.raises(RuntimeError, match="Unpaired LoRA tensor"):
        merge_qwen4_lora_streaming(base_dir, adapter_dir, tmp_path / "out2", verbose=False)

    # 3. Unsupported adapter key (e.g. DoRA magnitude vector)
    bad_key = dict(adapter_sd)
    bad_key["base_model.model.model.language_model.layers.1.self_attn.q_proj.lora_magnitude_vector"] = torch.ones(24)
    save_file(bad_key, str(adapter_dir / ADAPTER_WEIGHTS_FILENAME))
    with pytest.raises(RuntimeError, match="Unsupported or unrecognized key"):
        merge_qwen4_lora_streaming(base_dir, adapter_dir, tmp_path / "out3", verbose=False)


@pytest.mark.parametrize(
    "forbidden_prefix,a_shape,b_shape,reason_hint",
    [
        (
            "base_model.model.model.language_model.layers.0.mlp.gate",
            (4, 24),
            (6, 4),
            "moe_router_gate",
        ),
        (
            "base_model.model.model.language_model.layers.0.mlp.shared_expert_gate",
            (4, 24),
            (1, 4),
            "moe_router_gate",
        ),
        (
            "base_model.model.model.visual.blocks.0.attn.q_proj",
            (4, 24),
            (24, 4),
            "vision_encoder",
        ),
        (
            "base_model.model.model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0",
            (4, 24),
            (16, 4),
            "ple_engram",
        ),
        (
            "base_model.model.model.language_model.layers.1.ple.key_proj",
            (4, 24),
            (24, 4),
            "ple_engram",
        ),
        (
            "base_model.model.lm_head",
            (4, 24),
            (32, 4),
            "lm_head_or_embed_tokens",
        ),
    ],
)
def test_fail_closed_forbidden_router_vision_ple_and_head_targets(
    tmp_path: Path,
    forbidden_prefix: str,
    a_shape: tuple[int, int],
    b_shape: tuple[int, int],
    reason_hint: str,
):
    base_dir, adapter_dir, adapter_sd, _ = _setup_valid_base_and_adapter(tmp_path)
    tampered = dict(adapter_sd)
    tampered[f"{forbidden_prefix}.lora_A.weight"] = torch.zeros(a_shape, dtype=torch.bfloat16)
    tampered[f"{forbidden_prefix}.lora_B.weight"] = torch.zeros(b_shape, dtype=torch.bfloat16)
    save_file(tampered, str(adapter_dir / ADAPTER_WEIGHTS_FILENAME))

    with pytest.raises(RuntimeError, match=reason_hint):
        merge_qwen4_lora_streaming(base_dir, adapter_dir, tmp_path / "out_forbidden", verbose=False)
    assert not (tmp_path / "out_forbidden").exists()


def test_fail_closed_shape_mismatch_nan_and_unsupported_config(tmp_path: Path):
    base_dir, adapter_dir, adapter_sd, adapter_cfg = _setup_valid_base_and_adapter(tmp_path)

    # 1. Wrong 3D ParamWrapper shape (mismatched feature dim)
    bad_shape = dict(adapter_sd)
    bad_shape["base_model.model.model.language_model.layers.0.mlp.experts.base_layer.lora_A.weight"] = torch.zeros(
        (6 * 4, 999), dtype=torch.bfloat16
    )
    save_file(bad_shape, str(adapter_dir / ADAPTER_WEIGHTS_FILENAME))
    with pytest.raises(RuntimeError, match="Failed to match nested ParamWrapper"):
        merge_qwen4_lora_streaming(base_dir, adapter_dir, tmp_path / "out_bad_shape", verbose=False)

    # 2. NaN in LoRA weights -> fail closed
    bad_nan = dict(adapter_sd)
    nan_key = "base_model.model.model.language_model.layers.1.self_attn.q_proj.lora_B.weight"
    t = bad_nan[nan_key].clone()
    t[0, 0] = float("nan")
    bad_nan[nan_key] = t
    save_file(bad_nan, str(adapter_dir / ADAPTER_WEIGHTS_FILENAME))
    with pytest.raises(RuntimeError, match="Non-finite values"):
        merge_qwen4_lora_streaming(base_dir, adapter_dir, tmp_path / "out_nan", verbose=False)

    # Restore valid weights and test unsupported use_dora=True
    save_file(adapter_sd, str(adapter_dir / ADAPTER_WEIGHTS_FILENAME))
    dora_cfg = dict(adapter_cfg)
    dora_cfg["use_dora"] = True
    (adapter_dir / ADAPTER_CONFIG_FILENAME).write_text(json.dumps(dora_cfg), encoding="utf-8")
    with pytest.raises(RuntimeError, match="DoRA"):
        merge_qwen4_lora_streaming(base_dir, adapter_dir, tmp_path / "out_dora", verbose=False)

    # Restore valid config and verify safety against in-place overwrite & existing non-empty output_dir
    (adapter_dir / ADAPTER_CONFIG_FILENAME).write_text(json.dumps(adapter_cfg), encoding="utf-8")
    with pytest.raises(ValueError, match="must not be the same directory"):
        merge_qwen4_lora_streaming(base_dir, adapter_dir, base_dir, verbose=False)

    existing_out = tmp_path / "existing_out"
    existing_out.mkdir()
    (existing_out / "stale.txt").write_text("stale", encoding="utf-8")
    with pytest.raises(FileExistsError, match="already exists and is non-empty"):
        merge_qwen4_lora_streaming(base_dir, adapter_dir, existing_out, overwrite=False, verbose=False)


# ---------------------------------------------------------------------------
# (d) CLI dry-run and live execution tests
# ---------------------------------------------------------------------------


def test_cli_dry_run_and_live_execution(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    base_dir, adapter_dir, _, _ = _setup_valid_base_and_adapter(tmp_path)
    out_dir = tmp_path / "cli_out"

    # 1. Dry-run via in-process CLI main() -> writes NOTHING, returns full validated plan JSON
    rc_dry = merge_lora_main(
        [
            "--base-model",
            str(base_dir),
            "--adapter-dir",
            str(adapter_dir),
            "--output-dir",
            str(out_dir),
            "--dry-run",
            "--quiet",
        ]
    )
    assert rc_dry == 0
    dry_payload = json.loads(capsys.readouterr().out)
    assert dry_payload["status"] == "DRY_RUN_OK"
    assert dry_payload["dry_run"] is True
    assert dry_payload["num_symlinked_shards"] == 2
    assert dry_payload["num_modified_shards"] == 2
    assert dry_payload["num_merged_3d_param_wrapper"] == 4
    assert dry_payload["num_merged_2d_linear"] == 11
    assert not out_dir.exists()

    # 2. Live execution via real `python -m g1.training.qwen4_moe.merge_lora` subprocess
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "g1.training.qwen4_moe.merge_lora",
            "--base-model",
            str(base_dir),
            "--adapter-dir",
            str(adapter_dir),
            "--output-dir",
            str(out_dir),
            "--symlink-mode",
            "relative",
            "--quiet",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"CLI failed:\nstdout={proc.stdout}\nstderr={proc.stderr}"
    live_payload = json.loads(proc.stdout)
    assert live_payload["status"] == "PASS"
    assert live_payload["dry_run"] is False
    assert live_payload["symlink_mode"] == "relative"
    assert (out_dir / RECEIPT_FILENAME).is_file()
    assert (out_dir / INDEX_FILENAME).is_file()
    assert (out_dir / "model-00001-of-00004.safetensors").is_symlink()
    assert not os.path.isabs(os.readlink(out_dir / "model-00001-of-00004.safetensors"))

    # 3. Re-running with --overwrite succeeds cleanly
    rc_overwrite = merge_lora_main(
        [
            "--base-model",
            str(base_dir),
            "--adapter-dir",
            str(adapter_dir),
            "--output-dir",
            str(out_dir),
            "--symlink-mode",
            "absolute",
            "--overwrite",
            "--quiet",
        ]
    )
    assert rc_overwrite == 0
    overwrite_payload = json.loads(capsys.readouterr().out)
    assert overwrite_payload["status"] == "PASS"
    assert os.path.isabs(os.readlink(out_dir / "model-00001-of-00004.safetensors"))


def test_cross_shard_split_of_nested_3d_experts_gate_up_and_down_proj(tmp_path: Path):
    """Verify nested 3D experts merge accurately even when gate_up_proj and down_proj sit in different shards."""
    torch.manual_seed(31)
    model = _MiniQwen4Model(d=32, inter=12, num_experts=8, vocab=32).to(torch.bfloat16)
    bf16_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    base_dir = tmp_path / "split_base"
    base_dir.mkdir()
    # Intentionally split layer 0 gate_up_proj into shard 2 and layer 0 down_proj into shard 3!
    shard_1: dict[str, torch.Tensor] = {}
    shard_2: dict[str, torch.Tensor] = {}
    shard_3: dict[str, torch.Tensor] = {}
    weight_map: dict[str, str] = {}
    for k, v in bf16_sd.items():
        if "ngram_embedding.shard_" in k or ".visual." in k:
            shard_1[k] = v
            weight_map[k] = "model-00001-of-00003.safetensors"
        elif k.endswith(".gate_up_proj") or ".self_attn." in k:
            shard_2[k] = v
            weight_map[k] = "model-00002-of-00003.safetensors"
        else:
            shard_3[k] = v
            weight_map[k] = "model-00003-of-00003.safetensors"

    save_file(shard_1, str(base_dir / "model-00001-of-00003.safetensors"), metadata={"format": "pt"})
    save_file(shard_2, str(base_dir / "model-00002-of-00003.safetensors"), metadata={"format": "pt"})
    save_file(shard_3, str(base_dir / "model-00003-of-00003.safetensors"), metadata={"format": "pt"})
    (base_dir / INDEX_FILENAME).write_text(
        json.dumps({"metadata": {"total_size": 0}, "weight_map": weight_map}, indent=2), encoding="utf-8"
    )
    (base_dir / "config.json").write_text('{"model_type": "qwen4_moe"}\n', encoding="utf-8")

    adapter_dir = tmp_path / "adapter"
    r, alpha = 4, 8
    adapter_sd, _ = _make_peft_022_adapter(bf16_sd, adapter_dir, r=r, lora_alpha=alpha, dtype=torch.bfloat16)

    out_dir = tmp_path / "split_out"
    receipt = merge_qwen4_lora_streaming(base_dir, adapter_dir, out_dir, expert_chunk_size=3, verbose=False)
    assert receipt["status"] == "PASS"
    assert receipt["symlinked_shards"] == ["model-00001-of-00003.safetensors"]
    assert receipt["modified_shards"] == [
        "model-00002-of-00003.safetensors",
        "model-00003-of-00003.safetensors",
    ]
    assert (out_dir / "model-00001-of-00003.safetensors").is_symlink()

    merged_sd = _load_sharded_checkpoint(out_dir)
    scaling = alpha / r
    for layer_idx in (0, 1):
        prefix = f"model.language_model.layers.{layer_idx}"
        gu_key = f"{prefix}.mlp.experts.gate_up_proj"
        w_a = adapter_sd[f"base_model.model.{prefix}.mlp.experts.base_layer.lora_A.weight"].float().reshape(8, r, 32)
        w_b = adapter_sd[f"base_model.model.{prefix}.mlp.experts.base_layer.lora_B.weight"].float().reshape(24, r, 8)
        expected_gu = (bf16_sd[gu_key].float() + torch.einsum("o r e, e r i -> e o i", w_b, w_a) * scaling).to(torch.bfloat16)
        assert torch.equal(merged_sd[gu_key], expected_gu)

        dp_key = f"{prefix}.mlp.experts.down_proj"
        w_a2 = adapter_sd[f"base_model.model.{prefix}.mlp.experts.lora_A.weight"].float().reshape(8, r, 12)
        w_b2 = adapter_sd[f"base_model.model.{prefix}.mlp.experts.lora_B.weight"].float().reshape(32, r, 8)
        expected_dp = (bf16_sd[dp_key].float() + torch.einsum("o r e, e r i -> e o i", w_b2, w_a2) * scaling).to(torch.bfloat16)
        assert torch.equal(merged_sd[dp_key], expected_dp)
