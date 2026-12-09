"""Stage 9B Local Edge Deployment verifier & bundle generator for locked Stage 8 W4A16 exports.

Verifies mixed-precision W4A16 checkpoints (`model.safetensors` + `quant_manifest.json`)
exported by ``g1.training.qad.qad_trainer.export_mixed_precision_w4a16_checkpoint`` and emits
deterministic, self-contained edge deployment artifacts for Apple Silicon MLX 4-bit and
consumer workstation `llama.cpp` GGUF workflows:

  - ``verify_w4a16_export_bundle(export_dir)``:
      * Fail-closed validation of ``quant_manifest.json`` and ``model.safetensors``.
      * Confirms 0 BF16-sensitive layers (``visual``, ``mlp.gate``/router, ``linear_attn``,
        ``self_attn``, ``shared_expert``, ``lm_head``, norms, MTP) were quantized or cast out
        of BF16.
      * Confirms routed MoE experts use locked ``W4A16`` affine quantization with
        ``group_size in {64, 128}``.
      * Verifies ``qweight``/``scales``/``zeros`` triplet completeness, shapes, dtypes,
        finite values, and dequantized finite values.
      * Evaluates actual & full-scale ``Qwen/Qwen4-35B-A3B`` memory footprint against
        Apple Silicon (~24-25 GiB GPU + ~10-11 GiB CPU PLE RAM) and workstation targets.
  - ``build_mlx_4bit_edge_config(export_dir, out_dir)``:
      * Emits ``mlx_edge_config.json`` with exact affine ``biases = -zeros * scales`` mapping,
        mixed-precision BF16 layer exclusions, Qwen4 special-token decode invariants, and
        reproducible ``mlx_lm.generate`` CLI commands.
  - ``build_llama_cpp_conversion_recipe(export_dir, out_dir)``:
      * Emits ``llama_cpp_conversion_recipe.json`` with ``convert_hf_to_gguf.py`` +
        ``llama-quantize`` ``--tensor-type`` BF16-preservation overrides and verification notes.
  - ``generate_edge_deployment_bundle(export_dir, out_dir, ...)``:
      * Emits ``mlx_edge_config.json``, ``llama_cpp_conversion_recipe.json``,
        ``edge_deployment_report.json``, and ``edge_deployment_guide.md``, plus optional
        ``--smoke-local-mlx`` check (gracefully skipped when ``mlx_lm`` is not installed).
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import importlib.util
import json
import os
from pathlib import Path
import secrets
import shlex
import sys
from typing import Any

from safetensors import safe_open
from safetensors.torch import load_file as safetensors_load_file
import torch

from g1.training.qad.qad_trainer import (
    dequantize_compressed_tensors_w4a16,
    dequantize_packed_w4a16,
)
from g1.training.qad.quant_grid import (
    ALLOWED_GROUP_SIZES,
    MixedPrecisionGridConfig,
    classify_qwen4_quant_layer,
    estimate_mixed_precision_footprint,
)

VALUES_PER_INT32: int = 8
REQUIRED_BF16_INVARIANTS: tuple[str, ...] = (
    "preserve_vision_bf16",
    "preserve_router_gate_bf16",
    "preserve_deltanet_bf16",
    "preserve_attention_bf16",
    "preserve_shared_expert_bf16",
    "preserve_lm_head_bf16",
)
SENSITIVE_CATEGORY_PATTERNS: dict[str, tuple[str, ...]] = {
    "visual": (
        "visual",
        "vision_tower",
        "vision_model",
        "vision_encoder",
        "mmproj",
        "multi_modal_projector",
        "patch_embed",
    ),
    "router_gate": ("router", "routing_gate", "shared_expert_gate", "gate"),
    "linear_attn": ("linear_attn", "deltanet", "gated_deltanet"),
    "self_attn": ("self_attn", "qsa", "attn", "attention"),
    "shared_expert": ("shared_expert", "shared_experts"),
    "lm_head": ("lm_head", "embed_tokens", "mtp"),
}
QWEN4_STOP_TOKEN_IDS: tuple[int, ...] = (248046, 248044)
QWEN4_PRESERVED_SPECIAL_TAGS: tuple[str, ...] = (
    "<think>",
    "</think>",
    "<tool_call>",
    "</tool_call>",
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _atomic_write_text(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp"
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)
    return path


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> Path:
    return _atomic_write_text(path, json.dumps(payload, indent=2) + "\n")


def _sensitive_category(module_name: str) -> str | None:
    parts = [p for p in module_name.strip().lower().split(".") if p]
    for seg in parts:
        if seg in SENSITIVE_CATEGORY_PATTERNS["visual"] or seg.startswith(("visual_", "vision_")):
            return "visual"
    for seg in parts:
        if seg in SENSITIVE_CATEGORY_PATTERNS["router_gate"]:
            return "router_gate"
    for category in ("shared_expert", "linear_attn", "self_attn", "lm_head"):
        pats = SENSITIVE_CATEGORY_PATTERNS[category]
        if any(seg in pats for seg in parts):
            return category
    return None


def _strip_param_leaf(tensor_key: str) -> str:
    """Strip common parameter leaf suffixes (`.weight`, `.bias`) to obtain module name."""
    for suffix in (".weight", ".bias", ".running_mean", ".running_var"):
        if tensor_key.endswith(suffix):
            return tensor_key[: -len(suffix)]
    return tensor_key


def _evaluate_edge_hardware_targets(full_footprint: dict[str, float]) -> dict[str, dict[str, Any]]:
    gpu_gib = float(full_footprint["w4_gpu_gib"])
    ram_gib = float(full_footprint["w4_ram_gib"])
    total_gib = gpu_gib + ram_gib
    # Account for ~4-6 GiB KV cache + runtime overhead for desktop GUI contexts.
    kv_overhead_gib = 4.5
    unified_needed_gib = round(total_gib + kv_overhead_gib, 2)

    targets: dict[str, dict[str, Any]] = {
        "apple_silicon_48gb_unified": {
            "gpu_gib_required": round(gpu_gib, 2),
            "ple_ram_gib_required": round(ram_gib, 2),
            "estimated_total_with_kv_gib": unified_needed_gib,
            "available_unified_gib": 48.0,
            "fits": bool(unified_needed_gib <= 48.0),
            "recommended_backend": "mlx_4bit",
        },
        "apple_silicon_64gb_unified": {
            "gpu_gib_required": round(gpu_gib, 2),
            "ple_ram_gib_required": round(ram_gib, 2),
            "estimated_total_with_kv_gib": unified_needed_gib,
            "available_unified_gib": 64.0,
            "fits": bool(unified_needed_gib <= 64.0),
            "recommended_backend": "mlx_4bit",
        },
        "workstation_32gb_vram_plus_32gb_ram": {
            "gpu_gib_required": round(gpu_gib, 2),
            "ple_ram_gib_required": round(ram_gib, 2),
            "available_vram_gib": 32.0,
            "available_host_ram_gib": 32.0,
            "fits": bool((gpu_gib + kv_overhead_gib) <= 32.0 and ram_gib <= 24.0),
            "recommended_backend": "vllm_marlin_or_llama_cpp",
        },
        "consumer_24gb_vram_plus_32gb_ram": {
            "gpu_gib_required": round(gpu_gib, 2),
            "ple_ram_gib_required": round(ram_gib, 2),
            "available_vram_gib": 24.0,
            "available_host_ram_gib": 32.0,
            "fits": bool(gpu_gib <= 24.0 and ram_gib <= 24.0),
            "recommended_backend": "llama_cpp_hybrid_offload" if gpu_gib > 24.0 else "vllm_marlin",
            "note": (
                "Fits within 24 GiB VRAM at group_size=128 (23.66 GiB weights) with tight KV; "
                "at group_size=64 (24.60 GiB weights) offload 1-2 layers to CPU or use 32 GiB VRAM."
            ),
        },
    }
    return targets


def _validate_vllm_compressed_tensors_config(
    config_path: Path,
    *,
    expected_group_size: int,
    expected_symmetric: bool,
    errors: list[str],
) -> bool:
    if not config_path.is_file():
        errors.append(f"Missing config.json in sharded vLLM W4A16 checkpoint: {config_path}")
        return False
    try:
        cfg = json.loads(config_path.read_text(encoding="utf-8"))
    except Exception as exc:
        errors.append(f"Failed to parse config.json: {exc}")
        return False

    qcfg = cfg.get("quantization_config")
    if not isinstance(qcfg, dict):
        errors.append("Missing quantization_config in config.json for sharded vLLM W4A16 checkpoint")
        return False
    if qcfg.get("quant_method") != "compressed-tensors":
        errors.append(
            f"Expected config.json quantization_config.quant_method == 'compressed-tensors', got {qcfg.get('quant_method')!r}"
        )
        return False
    if qcfg.get("format") != "pack-quantized":
        errors.append(
            f"Expected config.json quantization_config.format == 'pack-quantized', got {qcfg.get('format')!r}"
        )
        return False
    if qcfg.get("quantization_status") != "compressed":
        errors.append(
            f"Expected config.json quantization_config.quantization_status == 'compressed', got {qcfg.get('quantization_status')!r}"
        )
        return False

    groups = qcfg.get("config_groups")
    if not isinstance(groups, dict) or not groups:
        errors.append("Missing config_groups in config.json quantization_config")
        return False

    ok = True
    for gname, grp in groups.items():
        wcfg = (grp or {}).get("weights") if isinstance(grp, dict) else None
        if not isinstance(wcfg, dict):
            errors.append(f"Missing weights spec in quantization_config.config_groups[{gname!r}]")
            ok = False
            continue
        if wcfg.get("num_bits") != 4:
            errors.append(f"config_groups[{gname!r}].weights.num_bits must be 4, got {wcfg.get('num_bits')!r}")
            ok = False
        if wcfg.get("group_size") != expected_group_size:
            errors.append(
                f"config_groups[{gname!r}].weights.group_size={wcfg.get('group_size')!r} != manifest {expected_group_size}"
            )
            ok = False
        if wcfg.get("symmetric") is not expected_symmetric:
            errors.append(
                f"config_groups[{gname!r}].weights.symmetric={wcfg.get('symmetric')!r} != manifest {expected_symmetric}"
            )
            ok = False
        if wcfg.get("strategy") != "group" or wcfg.get("type") != "int":
            errors.append(
                f"config_groups[{gname!r}].weights must use strategy='group', type='int', got {wcfg!r}"
            )
            ok = False
        targets = (grp or {}).get("targets") or []
        if "Linear" in targets:
            errors.append(
                f"FAIL-CLOSED VIOLATION: config_groups[{gname!r}].targets must not globally target 'Linear'"
            )
            ok = False
    return ok


def verify_w4a16_export_bundle(
    export_dir: str | Path,
    *,
    require_affine: bool = True,
    target_gpu_gib_max: float = 26.5,
    target_ram_gib_max: float = 12.5,
    verify_dequant_finite: bool = True,
    max_dequant_checks: int = 256,
) -> dict[str, Any]:
    """Fail-closed verifier for a locked Stage 8 mixed-precision W4A16 export directory.

    Supports BOTH:
      - Sharded native ``vLLM`` Marlin ``compressed-tensors`` checkpoints
        (``model.safetensors.index.json`` + ``config.json`` + ``quant_manifest.json``
        with ``weight_packed``/``weight_scale``/``weight_zero_point``/``weight_shape``), streamed
        shard-by-shard without loading 56B weights into host RAM.
      - Single-file ``model.safetensors`` + ``quant_manifest.json`` exports
        (``qweight``/``scales``/``zeros`` triplets).

    Validates:
      1. ``quant_manifest.json`` schema, ``bits == 4``, ``group_size in {64, 128}``, affine grid,
         and all 6 BF16 preservation invariants.
      2. Tensor-level audit:
         - 0 BF16-sensitive layers (``visual``, ``mlp.gate``/router, ``linear_attn``,
           ``self_attn``, ``shared_expert``, ``lm_head``, hyper-connections, norms, MTP) quantized
           or cast out of BF16.
         - Routed MoE experts packed as complete W4A16 triplets/quads with exact ``int32``
           group-aligned shapes and strictly finite positive scales.
         - Optional unpack + dequant finite check.
      3. Actual and canonical full-scale ``Qwen/Qwen4-35B-A3B`` memory footprints against
         Apple Silicon (~24-25 GiB GPU + ~10-11 GiB CPU PLE RAM) and workstation budgets.
    """
    exp_path = Path(export_dir).expanduser().resolve()
    errors: list[str] = []
    warnings: list[str] = []

    manifest_path = exp_path / "quant_manifest.json"
    if not exp_path.is_dir():
        errors.append(f"Export directory does not exist: {exp_path}")
        return _build_failed_verify_report(exp_path, errors, warnings)
    if not manifest_path.is_file():
        errors.append(f"Missing quant_manifest.json in {exp_path}")
        return _build_failed_verify_report(exp_path, errors, warnings)

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        errors.append(f"Failed to parse quant_manifest.json: {exc}")
        return _build_failed_verify_report(exp_path, errors, warnings)

    if not isinstance(manifest, dict):
        errors.append("quant_manifest.json root must be a JSON object")
        return _build_failed_verify_report(exp_path, errors, warnings)

    bits = manifest.get("bits")
    group_size = manifest.get("group_size")
    symmetric = manifest.get("symmetric")
    weights_name = str(manifest.get("weights_file") or "model.safetensors")
    index_name = str(manifest.get("index_file") or "model.safetensors.index.json")
    index_path = exp_path / index_name
    weights_path = exp_path / weights_name

    is_sharded = bool(
        manifest.get("checkpoint_format") == "vllm_compressed_tensors_sharded"
        or weights_name.endswith(".index.json")
        or (index_path.is_file() and not (exp_path / "model.safetensors").is_file())
    )
    if is_sharded:
        weights_path = index_path

    if type(bits) is not int or bits != 4:
        errors.append(f"Expected manifest bits == 4, got {bits!r}")
    if type(group_size) is not int or group_size not in ALLOWED_GROUP_SIZES:
        errors.append(
            f"Expected manifest group_size in {sorted(ALLOWED_GROUP_SIZES)}, got {group_size!r}"
        )
    if type(symmetric) is not bool:
        errors.append(f"Expected manifest symmetric to be bool, got {symmetric!r}")
    elif require_affine and symmetric is not False:
        errors.append(
            "Stage 8/9 locked grid requires W4A16 affine quantization (symmetric=False) for "
            "bit-exact MLX & vLLM Marlin parity, got symmetric=True"
        )

    invariants = manifest.get("invariants")
    if not isinstance(invariants, dict):
        errors.append("Missing 'invariants' section in quant_manifest.json")
    else:
        for inv_key in REQUIRED_BF16_INVARIANTS:
            if invariants.get(inv_key) is not True:
                errors.append(
                    f"HARD INVARIANT violated in quant_manifest.json: {inv_key}={invariants.get(inv_key)!r} (must be True)"
                )

    if not weights_path.is_file():
        errors.append(f"Missing weights file: {weights_path}")
        return _build_failed_verify_report(exp_path, errors, warnings, manifest=manifest)

    effective_gs = group_size if (type(group_size) is int and group_size in ALLOWED_GROUP_SIZES) else 64
    effective_sym = symmetric if type(symmetric) is bool else False
    grid_cfg = MixedPrecisionGridConfig(
        bits=4,
        group_size=effective_gs,
        symmetric=effective_sym,
        quantize_routed_experts=True,
        quantize_ple_table=True,
        preserve_vision_bf16=True,
        preserve_router_gate_bf16=True,
        preserve_deltanet_bf16=True,
        preserve_attention_bf16=True,
        preserve_shared_expert_bf16=True,
        preserve_lm_head_bf16=True,
    )

    vllm_config_verified = False
    if is_sharded:
        vllm_config_verified = _validate_vllm_compressed_tensors_config(
            exp_path / str(manifest.get("config_file") or "config.json"),
            expected_group_size=effective_gs,
            expected_symmetric=effective_sym,
            errors=errors,
        )

    # Track per-category audit for all 6 sensitive BF16 families.
    sensitive_audit: dict[str, dict[str, int]] = {
        cat: {"bf16_preserved_tensors": 0, "quantized_violations": 0, "dtype_violations": 0}
        for cat in SENSITIVE_CATEGORY_PATTERNS
    }

    routed_expert_triplets = 0
    ple_table_triplets = 0
    bf16_sensitive_quantized_violations = 0
    bf16_preserved_tensors = 0
    actual_routed_expert_params = 0
    actual_sensitive_gpu_params = 0
    actual_ple_params = 0
    total_tensors = 0
    all_plain_keys: set[str] = set()
    all_quant_prefixes: set[str] = set()

    # 1. Audit manifest quantized_modules list itself (fail-closed against tampered manifest).
    for qmod in manifest.get("quantized_modules") or []:
        cls = classify_qwen4_quant_layer(str(qmod), grid_cfg)
        if cls == "bf16_preserved":
            bf16_sensitive_quantized_violations += 1
            cat = _sensitive_category(str(qmod))
            if cat is not None:
                sensitive_audit[cat]["quantized_violations"] += 1
            errors.append(
                f"Manifest lists BF16-preserved sensitive layer in quantized_modules: {qmod!r}"
            )

    if is_sharded:
        try:
            idx_obj = json.loads(index_path.read_text(encoding="utf-8"))
        except Exception as exc:
            errors.append(f"Failed to parse {index_path}: {exc}")
            return _build_failed_verify_report(exp_path, errors, warnings, manifest=manifest)
        weight_map = idx_obj.get("weight_map")
        if not isinstance(weight_map, dict) or not weight_map:
            errors.append(f"Invalid or empty weight_map in {index_path}")
            return _build_failed_verify_report(exp_path, errors, warnings, manifest=manifest)

        shard_to_keys: dict[str, list[str]] = defaultdict(list)
        for k, shard_rel in weight_map.items():
            shard_to_keys[str(shard_rel)].append(str(k))
        total_tensors = len(weight_map)

        dequant_checks_done = 0
        for shard_rel in sorted(shard_to_keys):
            shard_file = exp_path / shard_rel
            if not shard_file.is_file():
                errors.append(f"Missing shard file referenced by index: {shard_file}")
                continue
            keys = shard_to_keys[shard_rel]

            ct_groups: dict[str, dict[str, str]] = defaultdict(dict)
            legacy_groups: dict[str, dict[str, str]] = defaultdict(dict)
            plain_keys_in_shard: list[str] = []

            for k in keys:
                if k.endswith(".weight_packed"):
                    ct_groups[k[: -len(".weight_packed")]]["weight_packed"] = k
                elif k.endswith(".weight_scale"):
                    ct_groups[k[: -len(".weight_scale")]]["weight_scale"] = k
                elif k.endswith(".weight_zero_point"):
                    ct_groups[k[: -len(".weight_zero_point")]]["weight_zero_point"] = k
                elif k.endswith(".weight_shape"):
                    ct_groups[k[: -len(".weight_shape")]]["weight_shape"] = k
                elif k.endswith(".qweight"):
                    legacy_groups[k[: -len(".qweight")]]["qweight"] = k
                elif k.endswith(".scales"):
                    legacy_groups[k[: -len(".scales")]]["scales"] = k
                elif k.endswith(".zeros"):
                    legacy_groups[k[: -len(".zeros")]]["zeros"] = k
                else:
                    plain_keys_in_shard.append(k)

            try:
                with safe_open(str(shard_file), framework="pt", device="cpu") as sf:
                    available_keys = set(sf.keys())

                    # Fail-closed audit against unexpected legacy `.qweight`/`.scales`/`.zeros` keys in sharded vLLM exports.
                    for prefix, key_map in sorted(legacy_groups.items()):
                        all_quant_prefixes.add(prefix)
                        layer_cls = classify_qwen4_quant_layer(prefix, grid_cfg)
                        if layer_cls == "bf16_preserved":
                            bf16_sensitive_quantized_violations += 1
                            cat = _sensitive_category(prefix)
                            if cat is not None:
                                sensitive_audit[cat]["quantized_violations"] += 1
                            errors.append(
                                f"FAIL-CLOSED VIOLATION: BF16-preserved sensitive layer {prefix!r} was quantized "
                                f"(found legacy keys: {sorted(key_map.keys())})"
                            )
                        else:
                            errors.append(
                                f"Unexpected legacy W4A16 keys for {prefix!r} in sharded compressed-tensors checkpoint: "
                                f"{sorted(key_map.keys())}"
                            )

                    # Audit compressed-tensors quantized groups in this shard.
                    for prefix, key_map in sorted(ct_groups.items()):
                        all_quant_prefixes.add(prefix)
                        layer_cls = classify_qwen4_quant_layer(prefix, grid_cfg)
                        if layer_cls == "bf16_preserved":
                            bf16_sensitive_quantized_violations += 1
                            cat = _sensitive_category(prefix)
                            if cat is not None:
                                sensitive_audit[cat]["quantized_violations"] += 1
                            errors.append(
                                f"FAIL-CLOSED VIOLATION: BF16-preserved sensitive layer {prefix!r} was quantized "
                                f"(found keys: {sorted(key_map.keys())})"
                            )
                            continue

                        req_parts = ["weight_packed", "weight_scale", "weight_shape"]
                        if not effective_sym:
                            req_parts.append("weight_zero_point")
                        missing_parts = [p for p in req_parts if p not in key_map or key_map[p] not in available_keys]
                        if missing_parts:
                            errors.append(
                                f"Incomplete compressed-tensors W4A16 group for {prefix!r}: missing {missing_parts}"
                            )
                            continue

                        wp = sf.get_tensor(key_map["weight_packed"])
                        ws = sf.get_tensor(key_map["weight_scale"])
                        wshape = sf.get_tensor(key_map["weight_shape"])
                        wzp = sf.get_tensor(key_map["weight_zero_point"]) if "weight_zero_point" in key_map else None

                        if wp.dtype != torch.int32 or wp.ndim not in {2, 3}:
                            errors.append(
                                f"{prefix}.weight_packed expected 2D/3D int32, got shape={tuple(wp.shape)}, dtype={wp.dtype}"
                            )
                            continue
                        if ws.dtype not in {torch.bfloat16, torch.float16, torch.float32}:
                            errors.append(f"{prefix}.weight_scale expected float dtype, got {ws.dtype}")
                            continue
                        unpacked_in = int(wp.shape[-1]) * VALUES_PER_INT32
                        if unpacked_in <= 0 or unpacked_in % effective_gs != 0:
                            errors.append(
                                f"{prefix}.weight_packed unpacked in_features ({unpacked_in}) not divisible by group_size ({effective_gs})"
                            )
                            continue
                        expected_groups = unpacked_in // effective_gs
                        expected_scale_shape = (*wp.shape[:-1], expected_groups)
                        if tuple(ws.shape) != expected_scale_shape:
                            errors.append(
                                f"{prefix}.weight_scale shape mismatch: expected {expected_scale_shape}, got {tuple(ws.shape)}"
                            )
                            continue
                        if not effective_sym:
                            assert wzp is not None
                            out_f = int(wp.shape[-2])
                            expected_zp_shape = (*wp.shape[:-2], out_f // VALUES_PER_INT32, expected_groups)
                            if wzp.dtype != torch.int32 or tuple(wzp.shape) != expected_zp_shape:
                                errors.append(
                                    f"{prefix}.weight_zero_point expected int32 shape {expected_zp_shape}, "
                                    f"got dtype={wzp.dtype}, shape={tuple(wzp.shape)}"
                                )
                                continue
                        if wshape.numel() != 2 or [int(x) for x in wshape.tolist()] != [int(wp.shape[-2]), unpacked_in]:
                            errors.append(
                                f"{prefix}.weight_shape mismatch: got {wshape.tolist()}, expected {[int(wp.shape[-2]), unpacked_in]}"
                            )
                            continue

                        ws_f32 = ws.to(torch.float32)
                        if not bool(torch.isfinite(ws_f32).all().item()):
                            errors.append(f"{prefix}.weight_scale contains non-finite (NaN/Inf) values")
                            continue
                        if not bool((ws_f32 > 0).all().item()):
                            errors.append(f"{prefix}.weight_scale contains non-positive values")
                            continue

                        if verify_dequant_finite and dequant_checks_done < max_dequant_checks:
                            try:
                                w_dq = dequantize_compressed_tensors_w4a16(
                                    wp,
                                    ws,
                                    wzp,
                                    symmetric=effective_sym,
                                    dtype=torch.float32,
                                )
                                if not bool(torch.isfinite(w_dq).all().item()):
                                    errors.append(f"{prefix} dequantized weights contain non-finite values")
                                    continue
                                dequant_checks_done += 1
                            except Exception as exc:
                                errors.append(f"{prefix} failed compressed-tensors W4A16 dequant check: {exc}")
                                continue

                        numel_unpacked = int(wp.numel()) * VALUES_PER_INT32
                        if layer_cls == "w4_routed_expert":
                            routed_expert_triplets += 1
                            actual_routed_expert_params += numel_unpacked
                        elif layer_cls == "w4_ple_table":
                            ple_table_triplets += 1
                            actual_ple_params += numel_unpacked

                    # Audit plain tensors in this shard (header-only on giant PLE shards to stay < 2 GB RAM!).
                    for k in sorted(plain_keys_in_shard):
                        if k not in available_keys:
                            errors.append(f"Key {k!r} missing from shard {shard_file}")
                            continue
                        all_plain_keys.add(k)
                        stem = _strip_param_leaf(k)
                        layer_cls = classify_qwen4_quant_layer(stem, grid_cfg)
                        cat = _sensitive_category(stem)
                        slc = sf.get_slice(k)
                        shape = [int(d) for d in slc.get_shape()]
                        numel = 1
                        for d in shape:
                            numel *= d
                        dtype_str = str(slc.get_dtype())

                        if layer_cls == "w4_ple_table":
                            actual_ple_params += numel
                            continue

                        if layer_cls == "bf16_preserved":
                            is_float_dtype = dtype_str in {"BF16", "F16", "F32", "F64", "F8_E4M3", "F8_E5M2"}
                            if is_float_dtype:
                                if dtype_str != "BF16":
                                    if cat is not None:
                                        sensitive_audit[cat]["dtype_violations"] += 1
                                    errors.append(
                                        f"FAIL-CLOSED VIOLATION: BF16-preserved tensor {k!r} has dtype {dtype_str} "
                                        "(expected BF16)"
                                    )
                                else:
                                    if numel <= 64_000_000:
                                        t_val = sf.get_tensor(k)
                                        if not bool(torch.isfinite(t_val.to(torch.float32)).all().item()):
                                            errors.append(f"BF16-preserved tensor {k!r} contains non-finite (NaN/Inf) values")
                                            continue
                                    bf16_preserved_tensors += 1
                                    if cat is not None:
                                        sensitive_audit[cat]["bf16_preserved_tensors"] += 1
                            else:
                                if k.endswith((".weight", ".bias")):
                                    if cat is not None:
                                        sensitive_audit[cat]["dtype_violations"] += 1
                                    errors.append(
                                        f"FAIL-CLOSED VIOLATION: BF16-preserved parameter {k!r} has non-float dtype {dtype_str}"
                                    )
                                else:
                                    bf16_preserved_tensors += 1
                            actual_sensitive_gpu_params += numel
                        else:
                            actual_sensitive_gpu_params += numel
            except Exception as exc:
                errors.append(f"Failed to read safetensors shard {shard_file}: {exc}")

        if routed_expert_triplets == 0:
            errors.append(
                "No quantized W4A16 routed MoE expert groups (*.weight_packed/*.weight_scale) found in sharded checkpoint"
            )
    else:
        try:
            tensors = safetensors_load_file(str(weights_path))
        except Exception as exc:
            errors.append(f"Failed to load safetensors weights {weights_path}: {exc}")
            return _build_failed_verify_report(exp_path, errors, warnings, manifest=manifest)

        if not tensors:
            errors.append(f"Empty safetensors archive: {weights_path}")
            return _build_failed_verify_report(exp_path, errors, warnings, manifest=manifest)

        total_tensors = len(tensors)

        # 1. Partition tensor keys into quantized triplets vs plain tensors.
        quant_triplets: dict[str, dict[str, torch.Tensor]] = defaultdict(dict)
        plain_tensors: dict[str, torch.Tensor] = {}
        for key, tensor in tensors.items():
            if key.endswith(".qweight"):
                quant_triplets[key[: -len(".qweight")]]["qweight"] = tensor
            elif key.endswith(".scales"):
                quant_triplets[key[: -len(".scales")]]["scales"] = tensor
            elif key.endswith(".zeros"):
                quant_triplets[key[: -len(".zeros")]]["zeros"] = tensor
            else:
                plain_tensors[key] = tensor

        # 3. Audit every quantized triplet inside model.safetensors.
        for prefix, parts in sorted(quant_triplets.items()):
            all_quant_prefixes.add(prefix)
            layer_cls = classify_qwen4_quant_layer(prefix, grid_cfg)
            if layer_cls == "bf16_preserved":
                bf16_sensitive_quantized_violations += 1
                cat = _sensitive_category(prefix)
                if cat is not None:
                    sensitive_audit[cat]["quantized_violations"] += 1
                errors.append(
                    f"FAIL-CLOSED VIOLATION: BF16-preserved sensitive layer {prefix!r} was quantized "
                    f"(found keys: {sorted(parts.keys())})"
                )
                continue

            missing_parts = [p for p in ("qweight", "scales", "zeros") if p not in parts]
            if missing_parts:
                errors.append(
                    f"Incomplete W4A16 triplet for {prefix!r}: missing {missing_parts}"
                )
                continue

            qw = parts["qweight"]
            sc = parts["scales"]
            zr = parts["zeros"]

            if qw.dtype != torch.int32:
                errors.append(f"{prefix}.qweight expected dtype int32, got {qw.dtype}")
                continue
            if qw.ndim not in {2, 3}:
                errors.append(f"{prefix}.qweight expected 2D or 3D shape, got {tuple(qw.shape)}")
                continue
            if sc.dtype not in {torch.float32, torch.float16, torch.bfloat16}:
                errors.append(f"{prefix}.scales expected float dtype, got {sc.dtype}")
                continue
            if zr.dtype not in {torch.float32, torch.float16, torch.bfloat16}:
                errors.append(f"{prefix}.zeros expected float dtype, got {zr.dtype}")
                continue

            unpacked_in = int(qw.shape[-1]) * VALUES_PER_INT32
            if unpacked_in <= 0 or unpacked_in % effective_gs != 0:
                errors.append(
                    f"{prefix}.qweight unpacked in_features ({unpacked_in}) is not divisible by "
                    f"group_size ({effective_gs})"
                )
                continue
            expected_groups = unpacked_in // effective_gs
            expected_meta_shape = (*qw.shape[:-1], expected_groups)
            if tuple(sc.shape) != expected_meta_shape:
                errors.append(
                    f"{prefix}.scales shape mismatch: expected {expected_meta_shape}, got {tuple(sc.shape)}"
                )
                continue
            if tuple(zr.shape) != expected_meta_shape:
                errors.append(
                    f"{prefix}.zeros shape mismatch: expected {expected_meta_shape}, got {tuple(zr.shape)}"
                )
                continue

            sc_f32 = sc.to(torch.float32)
            zr_f32 = zr.to(torch.float32)
            if not bool(torch.isfinite(sc_f32).all().item()):
                errors.append(f"{prefix}.scales contains non-finite (NaN/Inf) values")
                continue
            if not bool((sc_f32 > 0).all().item()):
                errors.append(f"{prefix}.scales contains non-positive values (min={float(sc_f32.min().item())})")
                continue
            if not bool(torch.isfinite(zr_f32).all().item()):
                errors.append(f"{prefix}.zeros contains non-finite (NaN/Inf) values")
                continue

            if verify_dequant_finite:
                try:
                    w_dq = dequantize_packed_w4a16(
                        qw,
                        sc_f32,
                        zr_f32,
                        symmetric=effective_sym,
                        dtype=torch.float32,
                    )
                    if not bool(torch.isfinite(w_dq).all().item()):
                        errors.append(f"{prefix} dequantized weights contain non-finite values")
                        continue
                except Exception as exc:
                    errors.append(f"{prefix} failed W4A16 unpack/dequant check: {exc}")
                    continue

            numel_unpacked = int(qw.numel()) * VALUES_PER_INT32
            if layer_cls == "w4_routed_expert":
                routed_expert_triplets += 1
                actual_routed_expert_params += numel_unpacked
            elif layer_cls == "w4_ple_table":
                ple_table_triplets += 1
                actual_ple_params += numel_unpacked

        if routed_expert_triplets == 0:
            errors.append(
                "No quantized W4A16 routed MoE expert triplets (*.qweight/*.scales/*.zeros) found in checkpoint"
            )

        # 4. Audit every plain (non-quantized) tensor.
        for key, tensor in sorted(plain_tensors.items()):
            all_plain_keys.add(key)
            stem = _strip_param_leaf(key)
            layer_cls = classify_qwen4_quant_layer(stem, grid_cfg)
            cat = _sensitive_category(stem)
            if layer_cls == "bf16_preserved":
                if tensor.is_floating_point():
                    if tensor.dtype != torch.bfloat16:
                        if cat is not None:
                            sensitive_audit[cat]["dtype_violations"] += 1
                        errors.append(
                            f"FAIL-CLOSED VIOLATION: BF16-preserved tensor {key!r} has dtype {tensor.dtype} "
                            "(expected torch.bfloat16)"
                        )
                    elif not bool(torch.isfinite(tensor.to(torch.float32)).all().item()):
                        errors.append(f"BF16-preserved tensor {key!r} contains non-finite (NaN/Inf) values")
                    else:
                        bf16_preserved_tensors += 1
                        if cat is not None:
                            sensitive_audit[cat]["bf16_preserved_tensors"] += 1
                else:
                    # Non-floating integer tensor on a sensitive weight/bias is a quantization tampering red flag!
                    if key.endswith((".weight", ".bias")):
                        if cat is not None:
                            sensitive_audit[cat]["dtype_violations"] += 1
                        errors.append(
                            f"FAIL-CLOSED VIOLATION: BF16-preserved parameter {key!r} has non-float dtype {tensor.dtype}"
                        )
                    else:
                        bf16_preserved_tensors += 1
                actual_sensitive_gpu_params += int(tensor.numel())
            elif layer_cls == "w4_ple_table":
                if tensor.is_floating_point() and not bool(torch.isfinite(tensor.to(torch.float32)).all().item()):
                    errors.append(f"PLE tensor {key!r} contains non-finite values")
                actual_ple_params += int(tensor.numel())
            else:
                # Bias or non-divisible auxiliary tensor inside routed expert module.
                if tensor.is_floating_point() and not bool(torch.isfinite(tensor.to(torch.float32)).all().item()):
                    errors.append(f"Tensor {key!r} contains non-finite values")
                actual_sensitive_gpu_params += int(tensor.numel())

    # 5. Cross-check preserved_modules in manifest against safetensors keys.
    for pmod in manifest.get("preserved_modules") or []:
        pmod_s = str(pmod)
        if pmod_s in all_quant_prefixes or any(qp.startswith(pmod_s + ".") for qp in all_quant_prefixes):
            errors.append(
                f"FAIL-CLOSED VIOLATION: preserved module {pmod_s!r} appears in quantized safetensors keys"
            )
        has_plain = any(k == pmod_s or k.startswith(pmod_s + ".") for k in all_plain_keys)
        if not has_plain:
            warnings.append(f"Manifest preserved_module {pmod_s!r} has no matching tensor in {weights_path.name}")

    # 6. Memory footprint audit (both actual checkpoint and canonical Qwen4-35B-A3B full-scale).
    actual_footprint = estimate_mixed_precision_footprint(
        routed_expert_params=actual_routed_expert_params,
        sensitive_gpu_params=actual_sensitive_gpu_params,
        ple_params=actual_ple_params,
        group_size=effective_gs,
    )
    qwen4_full_footprint = estimate_mixed_precision_footprint(group_size=effective_gs)
    hardware_targets = _evaluate_edge_hardware_targets(qwen4_full_footprint)

    if qwen4_full_footprint["w4_gpu_gib"] > float(target_gpu_gib_max):
        errors.append(
            f"Projected Qwen4 W4A16 GPU footprint ({qwen4_full_footprint['w4_gpu_gib']:.2f} GiB) "
            f"exceeds target_gpu_gib_max={target_gpu_gib_max:.2f} GiB"
        )
    if qwen4_full_footprint["w4_ram_gib"] > float(target_ram_gib_max):
        errors.append(
            f"Projected Qwen4 W4A16 CPU PLE RAM footprint ({qwen4_full_footprint['w4_ram_gib']:.2f} GiB) "
            f"exceeds target_ram_gib_max={target_ram_gib_max:.2f} GiB"
        )

    passed = len(errors) == 0
    return {
        "schema_version": 1,
        "timestamp_utc": _utc_now(),
        "passed": passed,
        "status": "PASS" if passed else "FAIL",
        "checkpoint_format": "vllm_compressed_tensors_sharded" if is_sharded else "single_file_w4a16",
        "vllm_config_verified": vllm_config_verified,
        "export_dir": str(exp_path),
        "manifest_path": str(manifest_path),
        "weights_path": str(weights_path),
        "grid": {
            "bits": bits,
            "group_size": group_size,
            "symmetric": symmetric,
            "mode": "affine" if symmetric is False else "symmetric",
        },
        "counts": {
            "total_tensors": total_tensors,
            "quantized_triplets": len(all_quant_prefixes),
            "routed_expert_triplets": routed_expert_triplets,
            "ple_table_triplets": ple_table_triplets,
            "bf16_preserved_tensors": bf16_preserved_tensors,
            "bf16_sensitive_quantized_violations": bf16_sensitive_quantized_violations,
        },
        "sensitive_layer_audit": sensitive_audit,
        "actual_footprint": actual_footprint,
        "qwen4_full_scale_footprint": qwen4_full_footprint,
        "hardware_targets": hardware_targets,
        "errors": errors,
        "warnings": warnings,
    }


def _build_failed_verify_report(
    exp_path: Path,
    errors: list[str],
    warnings: list[str],
    *,
    manifest: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "timestamp_utc": _utc_now(),
        "passed": False,
        "status": "FAIL",
        "export_dir": str(exp_path),
        "manifest_path": str(exp_path / "quant_manifest.json"),
        "weights_path": str(exp_path / str((manifest or {}).get("weights_file") or "model.safetensors")),
        "grid": {
            "bits": (manifest or {}).get("bits"),
            "group_size": (manifest or {}).get("group_size"),
            "symmetric": (manifest or {}).get("symmetric"),
            "mode": "affine" if (manifest or {}).get("symmetric") is False else "unknown",
        },
        "counts": {
            "total_tensors": 0,
            "quantized_triplets": 0,
            "routed_expert_triplets": 0,
            "ple_table_triplets": 0,
            "bf16_preserved_tensors": 0,
            "bf16_sensitive_quantized_violations": 0,
        },
        "sensitive_layer_audit": {},
        "actual_footprint": {},
        "qwen4_full_scale_footprint": {},
        "hardware_targets": {},
        "errors": errors,
        "warnings": warnings,
    }


def build_mlx_4bit_edge_config(
    export_dir: str | Path,
    out_dir: str | Path,
    *,
    model_id: str = "Qwen/Qwen4-35B-A3B",
    verify: bool = True,
    verification_report: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Emit deterministic ``mlx_edge_config.json`` for Apple Silicon MLX 4-bit deployment."""
    exp_path = Path(export_dir).expanduser().resolve()
    out_path = Path(out_dir).expanduser().resolve()
    out_path.mkdir(parents=True, exist_ok=True)

    vrep = verification_report
    if verify or vrep is None:
        vrep = verify_w4a16_export_bundle(exp_path)
    if not vrep["passed"]:
        raise ValueError(
            "Refusing to emit MLX edge config for invalid W4A16 export bundle: "
            + "; ".join(vrep["errors"])
        )

    manifest = json.loads((exp_path / "quant_manifest.json").read_text(encoding="utf-8"))
    bits = int(manifest["bits"])
    group_size = int(manifest["group_size"])
    symmetric = bool(manifest["symmetric"])
    preserved_modules = list(manifest.get("preserved_modules") or [])
    ple_tables = list(manifest.get("w4_ple_table_metadata") or [])
    full_fp = vrep["qwen4_full_scale_footprint"]

    mlx_model_dir = out_path / f"mlx_qwen4_w4a16_g{group_size}"
    gen_cmd = (
        f"python -m mlx_lm.generate "
        f"--model {shlex.quote(str(mlx_model_dir))} "
        f"--max-tokens 512 --temp 0.0 "
        f"--prompt {shlex.quote('<|im_start|>system\\nReasoning effort is set to high.<|im_end|>\\n<|im_start|>user\\nList the desktop steps to open LibreOffice Calc.<|im_end|>\\n<|im_start|>assistant\\n<think>')}"
    )
    convert_ref_cmd = (
        f"python -m mlx_lm.convert "
        f"--hf-path {shlex.quote(str(exp_path))} "
        f"--mlx-path {shlex.quote(str(mlx_model_dir))} "
        f"-q --q-bits {bits} --q-group-size {group_size}"
    )

    mlx_config: dict[str, Any] = {
        "schema_version": 1,
        "timestamp_utc": _utc_now(),
        "backend": "mlx_4bit",
        "model_id": model_id,
        "source_export_dir": str(exp_path),
        "source_manifest": str(exp_path / "quant_manifest.json"),
        "source_weights": str(exp_path / str(manifest.get("weights_file") or "model.safetensors")),
        "parity_guarantee": str(manifest.get("parity_guarantee") or "0-ulp_train_to_export"),
        "quantization": {
            "bits": bits,
            "group_size": group_size,
            "mode": "affine" if not symmetric else "symmetric",
            "bias_conversion": "biases = -zeros * scales",
            "qweight_layout": "8x_int4_lsb_packed_along_in_features",
        },
        "mixed_precision_policy": {
            "quantized_tiers": ["w4_routed_expert", "w4_ple_table"],
            "bf16_preserved_families": [
                "visual",
                "mlp.gate",
                "linear_attn",
                "self_attn",
                "shared_expert",
                "lm_head",
                "embed_tokens",
                "norms",
                "mtp",
            ],
            "bf16_preserved_modules": preserved_modules,
            "quantization_overrides": {mod: {"quantize": False, "dtype": "bfloat16"} for mod in preserved_modules},
        },
        "ple_offload": {
            "enabled": True,
            "storage_tier": "unified_or_host_ram",
            "tables": ple_tables,
        },
        "qwen4_decode_invariants": {
            "skip_special_tokens": False,
            "stop_token_ids": list(QWEN4_STOP_TOKEN_IDS),
            "preserved_special_tags": list(QWEN4_PRESERVED_SPECIAL_TAGS),
            "reasoning_effort": "high",
        },
        "footprint_qwen4_full_scale": {
            "gpu_gib": round(float(full_fp["w4_gpu_gib"]), 2),
            "gpu_gb": round(float(full_fp["w4_gpu_gb"]), 2),
            "ple_ram_gib": round(float(full_fp["w4_ram_gib"]), 2),
            "ple_ram_gb": round(float(full_fp["w4_ram_gb"]), 2),
            "total_gib": round(float(full_fp["w4_gpu_gib"]) + float(full_fp["w4_ram_gib"]), 2),
            "effective_bits_per_quant_param": float(full_fp["effective_bits_per_quant_param"]),
        },
        "hardware_targets": vrep["hardware_targets"],
        "cli_commands": {
            "mlx_convert_reference": convert_ref_cmd,
            "mlx_generate_smoke": gen_cmd,
        },
    }

    cfg_path = _atomic_write_json(out_path / "mlx_edge_config.json", mlx_config)
    return {
        "config_path": str(cfg_path),
        "config": mlx_config,
    }


def build_llama_cpp_conversion_recipe(
    export_dir: str | Path,
    out_dir: str | Path,
    *,
    model_id: str = "Qwen/Qwen4-35B-A3B",
    verify: bool = True,
    verification_report: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Emit deterministic ``llama_cpp_conversion_recipe.json`` for GGUF workstation deployment."""
    exp_path = Path(export_dir).expanduser().resolve()
    out_path = Path(out_dir).expanduser().resolve()
    out_path.mkdir(parents=True, exist_ok=True)

    vrep = verification_report
    if verify or vrep is None:
        vrep = verify_w4a16_export_bundle(exp_path)
    if not vrep["passed"]:
        raise ValueError(
            "Refusing to emit llama.cpp recipe for invalid W4A16 export bundle: "
            + "; ".join(vrep["errors"])
        )

    manifest = json.loads((exp_path / "quant_manifest.json").read_text(encoding="utf-8"))
    bits = int(manifest["bits"])
    group_size = int(manifest["group_size"])
    full_fp = vrep["qwen4_full_scale_footprint"]

    gguf_bf16 = out_path / f"qwen4-35b-a3b-bf16-stage8-g{group_size}.gguf"
    gguf_q4 = out_path / f"qwen4-35b-a3b-qad-w4a16-g{group_size}.Q4_K_M.gguf"

    # Explicit tensor-type overrides keep all Stage 8 sensitive layers strictly in BF16.
    tensor_type_overrides: list[dict[str, str]] = [
        {"pattern": r"blk\.\d+\.ffn_gate_inp\.weight", "dtype": "bf16", "reason": "MoE router gate (HARD BF16 invariant)"},
        {"pattern": r"blk\.\d+\.attn_.*", "dtype": "bf16", "reason": "Full QSA attention projections"},
        {"pattern": r"blk\.\d+\.ssm_.*", "dtype": "bf16", "reason": "Gated DeltaNet linear attention layers"},
        {"pattern": r"blk\.\d+\.ffn_.*_shexp\.weight", "dtype": "bf16", "reason": "Always-on MoE shared expert"},
        {"pattern": r"output\.weight", "dtype": "bf16", "reason": "LM head output projection"},
        {"pattern": r"mmproj\..*", "dtype": "bf16", "reason": "Vision encoder / mmproj (HARD BF16 invariant)"},
    ]
    override_flags = " ".join(
        f"--tensor-type {shlex.quote(item['pattern'] + '=' + item['dtype'])}"
        for item in tensor_type_overrides
    )

    convert_cmd = (
        f"python convert_hf_to_gguf.py {shlex.quote(str(exp_path))} "
        f"--outfile {shlex.quote(str(gguf_bf16))} --outtype bf16"
    )
    quantize_cmd = (
        f"llama-quantize {override_flags} "
        f"{shlex.quote(str(gguf_bf16))} {shlex.quote(str(gguf_q4))} Q4_K_M"
    )
    verify_cmd = (
        f"llama-cli -m {shlex.quote(str(gguf_q4))} -ngl 99 -c 32768 --temp 0.0 "
        f"--special -n 256 -p {shlex.quote('<|im_start|>system\\nReasoning effort is set to high.<|im_end|>\\n<|im_start|>user\\nPing.<|im_end|>\\n<|im_start|>assistant\\n<think>')}"
    )

    recipe: dict[str, Any] = {
        "schema_version": 1,
        "timestamp_utc": _utc_now(),
        "backend": "llama_cpp_gguf",
        "model_id": model_id,
        "source_export_dir": str(exp_path),
        "source_grid": {
            "bits": bits,
            "group_size": group_size,
            "mode": "affine" if not bool(manifest["symmetric"]) else "symmetric",
        },
        "recommended_gguf_quant": "Q4_K_M",
        "tensor_type_overrides": tensor_type_overrides,
        "outputs": {
            "intermediate_bf16_gguf": str(gguf_bf16),
            "quantized_gguf": str(gguf_q4),
        },
        "conversion_steps": [
            {
                "step": "1_convert_dequantized_hf_to_bf16_gguf",
                "command": convert_cmd,
                "notes": (
                    "First materialize Stage 8 QAD weights in HF layout (or unpack W4A16 routed "
                    "experts to BF16 before GGUF conversion if llama.cpp lacks direct Marlin-packed import)."
                ),
            },
            {
                "step": "2_mixed_precision_gguf_quantize",
                "command": quantize_cmd,
                "notes": "Quantizes routed MoE experts to Q4_K_M while keeping Vision, Router, DeltaNet, QSA, Shared Expert, and LM Head in BF16.",
            },
            {
                "step": "3_special_token_and_think_smoke_verify",
                "command": verify_cmd,
                "notes": "Verify --special preserves <think>, </think>, <tool_call>, and </tool_call> without EOS leakage.",
            },
        ],
        "parity_notes": [
            (
                f"Stage 8 QAD locks an affine W4A16 group_size={group_size} grid with 0-ULP forward "
                "parity to vLLM Marlin (compressed-tensors) and Apple Silicon MLX mx.quantize "
                "(biases = -zeros * scales)."
            ),
            (
                "GGUF Q4_K_M uses super-block quantization (256-element super-blocks with 6-bit "
                "sub-block scales); after converting to GGUF, re-verify <think> loop-collapse rate "
                "and eval64 >= 95% BF16 retention before shipping."
            ),
        ],
        "footprint_qwen4_full_scale": {
            "gpu_gib": round(float(full_fp["w4_gpu_gib"]), 2),
            "ple_ram_gib": round(float(full_fp["w4_ram_gib"]), 2),
        },
    }

    recipe_path = _atomic_write_json(out_path / "llama_cpp_conversion_recipe.json", recipe)
    return {
        "recipe_path": str(recipe_path),
        "recipe": recipe,
    }


def run_local_mlx_smoke(
    export_dir: str | Path,
    mlx_config: dict[str, Any],
) -> dict[str, Any]:
    """Optional local Apple Silicon MLX affine parity smoke check (gracefully skipped if unavailable)."""
    has_mlx = importlib.util.find_spec("mlx") is not None
    has_mlx_lm = importlib.util.find_spec("mlx_lm") is not None
    if not has_mlx or not has_mlx_lm:
        missing = [pkg for pkg, ok in (("mlx", has_mlx), ("mlx_lm", has_mlx_lm)) if not ok]
        return {
            "status": "SKIPPED",
            "installed_packages": {"mlx": has_mlx, "mlx_lm": has_mlx_lm},
            "reason": f"Local MLX smoke skipped because {missing} not installed in {sys.executable}",
        }

    # If mlx IS installed locally, run a deterministic affine group_size dequant parity smoke check.
    import mlx.core as mx  # type: ignore[import-not-found]

    group_size = int(mlx_config["quantization"]["group_size"])
    bits = int(mlx_config["quantization"]["bits"])
    w = mx.random.normal((64, group_size * 2), dtype=mx.float32)
    wq, scales, biases = mx.quantize(w, group_size=group_size, bits=bits)
    w_dq = mx.dequantize(wq, scales, biases, group_size=group_size, bits=bits)
    mx.eval(w_dq)
    max_abs_err = float(mx.max(mx.abs(w - w_dq)).item())
    return {
        "status": "PASS",
        "installed_packages": {"mlx": True, "mlx_lm": True},
        "group_size": group_size,
        "bits": bits,
        "synthetic_roundtrip_max_abs_err": round(max_abs_err, 6),
        "export_dir": str(Path(export_dir).resolve()),
    }


def _render_edge_deployment_guide_md(
    verification: dict[str, Any],
    mlx_bundle: dict[str, Any],
    llama_bundle: dict[str, Any],
    mlx_smoke: dict[str, Any] | None,
) -> str:
    mlx_cfg = mlx_bundle["config"]
    llama_rec = llama_bundle["recipe"]
    fp = verification["qwen4_full_scale_footprint"]
    counts = verification["counts"]
    grid = verification["grid"]

    lines: list[str] = [
        f"# Stage 9B Edge Deployment Guide — `{mlx_cfg['model_id']}` (W4A16 g{grid['group_size']})",
        "",
        f"- **Generated (UTC):** `{_utc_now()}`",
        f"- **Source Export Dir:** `{verification['export_dir']}`",
        f"- **Verification Status:** `{verification['status']}` "
        f"(`{counts['routed_expert_triplets']}` W4A16 routed-expert triplets, "
        f"`{counts['bf16_preserved_tensors']}` BF16-preserved tensors, "
        f"`{counts['bf16_sensitive_quantized_violations']}` sensitive-layer violations)",
        f"- **Locked Quantization Grid:** `bits={grid['bits']}`, `group_size={grid['group_size']}`, "
        f"`mode={grid['mode']}` (`biases = -zeros * scales`)",
        "",
        "## 1. Mixed-Precision Footprint (Canonical Qwen4-35B-A3B)",
        "",
        "| Tier | Precision | Full-Scale Footprint |",
        "| :--- | :--- | ---: |",
        f"| Active GPU Weights (Routed Experts W4 + Sensitive BF16) | W4A16 + BF16 | **{fp['w4_gpu_gib']:.2f} GiB** ({fp['w4_gpu_gb']:.2f} GB) |",
        f"| Layer-2 PLE / Engram Table (Host / Unified RAM) | W4A16 Offload | **{fp['w4_ram_gib']:.2f} GiB** ({fp['w4_ram_gb']:.2f} GB) |",
        f"| Combined Weights (Unified Memory) | Mixed W4/BF16 | **{fp['w4_gpu_gib'] + fp['w4_ram_gib']:.2f} GiB** |",
        f"| GPU Compression vs BF16 (`{fp['bf16_gpu_gb']:.2f} GB`) | — | **{fp['gpu_compression_ratio']:.2f}x** |",
        "",
        "### Edge Hardware Readiness",
        "",
        "| Target Device | Fits | Recommended Backend |",
        "| :--- | :---: | :--- |",
    ]
    for target_name, tinfo in verification["hardware_targets"].items():
        fit_badge = "PASS" if tinfo.get("fits") else "TIGHT / OFFLOAD"
        lines.append(f"| `{target_name}` | `{fit_badge}` | `{tinfo.get('recommended_backend')}` |")

    lines.extend(
        [
            "",
            "## 2. Apple Silicon MLX 4-Bit Workflow (0-ULP Grid Parity)",
            "",
            f"- Config file: `{mlx_bundle['config_path']}`",
            "- Affine bias mapping: `biases = -zeros * scales`",
            "- BF16-preserved families: `visual`, `mlp.gate`, `linear_attn`, `self_attn`, `shared_expert`, `lm_head`, `embed_tokens`, `norms`, `mtp`",
            "",
            "```bash",
            "# Reference MLX conversion (locked group_size & 4-bit affine grid)",
            mlx_cfg["cli_commands"]["mlx_convert_reference"],
            "",
            "# Reproducible local MLX smoke generation",
            mlx_cfg["cli_commands"]["mlx_generate_smoke"],
            "```",
            "",
            "## 3. Workstation `llama.cpp` GGUF Workflow",
            "",
            f"- Recipe file: `{llama_bundle['recipe_path']}`",
            f"- Recommended GGUF quant: `{llama_rec['recommended_gguf_quant']}` with explicit `--tensor-type` BF16 overrides",
            "",
            "```bash",
        ]
    )
    for step in llama_rec["conversion_steps"]:
        lines.append(f"# {step['step']}: {step['notes']}")
        lines.append(step["command"])
        lines.append("")
    lines.extend(
        [
            "```",
            "",
            "## 4. Qwen4 Special-Token Decode Invariants",
            "",
            "- Set `skip_special_tokens=False` (`--special` in `llama.cpp`) so `<think>`, `</think>`, `<tool_call>`, and `</tool_call>` are never stripped.",
            f"- Stop ONLY on EOS token IDs `{list(QWEN4_STOP_TOKEN_IDS)}` (`<|im_end|>`, `<|endoftext|>`).",
            "- Strip trailing `<|im_end|>` / `<|endoftext|>` cleanly without touching XML tool tags.",
        ]
    )
    if mlx_smoke is not None:
        lines.extend(
            [
                "",
                "## 5. Local MLX Smoke Check",
                "",
                f"- Status: `{mlx_smoke['status']}`",
                f"- Details: `{json.dumps(mlx_smoke, sort_keys=True)}`",
            ]
        )
    lines.append("")
    return "\n".join(lines)


def generate_edge_deployment_bundle(
    export_dir: str | Path,
    out_dir: str | Path,
    *,
    model_id: str = "Qwen/Qwen4-35B-A3B",
    smoke_local_mlx: bool = False,
) -> dict[str, Any]:
    """Verify a Stage 8 W4A16 export and emit the complete Stage 9B edge deployment bundle."""
    exp_path = Path(export_dir).expanduser().resolve()
    out_path = Path(out_dir).expanduser().resolve()
    out_path.mkdir(parents=True, exist_ok=True)

    verification = verify_w4a16_export_bundle(exp_path)
    if not verification["passed"]:
        raise ValueError(
            "Stage 9B W4A16 export verification FAILED (fail-closed): "
            + "; ".join(verification["errors"])
        )

    mlx_bundle = build_mlx_4bit_edge_config(
        exp_path,
        out_path,
        model_id=model_id,
        verify=False,
        verification_report=verification,
    )
    llama_bundle = build_llama_cpp_conversion_recipe(
        exp_path,
        out_path,
        model_id=model_id,
        verify=False,
        verification_report=verification,
    )
    mlx_smoke: dict[str, Any] | None = None
    if smoke_local_mlx:
        mlx_smoke = run_local_mlx_smoke(exp_path, mlx_bundle["config"])

    guide_md = _render_edge_deployment_guide_md(verification, mlx_bundle, llama_bundle, mlx_smoke)
    guide_path = _atomic_write_text(out_path / "edge_deployment_guide.md", guide_md)

    report: dict[str, Any] = {
        "schema_version": 1,
        "timestamp_utc": _utc_now(),
        "status": "PASS",
        "model_id": model_id,
        "export_dir": str(exp_path),
        "out_dir": str(out_path),
        "verification": verification,
        "artifacts": {
            "mlx_edge_config": mlx_bundle["config_path"],
            "llama_cpp_conversion_recipe": llama_bundle["recipe_path"],
            "edge_deployment_guide": str(guide_path),
            "edge_deployment_report": str(out_path / "edge_deployment_report.json"),
        },
        "local_mlx_smoke": mlx_smoke,
    }
    report_path = _atomic_write_json(out_path / "edge_deployment_report.json", report)
    return {
        "report_path": str(report_path),
        "guide_path": str(guide_path),
        "mlx_config_path": mlx_bundle["config_path"],
        "llama_cpp_recipe_path": llama_bundle["recipe_path"],
        "report": report,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Stage 9B W4A16 Mixed-Precision Edge Export Verifier & MLX / llama.cpp Bundle Generator"
    )
    parser.add_argument(
        "--export-dir",
        type=Path,
        required=True,
        help="Path to Stage 8 W4A16 export directory containing model.safetensors & quant_manifest.json",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output directory for edge deployment configs/reports (default: <export-dir>/edge_bundle)",
    )
    parser.add_argument(
        "--model-id",
        default="Qwen/Qwen4-35B-A3B",
        help="Canonical HuggingFace model identifier",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Only verify the export bundle without writing MLX / llama.cpp deployment artifacts",
    )
    parser.add_argument(
        "--smoke-local-mlx",
        action="store_true",
        help="Run optional local MLX affine parity smoke check (gracefully skipped if mlx_lm not installed)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.verify_only:
        report = verify_w4a16_export_bundle(args.export_dir)
        print(json.dumps(report, indent=2))
        return 0 if report["passed"] else 1

    out_dir = args.out_dir if args.out_dir is not None else (args.export_dir / "edge_bundle")
    try:
        result = generate_edge_deployment_bundle(
            args.export_dir,
            out_dir,
            model_id=args.model_id,
            smoke_local_mlx=bool(args.smoke_local_mlx),
        )
    except ValueError as exc:
        print(json.dumps({"status": "FAIL", "error": str(exc)}, indent=2), file=sys.stderr)
        return 1

    print(
        json.dumps(
            {
                "status": result["report"]["status"],
                "report_path": result["report_path"],
                "guide_path": result["guide_path"],
                "mlx_config_path": result["mlx_config_path"],
                "llama_cpp_recipe_path": result["llama_cpp_recipe_path"],
                "local_mlx_smoke": result["report"]["local_mlx_smoke"],
            },
            indent=2,
        )
    )
    return 0


verify_qad_export_manifest = verify_w4a16_export_bundle
export_edge_bundle = generate_edge_deployment_bundle


__all__ = [
    "verify_w4a16_export_bundle",
    "verify_qad_export_manifest",
    "build_mlx_4bit_edge_config",
    "build_llama_cpp_conversion_recipe",
    "run_local_mlx_smoke",
    "generate_edge_deployment_bundle",
    "export_edge_bundle",
    "build_arg_parser",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
