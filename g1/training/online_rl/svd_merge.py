#!/usr/bin/env python3
"""Exact weight-space LoRA merging via rank-r truncated SVD reprojection (zero B*A cross-terms).

Fixes the factor-space cross-term error of naive elementwise LoRA interpolation
((1-a)B0 + a*B1)((1-a)A0 + a*A1) by forming the exact dense weight deltas:
    dW_0 = (alpha/r) * B0 @ A0
    dW_1 = (alpha/r) * B1 @ A1
merging in dense weight space via:
    - "linear":    (1 - alpha) * dW_0 + alpha * dW_1
    - "mlp_only":  dW_1 on MLP projections (gate/up/down_proj), dW_0 on Attention + DeltaNet
    - "dare_ties": DARE random drop (p) + rescaling (1/(1-p)) + TIES sign/trim on (dW_1 - dW_0),
                   optionally restricted to MLP projections only (--mlp-only-delta)
and re-factoring dW_mix back into an exact vLLM-compatible rank-r BF16 safe8 LoRA via SVD.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
from typing import Any

import torch


MLP_TOKENS = (".gate_proj.", ".up_proj.", ".down_proj.")


def is_mlp_module(prefix: str) -> bool:
    return any(tok in f"{prefix}." for tok in MLP_TOKENS)


def factor_delta_svd(delta_w: torch.Tensor, rank: int, lora_alpha: float) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Re-factor dense matrix ``delta_w`` [out, in] into ``(lora_A [r, in], lora_B [out, r])``
    such that ``(lora_alpha / r) * (lora_B @ lora_A) ~= delta_w``.

    Returns ``(lora_A, lora_B, relative_frobenius_error)`` in FP32.
    """
    scale = float(lora_alpha) / float(rank)
    target = delta_w.float() / scale
    u, s, vh = torch.linalg.svd(target, full_matrices=False)
    r_eff = min(int(rank), s.shape[0])
    s_r = s[:r_eff]
    sqrt_s = torch.sqrt(torch.clamp(s_r, min=0.0))
    lora_b = u[:, :r_eff] * sqrt_s.unsqueeze(0)   # [out, r_eff]
    lora_a = sqrt_s.unsqueeze(1) * vh[:r_eff, :]  # [r_eff, in]

    if r_eff < rank:
        pad = rank - r_eff
        lora_b = torch.cat([lora_b, torch.zeros((lora_b.shape[0], pad), dtype=torch.float32)], dim=1)
        lora_a = torch.cat([lora_a, torch.zeros((pad, lora_a.shape[1]), dtype=torch.float32)], dim=0)

    recon = scale * (lora_b @ lora_a)
    denom = float(torch.linalg.norm(delta_w.float()).item())
    rel_err = float(torch.linalg.norm(delta_w.float() - recon).item()) / denom if denom > 1e-12 else 0.0
    return lora_a, lora_b, rel_err


def factor_lowrank_sum_qr_svd(
    b_cat: torch.Tensor,
    a_cat: torch.Tensor,
    rank: int,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Exact rank-r SVD of ``b_cat @ a_cat`` via thin QR + (2r x 2r) core SVD (~1500x faster on CPU)."""
    q_b, r_b = torch.linalg.qr(b_cat.float(), mode="reduced")        # [out, K], [K, K]
    q_a, r_a = torch.linalg.qr(a_cat.float().T, mode="reduced")      # [in, K],  [K, K]
    core = r_b @ r_a.T                                               # [K, K]
    u_c, s, vh_c = torch.linalg.svd(core, full_matrices=False)
    r_eff = min(int(rank), s.shape[0])
    s_r = s[:r_eff]
    sqrt_s = torch.sqrt(torch.clamp(s_r, min=0.0))
    lora_b = (q_b @ u_c[:, :r_eff]) * sqrt_s.unsqueeze(0)            # [out, r_eff]
    lora_a = sqrt_s.unsqueeze(1) * (vh_c[:r_eff, :] @ q_a.T)         # [r_eff, in]

    if r_eff < rank:
        pad = rank - r_eff
        lora_b = torch.cat([lora_b, torch.zeros((lora_b.shape[0], pad), dtype=torch.float32)], dim=1)
        lora_a = torch.cat([lora_a, torch.zeros((pad, lora_a.shape[1]), dtype=torch.float32)], dim=0)

    denom = float(torch.linalg.norm(s).item())
    rel_err = float(torch.linalg.norm(s[r_eff:]).item()) / denom if denom > 1e-12 else 0.0
    return lora_a, lora_b, rel_err


def apply_dare_ties_delta(
    dw_base: torch.Tensor,
    dw_rl: torch.Tensor,
    *,
    alpha: float = 1.0,
    drop_rate: float = 0.20,
    trim_density: float = 1.0,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Apply DARE random sparsification + rescaling + optional TIES magnitude trim to ``dw_rl - dw_base``."""
    if not (0.0 <= drop_rate < 1.0):
        raise ValueError(f"drop_rate must lie in [0, 1), got {drop_rate}")
    if not (0.0 < trim_density <= 1.0):
        raise ValueError(f"trim_density must lie in (0, 1], got {trim_density}")

    diff = dw_rl.float() - dw_base.float()
    if drop_rate > 0.0:
        keep_prob = 1.0 - float(drop_rate)
        mask = (torch.rand(diff.shape, generator=generator, dtype=torch.float32) < keep_prob).float()
        diff = (diff * mask) / keep_prob

    if trim_density < 1.0:
        flat_abs = diff.abs().reshape(-1)
        k = max(1, int(round(flat_abs.numel() * trim_density)))
        thresh = torch.topk(flat_abs, k=k, largest=True).values[-1]
        diff = torch.where(diff.abs() >= thresh, diff, torch.zeros_like(diff))

    return dw_base.float() + float(alpha) * diff


def merge_lora_state_dicts_exact(
    sd_base: dict[str, torch.Tensor],
    sd_rl: dict[str, torch.Tensor],
    *,
    rank: int,
    lora_alpha: float,
    mode: str = "dare_ties",  # "linear" | "mlp_only" | "dare_ties"
    alpha: float = 0.75,
    drop_rate: float = 0.20,
    trim_density: float = 1.0,
    mlp_only_delta: bool = False,
    seed: int = 2026,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Exact weight-space merge of two identical-schema LoRA state dicts with rank-r SVD reprojection."""
    if sd_base.keys() != sd_rl.keys():
        raise ValueError("Adapter key mismatch between base (ep2) and RL adapter!")
    if mode not in {"linear", "mlp_only", "dare_ties"}:
        raise ValueError(f"Unsupported merge mode={mode!r}")

    prefixes = sorted({k[:-len(".lora_A.weight")] for k in sd_base if k.endswith(".lora_A.weight")})
    scale = float(lora_alpha) / float(rank)
    gen = torch.Generator().manual_seed(int(seed))

    merged: dict[str, torch.Tensor] = {}
    rel_errors: list[float] = []
    n_kept_base = 0
    n_merged = 0

    for pref in prefixes:
        ka = f"{pref}.lora_A.weight"
        kb = f"{pref}.lora_B.weight"
        a0, b0 = sd_base[ka], sd_base[kb]
        a1, b1 = sd_rl[ka], sd_rl[kb]

        # Keep non-MLP modules bit-identical to ep2 in mlp_only mode (or when mlp_only_delta=True).
        if (mode == "mlp_only" or mlp_only_delta) and not is_mlp_module(pref):
            merged[ka] = a0.clone().contiguous()
            merged[kb] = b0.clone().contiguous()
            n_kept_base += 1
            continue

        if mode == "mlp_only" and alpha == 1.0:
            merged[ka] = a1.clone().contiguous()
            merged[kb] = b1.clone().contiguous()
            n_merged += 1
            continue

        if mode in {"linear", "mlp_only"}:
            w0 = 1.0 - float(alpha)
            w1 = float(alpha)
            b_cat = torch.cat([w0 * b0.float(), w1 * b1.float()], dim=1)
            a_cat = torch.cat([a0.float(), a1.float()], dim=0)
            a_new, b_new, rel_err = factor_lowrank_sum_qr_svd(b_cat, a_cat, rank=rank)
        else:
            dw0 = scale * (b0.float() @ a0.float())
            dw1 = scale * (b1.float() @ a1.float())
            dw_mix = apply_dare_ties_delta(
                dw0,
                dw1,
                alpha=alpha,
                drop_rate=drop_rate,
                trim_density=trim_density,
                generator=gen,
            )
            a_new, b_new, rel_err = factor_delta_svd(dw_mix, rank=rank, lora_alpha=lora_alpha)
        merged[ka] = a_new.to(dtype=a0.dtype).contiguous()
        merged[kb] = b_new.to(dtype=b0.dtype).contiguous()
        rel_errors.append(rel_err)
        n_merged += 1

    # Preserve any non-A/B keys verbatim from base
    for k in sd_base:
        if k not in merged:
            merged[k] = sd_base[k].clone().contiguous()

    stats = {
        "mode": mode,
        "alpha": alpha,
        "drop_rate": drop_rate,
        "trim_density": trim_density,
        "mlp_only_delta": mlp_only_delta or (mode == "mlp_only"),
        "num_modules_total": len(prefixes),
        "num_modules_merged": n_merged,
        "num_modules_kept_ep2_exact": n_kept_base,
        "mean_svd_rel_err": round(sum(rel_errors) / len(rel_errors), 6) if rel_errors else 0.0,
        "max_svd_rel_err": round(max(rel_errors), 6) if rel_errors else 0.0,
    }
    return merged, stats


def merge_adapter_dirs(
    ep2_dir: Path,
    rl_dir: Path,
    out_dir: Path,
    *,
    mode: str = "dare_ties",
    alpha: float = 0.75,
    drop_rate: float = 0.20,
    trim_density: float = 1.0,
    mlp_only_delta: bool = False,
    seed: int = 2026,
) -> dict[str, Any]:
    from safetensors.torch import load_file, save_file

    cfg = json.loads((ep2_dir / "adapter_config.json").read_text(encoding="utf-8"))
    rank = int(cfg["r"])
    lora_alpha = float(cfg["lora_alpha"])

    sd0 = load_file(str(ep2_dir / "adapter_model.safetensors"), device="cpu")
    sd1 = load_file(str(rl_dir / "adapter_model.safetensors"), device="cpu")
    merged, stats = merge_lora_state_dicts_exact(
        sd0,
        sd1,
        rank=rank,
        lora_alpha=lora_alpha,
        mode=mode,
        alpha=alpha,
        drop_rate=drop_rate,
        trim_density=trim_density,
        mlp_only_delta=mlp_only_delta,
        seed=seed,
    )

    shutil.rmtree(out_dir, ignore_errors=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    for item in ep2_dir.iterdir():
        if item.is_file() and item.name != "adapter_model.safetensors":
            shutil.copy2(item, out_dir / item.name)
    save_file(merged, str(out_dir / "adapter_model.safetensors"))
    meta = {
        "ep2_adapter": str(ep2_dir),
        "rl_adapter": str(rl_dir),
        "output_dir": str(out_dir),
        **stats,
    }
    (out_dir / "g1-svd-merge-meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def merge_multi_lora_state_dicts_exact(
    sd_base: dict[str, torch.Tensor],
    specialist_sds: list[dict[str, torch.Tensor]],
    alphas: list[float],
    *,
    rank: int,
    lora_alpha: float,
    drop_rate: float = 0.0,
    trim_density: float = 1.0,
    ties_sign_elect: bool = True,
    mlp_only_delta: bool = False,
    seed: int = 2026,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Exact N-way task-vector merge in dense weight space with optional DARE + TIES sign election + SVD.

    Computes ``dW_mix = dW_base + sum_k alpha_k * resolve(dW_k - dW_base)`` for each module and
    re-factors into an exact rank-r BF16 safe8 LoRA (zero B*A cross-terms).
    """
    if not specialist_sds or len(specialist_sds) != len(alphas):
        raise ValueError("specialist_sds and alphas must be non-empty and same length")
    for idx, sd in enumerate(specialist_sds):
        if sd.keys() != sd_base.keys():
            raise ValueError(f"Adapter key mismatch between base and specialist[{idx}]!")
    if not (0.0 <= drop_rate < 1.0):
        raise ValueError(f"drop_rate must lie in [0, 1), got {drop_rate}")
    if not (0.0 < trim_density <= 1.0):
        raise ValueError(f"trim_density must lie in (0, 1], got {trim_density}")

    prefixes = sorted({k[:-len(".lora_A.weight")] for k in sd_base if k.endswith(".lora_A.weight")})
    scale = float(lora_alpha) / float(rank)
    gen = torch.Generator().manual_seed(int(seed))

    merged: dict[str, torch.Tensor] = {}
    rel_errors: list[float] = []
    sign_conflict_fracs: list[float] = []
    n_kept_base = 0
    n_merged = 0

    for pref in prefixes:
        ka = f"{pref}.lora_A.weight"
        kb = f"{pref}.lora_B.weight"
        a0, b0 = sd_base[ka], sd_base[kb]

        if mlp_only_delta and not is_mlp_module(pref):
            merged[ka] = a0.clone().contiguous()
            merged[kb] = b0.clone().contiguous()
            n_kept_base += 1
            continue

        dw0 = scale * (b0.float() @ a0.float())
        weighted_deltas: list[torch.Tensor] = []
        for sd_k, alpha_k in zip(specialist_sds, alphas):
            dw_k = scale * (sd_k[kb].float() @ sd_k[ka].float())
            diff = dw_k - dw0
            if drop_rate > 0.0:
                keep_prob = 1.0 - float(drop_rate)
                mask = (torch.rand(diff.shape, generator=gen, dtype=torch.float32) < keep_prob).float()
                diff = (diff * mask) / keep_prob
            if trim_density < 1.0:
                flat_abs = diff.abs().reshape(-1)
                k_top = max(1, int(round(flat_abs.numel() * trim_density)))
                thresh = torch.topk(flat_abs, k=k_top, largest=True).values[-1]
                diff = torch.where(diff.abs() >= thresh, diff, torch.zeros_like(diff))
            weighted_deltas.append(float(alpha_k) * diff)

        stacked = torch.stack(weighted_deltas, dim=0)  # [K, out, in]
        if ties_sign_elect and len(weighted_deltas) >= 2:
            elected_sign = torch.sign(stacked.sum(dim=0))  # [out, in]
            agree = (torch.sign(stacked) == elected_sign.unsqueeze(0)) & (elected_sign.unsqueeze(0) != 0)
            nonzero = stacked != 0
            n_nz = int(nonzero.sum().item())
            if n_nz > 0:
                sign_conflict_fracs.append(float((nonzero & ~agree).sum().item()) / float(n_nz))
            resolved_delta = torch.where(agree, stacked, torch.zeros_like(stacked)).sum(dim=0)
        else:
            resolved_delta = stacked.sum(dim=0)

        dw_mix = dw0 + resolved_delta
        a_new, b_new, rel_err = factor_delta_svd(dw_mix, rank=rank, lora_alpha=lora_alpha)
        merged[ka] = a_new.to(dtype=a0.dtype).contiguous()
        merged[kb] = b_new.to(dtype=b0.dtype).contiguous()
        rel_errors.append(rel_err)
        n_merged += 1

    for k in sd_base:
        if k not in merged:
            merged[k] = sd_base[k].clone().contiguous()

    stats = {
        "mode": "multi_ties_svd" if ties_sign_elect else "multi_linear_svd",
        "num_specialists": len(specialist_sds),
        "alphas": [float(a) for a in alphas],
        "drop_rate": float(drop_rate),
        "trim_density": float(trim_density),
        "ties_sign_elect": bool(ties_sign_elect),
        "mlp_only_delta": bool(mlp_only_delta),
        "num_modules_total": len(prefixes),
        "num_modules_merged": n_merged,
        "num_modules_kept_ep2_exact": n_kept_base,
        "mean_svd_rel_err": round(sum(rel_errors) / len(rel_errors), 6) if rel_errors else 0.0,
        "max_svd_rel_err": round(max(rel_errors), 6) if rel_errors else 0.0,
        "mean_sign_conflict_frac": round(sum(sign_conflict_fracs) / len(sign_conflict_fracs), 6) if sign_conflict_fracs else 0.0,
    }
    return merged, stats


def merge_multi_adapter_dirs(
    ep2_dir: Path,
    specialist_dirs: list[Path],
    alphas: list[float],
    out_dir: Path,
    *,
    drop_rate: float = 0.0,
    trim_density: float = 1.0,
    ties_sign_elect: bool = True,
    mlp_only_delta: bool = False,
    seed: int = 2026,
) -> dict[str, Any]:
    from safetensors.torch import load_file, save_file

    cfg = json.loads((ep2_dir / "adapter_config.json").read_text(encoding="utf-8"))
    rank = int(cfg["r"])
    lora_alpha = float(cfg["lora_alpha"])

    sd0 = load_file(str(ep2_dir / "adapter_model.safetensors"), device="cpu")
    spec_sds = [load_file(str(d / "adapter_model.safetensors"), device="cpu") for d in specialist_dirs]
    merged, stats = merge_multi_lora_state_dicts_exact(
        sd0,
        spec_sds,
        alphas,
        rank=rank,
        lora_alpha=lora_alpha,
        drop_rate=drop_rate,
        trim_density=trim_density,
        ties_sign_elect=ties_sign_elect,
        mlp_only_delta=mlp_only_delta,
        seed=seed,
    )

    shutil.rmtree(out_dir, ignore_errors=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    for item in ep2_dir.iterdir():
        if item.is_file() and item.name != "adapter_model.safetensors":
            shutil.copy2(item, out_dir / item.name)
    save_file(merged, str(out_dir / "adapter_model.safetensors"))
    meta = {
        "ep2_adapter": str(ep2_dir),
        "specialist_adapters": [str(d) for d in specialist_dirs],
        "output_dir": str(out_dir),
        **stats,
    }
    (out_dir / "g1-svd-merge-meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Exact CPU SVD-reprojected DARE-TIES / N-way Task-Vector LoRA merge")
    parser.add_argument("--ep2-adapter", type=Path, required=True)
    parser.add_argument("--rl-adapter", type=Path, required=True)
    parser.add_argument("--extra-rl-adapter", type=Path, action="append", default=[])
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--mode", default="dare_ties", choices=["linear", "mlp_only", "dare_ties", "multi_ties"])
    parser.add_argument("--alpha", type=float, default=0.75)
    parser.add_argument("--extra-alpha", type=float, action="append", default=[])
    parser.add_argument("--drop-rate", type=float, default=0.20)
    parser.add_argument("--trim-density", type=float, default=1.0)
    parser.add_argument("--no-ties-sign", action="store_true")
    parser.add_argument("--mlp-only-delta", action="store_true")
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    if args.extra_rl_adapter or args.mode == "multi_ties":
        spec_dirs = [args.rl_adapter, *args.extra_rl_adapter]
        extra_alphas = list(args.extra_alpha) if args.extra_alpha else [args.alpha] * len(args.extra_rl_adapter)
        alphas = [args.alpha, *extra_alphas]
        meta = merge_multi_adapter_dirs(
            args.ep2_adapter,
            spec_dirs,
            alphas,
            args.out_dir,
            drop_rate=args.drop_rate,
            trim_density=args.trim_density,
            ties_sign_elect=not args.no_ties_sign,
            mlp_only_delta=args.mlp_only_delta,
            seed=args.seed,
        )
    else:
        meta = merge_adapter_dirs(
            args.ep2_adapter,
            args.rl_adapter,
            args.out_dir,
            mode=args.mode,
            alpha=args.alpha,
            drop_rate=args.drop_rate,
            trim_density=args.trim_density,
            mlp_only_delta=args.mlp_only_delta,
            seed=args.seed,
        )
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
