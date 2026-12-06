#!/usr/bin/env python3
"""Generate publication-grade Stage 6 figures (300 DPI PNG + vector PDF) and extract
authentic qualitative trajectory case studies from our archived 3x3x328 OSWorld traces.
"""
from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
import tarfile
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
STAGE6_OUT = REPO_ROOT / "output/stage6-eval328/concurrent-3arm-20261205"
PAPER_DIR = REPO_ROOT / "reports/stage6_flagship_paper"
FIG_DIR = PAPER_DIR / "figures"

DOMAINS_10 = [
    "libreoffice_writer",
    "vs_code",
    "os",
    "thunderbird",
    "gimp",
    "libreoffice_impress",
    "vlc",
    "chrome",
    "libreoffice_calc",
    "multi_apps",
]

DOMAIN_LABELS = {
    "libreoffice_writer": "Writer (22)",
    "vs_code": "VS Code (18)",
    "os": "OS / Bash (19)",
    "thunderbird": "Thunderbird (14)",
    "gimp": "GIMP (16)",
    "libreoffice_impress": "Impress (47)",
    "vlc": "VLC (15)",
    "chrome": "Chrome (41)",
    "libreoffice_calc": "Calc (46)",
    "multi_apps": "Multi-Apps (90)",
}


def _setup_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "figure.dpi": 300,
    })


def _save(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def make_fig1_capability_progression(rep: dict[str, Any]) -> None:
    ag = rep["capability_summary"]["arm_aggregates"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.8), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Panel A: 10-Domain eval64 Progression Across Stages 0-6
    labels_64 = [
        "Base 4B\n+<think>",
        "Stage 2\nMulti-App SFT",
        "CUA-Lite\n27B Full-FT",
        "Stage 5B\nMOPD (1-LoRA)",
        "Stage 1\nep2 LoRA SFT",
        "Stage 3B\nlo_rl_s12 (1-LoRA)",
        "Stage 6\nS-LoRA System",
    ]
    vals_64 = [29.69, 35.94, 37.50, 40.62, 43.75, 48.44, 51.56]
    colors_64 = ["#94a3b8", "#f59e0b", "#cbd5e1", "#fb7185", "#60a5fa", "#2563eb", "#059669"]
    x1 = np.arange(len(labels_64))
    bars1 = ax1.bar(x1, vals_64, color=colors_64, width=0.60, edgecolor="#1e293b", linewidth=0.7)
    ax1.set_xticks(x1)
    ax1.set_xticklabels(labels_64, rotation=16, ha="right", fontsize=8.5)
    ax1.set_ylabel("Official 10-Domain eval64 pass@1 (%)")
    ax1.set_ylim(0, 60)
    ax1.set_title("(a) Post-Training Progression on 10-Domain eval64")
    for b, v in zip(bars1, vals_64):
        ax1.text(b.get_x() + b.get_width() / 2, v + 1.1, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    # Panel B: Full 3x3x328 Symmetric Benchmark (2,952 Rollouts)
    labels_328 = [
        "Base 4B\n+<think>",
        "Arm 1: ep2\n(LoRA SFT)",
        "Arm 2: lo_rl_s12\n(Single RL LoRA)",
        "Arm 3: G1 S-LoRA\n(3-Expert Live)",
    ]
    p1_means = [
        27.10,
        ag["arm1_ep2"]["pass_at_1"]["mean"],
        ag["arm2_lo_s12"]["pass_at_1"]["mean"],
        ag["arm3_slora"]["pass_at_1"]["mean"],
    ]
    p1_stds = [
        0.0,
        ag["arm1_ep2"]["pass_at_1"]["std"],
        ag["arm2_lo_s12"]["pass_at_1"]["std"],
        ag["arm3_slora"]["pass_at_1"]["std"],
    ]
    mer_means = [
        28.50,
        ag["arm1_ep2"]["mer"]["mean"],
        ag["arm2_lo_s12"]["mer"]["mean"],
        ag["arm3_slora"]["mer"]["mean"],
    ]
    mer_stds = [
        1.22,
        ag["arm1_ep2"]["mer"]["std"],
        ag["arm2_lo_s12"]["mer"]["std"],
        ag["arm3_slora"]["mer"]["std"],
    ]

    x2 = np.arange(len(labels_328))
    w = 0.34
    b_p1 = ax2.bar(x2 - w / 2, p1_means, w, yerr=p1_stds, capsize=3.5, label="pass@1 (%)", color=["#94a3b8", "#60a5fa", "#2563eb", "#059669"], edgecolor="#1e293b", linewidth=0.7)
    b_mer = ax2.bar(x2 + w / 2, mer_means, w, yerr=mer_stds, capsize=3.5, label="MER (%)", color=["#cbd5e1", "#93c5fd", "#60a5fa", "#34d399"], edgecolor="#1e293b", linewidth=0.7, hatch="//")
    ax2.axhline(44.8, color="#dc2626", linestyle="--", linewidth=1.3, label="CUA-Lite 4B Full-FT pass@1 (44.8%, 8.6 GiB)")
    ax2.scatter([3 - w / 2], [44.82], color="#b91c1c", zorder=6, s=36, marker="D", label="G1 S-LoRA Peak Pass (44.82%)")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(labels_328, fontsize=8.8)
    ax2.set_ylabel("Full Uncontaminated eval328 Score (%)")
    ax2.set_ylim(20, 53)
    ax2.set_title("(b) Symmetric 3x3 eval328 Benchmark (2,952 Rollouts)")
    ax2.legend(loc="lower right", fontsize=8.0, framealpha=0.94)
    for idx_b, (b, v, sd) in enumerate(zip(b_p1, p1_means, p1_stds)):
        top_y = max(v + sd, 44.82 if idx_b == 3 else 0.0) + 0.65
        ax2.text(b.get_x() + b.get_width() / 2, top_y, f"{v:.2f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    for b, v, sd in zip(b_mer, mer_means, mer_stds):
        ax2.text(b.get_x() + b.get_width() / 2, v + sd + 0.65, f"{v:.2f}", ha="center", va="bottom", fontsize=7.8, color="#334155")

    fig.tight_layout()
    _save(fig, "fig1_capability_progression")


def make_fig2_domain_specialization(rep: dict[str, Any]) -> None:
    ag = rep["capability_summary"]["arm_aggregates"]
    fig, ax = plt.subplots(figsize=(12.8, 5.2))

    x = np.arange(len(DOMAINS_10))
    w = 0.26
    ep2_m = [ag["arm1_ep2"]["per_domain"][d]["pass_at_1"]["mean"] for d in DOMAINS_10]
    ep2_s = [ag["arm1_ep2"]["per_domain"][d]["pass_at_1"]["std"] for d in DOMAINS_10]
    rl_m = [ag["arm2_lo_s12"]["per_domain"][d]["pass_at_1"]["mean"] for d in DOMAINS_10]
    rl_s = [ag["arm2_lo_s12"]["per_domain"][d]["pass_at_1"]["std"] for d in DOMAINS_10]
    sl_m = [ag["arm3_slora"]["per_domain"][d]["pass_at_1"]["mean"] for d in DOMAINS_10]
    sl_s = [ag["arm3_slora"]["per_domain"][d]["pass_at_1"]["std"] for d in DOMAINS_10]

    ax.bar(x - w, ep2_m, w, yerr=ep2_s, capsize=2.8, label="Arm 1: ep2 (Generalist SFT)", color="#93c5fd", edgecolor="#1e293b", linewidth=0.65)
    ax.bar(x, rl_m, w, yerr=rl_s, capsize=2.8, label="Arm 2: lo_rl_step_12 (Single RL LoRA)", color="#2563eb", edgecolor="#1e293b", linewidth=0.65)
    bars_sl = ax.bar(x + w, sl_m, w, yerr=sl_s, capsize=2.8, label="Arm 3: Live 3-Expert S-LoRA", color="#059669", edgecolor="#1e293b", linewidth=0.65)

    ax.set_xticks(x)
    ax.set_xticklabels([DOMAIN_LABELS[d] for d in DOMAINS_10], rotation=18, ha="right", fontsize=9.2)
    ax.set_ylabel("pass@1 Across 3 Seeds (%, mean ± std)")
    ax.set_ylim(0, 96)
    ax.set_title("Per-Domain 3x eval328 Breakdown: Zero-Shot RL Persistence Transfer & S-LoRA Specialization")
    ax.legend(loc="upper right", fontsize=9.2, framealpha=0.95)

    # Highlight key callouts
    ax.annotate("MOPD Writer\n+16.7pp vs SFT", xy=(0 + w, sl_m[0] + sl_s[0] + 4.5), xytext=(0.15, 79),
                arrowprops={"arrowstyle": "->", "color": "#047857", "lw": 1.2},
                fontsize=8.5, fontweight="bold", color="#047857", ha="center")
    ax.annotate("Zero-Shot RL\n+14.8pp vs SFT", xy=(1 + w, sl_m[1] + sl_s[1] + 4.5), xytext=(1.4, 87),
                arrowprops={"arrowstyle": "->", "color": "#1d4ed8", "lw": 1.2},
                fontsize=8.5, fontweight="bold", color="#1d4ed8", ha="center")
    ax.annotate("ep2 Grounding\n+4.4pp vs Single RL", xy=(8 + w, sl_m[8] + sl_s[8] + 4.5), xytext=(7.8, 55),
                arrowprops={"arrowstyle": "->", "color": "#047857", "lw": 1.2},
                fontsize=8.5, fontweight="bold", color="#047857", ha="center")

    for b, v, sd in zip(bars_sl, sl_m, sl_s):
        ax.text(b.get_x() + b.get_width() / 2, v + sd + 1.2, f"{v:.1f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#065f46")

    fig.tight_layout()
    _save(fig, "fig2_eval328_domain_specialization")


def make_fig3_slora_systems_telemetry(rep: dict[str, Any]) -> None:
    sys_s = rep["slora_systems_summary"]
    mb = sys_s["latency_and_throughput"]["matched_inflight_b_tpot_p50_ms"]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.5, 4.5))

    # Panel A: Matched-Batch-Size TPOT across k=1..4 active adapters
    b_vals = [2, 3, 4, 6, 8, 10]
    k_styles = {
        "k=1": ("#2563eb", "o", "k=1 (Homogeneous LoRA)"),
        "k=2": ("#059669", "s", "k=2 Distinct LoRAs"),
        "k=3": ("#d97706", "^", "k=3 Distinct LoRAs"),
        "k=4": ("#dc2626", "D", "k=4 All LoRAs Active"),
    }
    for k_key, (col, mk, lbl) in k_styles.items():
        xs, ys = [], []
        for b in b_vals:
            b_dict = mb.get(f"B={b}", {})
            if k_key in b_dict:
                xs.append(b)
                ys.append(b_dict[k_key]["p50_ms"])
        if xs:
            ax1.plot(xs, ys, marker=mk, color=col, linewidth=2.0, markersize=6, label=lbl)

    ax1.set_xlabel("Concurrent In-Flight Batch Size (B)")
    ax1.set_ylabel("Median Decode Latency TPOT p50 (ms/token)")
    ax1.set_title("(a) Multi-LoRA Kernel Overhead (55K Turns)")
    ax1.set_ylim(10, 38)
    ax1.legend(loc="upper left", fontsize=8.2, framealpha=0.92)

    # Panel B: Sticky-Replica Shared-ViT Turn-0 Expert TTFT
    rt = sys_s["turn0_routing_and_cache_reuse"]
    cold_p50 = rt["turn0_expert_ttft_cold_ms"]["p50"]
    warm_p50 = rt["turn0_expert_ttft_warm_vit_ms"]["p50"]
    cold_mean = rt["turn0_expert_ttft_cold_ms"]["mean"]
    warm_mean = rt["turn0_expert_ttft_warm_vit_ms"]["mean"]

    x2 = np.arange(2)
    w2 = 0.34
    b_p50 = ax2.bar(x2 - w2 / 2, [cold_p50, warm_p50], w2, label="Median (p50)", color=["#94a3b8", "#059669"], edgecolor="#1e293b")
    b_mn = ax2.bar(x2 + w2 / 2, [cold_mean, warm_mean], w2, label="Mean", color=["#cbd5e1", "#6ee7b7"], edgecolor="#1e293b", hatch="//")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(["Cold Turn-0\n(Unrouted Arms 1&2)", "Sticky Shared-ViT\n(Arm 3 S-LoRA)"], fontsize=9.0)
    ax2.set_ylabel("Turn-0 Expert Prefill TTFT (ms)")
    ax2.set_ylim(0, 770)
    ax2.set_title("(b) Shared-ViT Cache Speedup (-30.9% p50)")
    ax2.legend(loc="upper left", fontsize=8.4)
    for b in list(b_p50) + list(b_mn):
        h = b.get_height()
        ax2.text(b.get_x() + b.get_width() / 2, h + 14, f"{h:.0f}ms", ha="center", va="bottom", fontsize=8.3, fontweight="bold")
    ax2.text(1.0, 695, f"Amortized Turn-0 Router Cost:\np50 = {rt['episode_amortized_routing_overhead_pct']['p50']:.2f}% of episode time",
             ha="center", va="top", fontsize=8.1, bbox={"boxstyle": "round,pad=0.35", "facecolor": "#ecfdf5", "edgecolor": "#059669"})

    # Panel C: 40 GB A100 HBM Memory Efficiency
    cats = ["4x Separate 4B\nMerged Models", "G1 Shared-Base\n4-LoRA S-LoRA"]
    base_gib = np.array([34.40, 8.60])
    lora_gib = np.array([0.00, 1.42])
    kv_gib = np.array([22.46, 22.46])  # 48-seq 32K KV pool + runtime workspace = 32.48 GiB total on 40GB A100

    x3 = np.arange(2)
    ax3.bar(x3, base_gib, 0.5, label="Base Model Weights (BF16)", color="#3b82f6", edgecolor="#1e293b")
    ax3.bar(x3, lora_gib, 0.5, bottom=base_gib, label="4x r=64 LoRA Adapters (1.42 GiB)", color="#f59e0b", edgecolor="#1e293b")
    ax3.bar(x3, kv_gib, 0.5, bottom=base_gib + lora_gib, label="48-Session 32K KV Cache + Runtime", color="#10b981", edgecolor="#1e293b", alpha=0.85)
    ax3.axhline(40.0, color="#dc2626", linestyle="--", linewidth=1.5, label="Single A100-40GB HBM Limit (40 GiB)")
    ax3.set_xticks(x3)
    ax3.set_xticklabels(cats, fontsize=9.0)
    ax3.set_ylabel("GPU HBM Footprint (GiB)")
    ax3.set_ylim(0, 64)
    ax3.set_title("(c) 3.43x Weight Compression (40GB A100 Fit)")
    ax3.legend(loc="upper right", fontsize=7.7, framealpha=0.94)
    ax3.text(0, 58.0, "56.9 GiB\n(OOM!)", ha="center", va="bottom", fontsize=8.6, fontweight="bold", color="#dc2626")
    ax3.text(1, 33.4, "32.5 GiB\n(Fits 1x 40GB!)", ha="center", va="bottom", fontsize=8.6, fontweight="bold", color="#047857")

    fig.tight_layout()
    _save(fig, "fig3_slora_systems_telemetry")


def make_fig4_router10_confusion_matrix(rep: dict[str, Any]) -> None:
    rq = rep["slora_systems_summary"]["live_eval328_routing_quality"]
    cm_dict = rq["domain10_confusion_matrix"]
    order = sorted(DOMAINS_10)
    short = {
        "chrome": "chrome",
        "gimp": "gimp",
        "libreoffice_calc": "calc",
        "libreoffice_impress": "impress",
        "libreoffice_writer": "writer",
        "multi_apps": "multi_apps",
        "os": "os",
        "thunderbird": "tbird",
        "vlc": "vlc",
        "vs_code": "vs_code",
    }

    mat_counts = np.zeros((10, 10), dtype=int)
    for i, t_dom in enumerate(order):
        for j, p_dom in enumerate(order):
            mat_counts[i, j] = int(cm_dict.get(t_dom, {}).get(p_dom, 0))
    row_sums = np.maximum(1, mat_counts.sum(axis=1, keepdims=True))
    mat_pct = 100.0 * mat_counts / row_sums

    fig, ax = plt.subplots(figsize=(7.6, 6.4))
    im = ax.imshow(mat_pct, cmap="Blues", vmin=0, vmax=100)
    ax.grid(False)
    ax.set_xticks(np.arange(10))
    ax.set_yticks(np.arange(10))
    ax.set_xticklabels([short[d] for d in order], rotation=35, ha="right", fontsize=9.0)
    ax.set_yticklabels([short[d] for d in order], fontsize=9.0)
    ax.set_xlabel("Predicted Turn-0 Domain (router10_lora)")
    ax.set_ylabel("Ground-Truth OSWorld Benchmark Domain")
    ax.set_title(
        f"Live Zero-Leakage Turn-0 Routing Confusion Matrix (n = {rq['matched_official_episodes']} Episodes)\n"
        f"10-App Acc = {rq['domain10_accuracy_pct']}% | 3-Expert Dispatch Acc = {rq['expert3_dispatch_accuracy_pct']}% | Regret = {rq['oracle_vs_live_regret']['routing_regret_pp']['mean']}pp",
        fontsize=10.2,
    )

    for i in range(10):
        for j in range(10):
            c = mat_counts[i, j]
            if c > 0:
                txt_col = "white" if mat_pct[i, j] > 55 else "#0f172a"
                ax.text(j, i, str(c), ha="center", va="center", fontsize=8.5, fontweight="bold", color=txt_col)

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Row Recall (%)", fontsize=9.5)
    fig.tight_layout()
    _save(fig, "fig4_router10_confusion_matrix")


def extract_qualitative_case_studies() -> dict[str, Any]:
    """Extract 3 real paired task trajectories across ep2, lo_rl_step_12, and Live S-LoRA from Pass 2."""
    splits = json.loads((REPO_ROOT / "configs/eval/osworld-stage3-splits.json").read_text())
    instr_map = {
        r["task_id"]: r["instruction"]
        for k in ("eval64", "test100", "rl_train164")
        for r in splits[k]
    }

    def load_pass_arm_tasks(pass_tag: str, arm: str) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for s_idx in range(6):
            ws = STAGE6_OUT / "slices" / f"{pass_tag}_slice{s_idx}" / arm / "wave-summary.json"
            if not ws.is_file():
                continue
            for r in json.loads(ws.read_text()).get("per_task", []):
                r["slice_idx"] = s_idx
                out[r["task_id"]] = r
        return out

    def extract_episode_detail(slice_idx: int, pass_tag: str, arm: str, task_id: str) -> dict[str, Any]:
        tar_p = STAGE6_OUT / "slices" / f"{pass_tag}_slice{slice_idx}" / arm / "traces-text.tar.gz"
        turns_by_idx: dict[int, str] = {}
        summary_obj: dict[str, Any] = {}
        with tarfile.open(tar_p, "r:gz") as tf:
            for m in tf.getmembers():
                if not m.isfile() or f"/{task_id}/" not in m.name:
                    continue
                fobj = tf.extractfile(m)
                if fobj is None:
                    continue
                raw = fobj.read().decode("utf-8", errors="replace")
                if m.name.endswith("/summary.json"):
                    try:
                        summary_obj = json.loads(raw)
                    except Exception:
                        pass
                elif m.name.endswith("/02_response.txt") and "/turn_" in m.name:
                    t_str = m.name.rsplit("/turn_", 1)[1].split("/", 1)[0]
                    if t_str.isdigit():
                        turns_by_idx[int(t_str)] = raw.strip()
        ordered_turns = [turns_by_idx[k] for k in sorted(turns_by_idx)]
        return {
            "n_turns": len(ordered_turns),
            "episode_return": summary_obj.get("episode_return"),
            "terminated": summary_obj.get("terminated"),
            "truncated": summary_obj.get("truncated"),
            "first_turn_response": ordered_turns[0][:420] if ordered_turns else "",
            "final_turn_response": ordered_turns[-1][:420] if ordered_turns else "",
        }

    p2_ep2 = load_pass_arm_tasks("pass2_seed43", "arm1_ep2")
    p2_s12 = load_pass_arm_tasks("pass2_seed43", "arm2_lo_s12")
    p2_sl = load_pass_arm_tasks("pass2_seed43", "arm3_slora")

    # 1. Persistence win: ep2=0, lo_s12=1, slora=1 (prefer vs_code, os, or multi_apps)
    persistence_tid = next(
        tid for tid in sorted(p2_ep2)
        if p2_ep2[tid]["domain"] in ("vs_code", "os", "multi_apps")
        and p2_ep2[tid]["solved"] == 0 and p2_s12[tid]["solved"] == 1 and p2_sl[tid]["solved"] == 1
    )
    # 2. MOPD Writer win: ep2=0, lo_s12=0, slora=1 on libreoffice_writer
    writer_tid = next(
        tid for tid in sorted(p2_ep2)
        if p2_ep2[tid]["domain"] == "libreoffice_writer"
        and p2_ep2[tid]["solved"] == 0 and p2_s12[tid]["solved"] == 0 and p2_sl[tid]["solved"] == 1
    )
    # 3. Grounding protection win: lo_s12=0, ep2=1, slora=1 on libreoffice_calc
    calc_tid = next(
        tid for tid in sorted(p2_ep2)
        if p2_ep2[tid]["domain"] == "libreoffice_calc"
        and p2_s12[tid]["solved"] == 0 and p2_ep2[tid]["solved"] == 1 and p2_sl[tid]["solved"] == 1
    )

    cases = {}
    for label, tid in (
        ("case1_rl_persistence_transfer", persistence_tid),
        ("case2_mopd_writer_specialist", writer_tid),
        ("case3_slora_calc_grounding_protection", calc_tid),
    ):
        s_idx = p2_ep2[tid]["slice_idx"]
        cases[label] = {
            "task_id": tid,
            "domain": p2_ep2[tid]["domain"],
            "instruction": instr_map.get(tid, ""),
            "slice_idx": s_idx,
            "arm1_ep2": extract_episode_detail(s_idx, "pass2_seed43", "arm1_ep2", tid),
            "arm2_lo_s12": extract_episode_detail(s_idx, "pass2_seed43", "arm2_lo_s12", tid),
            "arm3_slora": extract_episode_detail(s_idx, "pass2_seed43", "arm3_slora", tid),
        }

    out_p = PAPER_DIR / "qualitative_case_studies.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(cases, indent=2) + "\n", encoding="utf-8")
    return cases


def main() -> None:
    _setup_style()
    rep = json.loads((STAGE6_OUT / "eval328-concurrent-3arm-summary.json").read_text())
    make_fig1_capability_progression(rep)
    make_fig2_domain_specialization(rep)
    make_fig3_slora_systems_telemetry(rep)
    make_fig4_router10_confusion_matrix(rep)
    cases = extract_qualitative_case_studies()
    print("Generated 4 figures (PNG+PDF) in:", FIG_DIR)
    for k, v in cases.items():
        print(f"  {k}: {v['task_id']} ({v['domain']}) -> instruction={v['instruction'][:90]!r}")


if __name__ == "__main__":
    main()
