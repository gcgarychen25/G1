#!/usr/bin/env python3
"""Comprehensive Stage 6 Capability + S-LoRA Systems Telemetry Analyzer.

Aggregates:
  1. Capability across all 3 arms (`arm1_ep2`, `arm2_lo_s12`, `arm3_slora`) x `K` passes (`328` tasks/pass):
     - `mean ± std` `pass@1` and `MER` (matching CUA-Lite's `3x eval328` protocol)
     - `pass@K` union across passes
     - Exact 10-domain breakdown + paired deltas (`RL - SFT`, `S-LoRA - RL`, `S-LoRA - SFT`)
  2. S-LoRA Systems Infrastructure Telemetry:
     - `TTFT` (`p50/p95/p99` ms), `TPOT` (`p50/p95/p99` ms/tok), and `decode_tok/s`:
       * Controlled `k=1` homogeneous single-LoRA baseline (`baseline_1lora`) vs
       * Live `4`-LoRA multi-tenant co-serving (`concurrent_3arm`), stratified by `k ∈ {1,2,3,4}`
         co-executing distinct adapters per batch
     - GPU HBM & utilization telemetry (`nvidia-smi` `gpu-telemetry-*.csv` & `gpu-postload-hbm-*.csv`)
     - Turn-0 `router10` latency (`p50/p95` ms), episode-amortized overhead `%`, sticky-replica hit rate,
       and shared-ViT Turn-0 expert `TTFT` speedup
     - Live zero-leakage `328`-task 10-domain routing accuracy, 3-expert dispatch accuracy, & regret.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import statistics
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))

from scripts.nersc.train_stage6_router10_lora import DOMAIN_TO_EXPERT, DOMAINS_10

ARMS = ("arm1_ep2", "arm2_lo_s12", "arm3_slora")


def _pct(vals: list[float], q: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))
    return round(float(s[idx]), 2)


def _dist_stats(vals: list[float]) -> dict[str, Any]:
    if not vals:
        return {"n": 0, "mean": 0.0, "p50": 0.0, "p95": 0.0, "p99": 0.0}
    return {
        "n": len(vals),
        "mean": round(statistics.mean(vals), 2),
        "p50": _pct(vals, 0.50),
        "p95": _pct(vals, 0.95),
        "p99": _pct(vals, 0.99),
    }


def _mean_std(vals: list[float]) -> dict[str, float]:
    if not vals:
        return {"mean": 0.0, "std": 0.0, "n": 0}
    m = statistics.mean(vals)
    sd = statistics.stdev(vals) if len(vals) >= 2 else 0.0
    return {"mean": round(m, 2), "std": round(sd, 2), "n": len(vals)}


def merge_slice_summaries_for_arm_pass(slice_Files: list[Path]) -> dict[str, Any]:
    """Merge the 6 disjoint slice `wave-summary.json` files of 1 arm-pass into 1 exact 328-task summary."""
    by_task: dict[str, dict[str, Any]] = {}
    parse_err_num = 0.0
    valid_tot_for_canaries = 0
    premature_num = 0.0
    failed_tot = 0

    for p in slice_Files:
        if not p.is_file():
            continue
        d = json.loads(p.read_text())
        for row in d.get("per_task", []):
            by_task[row["task_id"]] = row
        nv = int(d.get("n_rollouts_valid") or 0)
        ns = sum(int(r.get("solved") or 0) for r in d.get("per_task", []))
        nf = max(0, nv - ns)
        can = d.get("behavioral_canaries") or {}
        parse_err_num += nv * float(can.get("parse_error_rate_pct") or 0.0) / 100.0
        valid_tot_for_canaries += nv
        premature_num += nf * float(can.get("premature_done_pct_of_failed") or 0.0) / 100.0
        failed_tot += nf

    valid_tasks = [r for r in by_task.values() if int(r.get("valid") or 0) >= 1]
    n_valid = len(valid_tasks)
    n_solved = sum(1 if int(r.get("solved") or 0) >= 1 else 0 for r in valid_tasks)
    returns = [float(r["mean_return"]) for r in valid_tasks if r.get("mean_return") is not None]

    per_dom: dict[str, dict[str, Any]] = {}
    for dom in DOMAINS_10:
        d_rows = [r for r in valid_tasks if r.get("domain") == dom]
        d_sol = sum(1 if int(r.get("solved") or 0) >= 1 else 0 for r in d_rows)
        d_ret = [float(r["mean_return"]) for r in d_rows if r.get("mean_return") is not None]
        per_dom[dom] = {
            "valid": len(d_rows),
            "solved": d_sol,
            "pass_at_1_pct": round(100.0 * d_sol / len(d_rows), 2) if d_rows else 0.0,
            "mer_pct": round(100.0 * statistics.mean(d_ret), 2) if d_ret else 0.0,
        }

    return {
        "tasks_total_seen": len(by_task),
        "tasks_valid": n_valid,
        "tasks_solved": n_solved,
        "pass_at_1_pct": round(100.0 * n_solved / n_valid, 2) if n_valid else 0.0,
        "mer_pct": round(100.0 * statistics.mean(returns), 2) if returns else 0.0,
        "approx_parse_err_rollout_pct": round(100.0 * parse_err_num / valid_tot_for_canaries, 2) if valid_tot_for_canaries else 0.0,
        "premature_done_pct_of_failed": round(100.0 * premature_num / failed_tot, 2) if failed_tot else 0.0,
        "per_domain": per_dom,
        "per_task": {k: by_task[k] for k in sorted(by_task)},
    }


def analyze_capability(run_dir: Path, seeds: list[int], n_slices: int = 6) -> dict[str, Any]:
    slices_root = run_dir / "slices"
    per_arm_passes: dict[str, list[dict[str, Any]]] = {a: [] for a in ARMS}
    per_pass_detail: dict[str, Any] = {}

    for p_idx, seed in enumerate(seeds, start=1):
        ptag = f"pass{p_idx}_seed{seed}"
        pass_entry: dict[str, Any] = {}
        complete_arms = 0
        for arm in ARMS:
            sfiles = [
                slices_root / f"{ptag}_slice{s_idx}" / arm / "wave-summary.json"
                for s_idx in range(n_slices)
            ]
            existing = [f for f in sfiles if f.is_file()]
            if not existing:
                continue
            merged = merge_slice_summaries_for_arm_pass(existing)
            merged["slices_done"] = len(existing)
            merged["slices_expected"] = n_slices
            pass_entry[arm] = {k: v for k, v in merged.items() if k != "per_task"}
            if len(existing) == n_slices and merged["tasks_valid"] >= 300:
                per_arm_passes[arm].append(merged)
                complete_arms += 1
        if pass_entry:
            pass_entry["all_3_arms_complete"] = complete_arms == len(ARMS)
            per_pass_detail[ptag] = pass_entry

    arm_aggregates: dict[str, Any] = {}
    for arm in ARMS:
        plist = per_arm_passes[arm]
        if not plist:
            continue
        p1_vals = [x["pass_at_1_pct"] for x in plist]
        mer_vals = [x["mer_pct"] for x in plist]
        # Union pass@K across completed passes
        all_tids = set().union(*(set(x["per_task"].keys()) for x in plist))
        union_solved = sum(
            1 for tid in all_tids
            if any(int((x["per_task"].get(tid) or {}).get("solved") or 0) >= 1 for x in plist)
        )
        dom_agg: dict[str, Any] = {}
        for dom in DOMAINS_10:
            dp1 = [x["per_domain"][dom]["pass_at_1_pct"] for x in plist]
            dmer = [x["per_domain"][dom]["mer_pct"] for x in plist]
            dom_agg[dom] = {
                "n_tasks": plist[0]["per_domain"][dom]["valid"],
                "pass_at_1": _mean_std(dp1),
                "mer": _mean_std(dmer),
            }
        arm_aggregates[arm] = {
            "completed_passes": len(plist),
            "pass_at_1": _mean_std(p1_vals),
            "mer": _mean_std(mer_vals),
            "pass_at_k_union_solved": union_solved,
            "pass_at_k_union_pct": round(100.0 * union_solved / len(all_tids), 2) if all_tids else 0.0,
            "per_pass_pass_at_1": p1_vals,
            "per_pass_mer": mer_vals,
            "per_domain": dom_agg,
        }

    # Paired pass-by-pass deltas
    paired_deltas: dict[str, Any] = {}
    n_common = min((len(per_arm_passes[a]) for a in ARMS), default=0)
    if n_common >= 1:
        d_rl_sft = [
            round(per_arm_passes["arm2_lo_s12"][i]["pass_at_1_pct"] - per_arm_passes["arm1_ep2"][i]["pass_at_1_pct"], 2)
            for i in range(n_common)
        ]
        d_slora_rl = [
            round(per_arm_passes["arm3_slora"][i]["pass_at_1_pct"] - per_arm_passes["arm2_lo_s12"][i]["pass_at_1_pct"], 2)
            for i in range(n_common)
        ]
        d_slora_sft = [
            round(per_arm_passes["arm3_slora"][i]["pass_at_1_pct"] - per_arm_passes["arm1_ep2"][i]["pass_at_1_pct"], 2)
            for i in range(n_common)
        ]
        paired_deltas = {
            "n_paired_passes": n_common,
            "arm2_lo_s12_minus_arm1_ep2_pp": _mean_std(d_rl_sft),
            "arm3_slora_minus_arm2_lo_s12_pp": _mean_std(d_slora_rl),
            "arm3_slora_minus_arm1_ep2_pp": _mean_std(d_slora_sft),
        }

    return {
        "arm_aggregates": arm_aggregates,
        "paired_deltas": paired_deltas,
        "per_pass_detail": per_pass_detail,
        "_raw_passes": per_arm_passes,
    }


def analyze_slora_systems(
    telemetry_dir: Path,
    splits_json: Path,
    raw_arm_passes: dict[str, list[dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    # Build instruction_sha16 -> ground-truth (task_id, domain) map from official 328 tasks
    gt_by_isha: dict[str, dict[str, str]] = {}
    if splits_json.is_file():
        sp = json.loads(splits_json.read_text())
        for k in ("eval64", "test100", "rl_train164"):
            for item in sp.get(k, []):
                ins = (item.get("instruction") or "").strip()
                if ins:
                    h16 = hashlib.sha256(ins.encode("utf-8")).hexdigest()[:16]
                    gt_by_isha[h16] = {
                        "task_id": item.get("task_id") or item.get("osworld_id", ""),
                        "domain": item.get("domain", "unknown"),
                    }

    # 1. Parse dp-requests.jsonl (end-to-end + replica affinity + Turn-0 warm-ViT TTFT + episode amortization)
    dp_req_path = telemetry_dir / "dp-requests.jsonl"
    baseline_1lora_ttft, baseline_1lora_tpot, baseline_1lora_tps = [], [], []
    conc_ttft, conc_tpot, conc_tps = [], [], []
    by_k_tpot: dict[int, list[float]] = defaultdict(list)
    by_k_ttft: dict[int, list[float]] = defaultdict(list)
    by_b_k_tpot: dict[tuple[int, int], list[float]] = defaultdict(list)
    k_hist: Counter = Counter()
    sticky_hits = 0
    sticky_total = 0
    turn0_warm_ttft: list[float] = []
    turn0_cold_ttft: list[float] = []
    seen_cold_ep: set[str] = set()
    ep_turn_ms_sum: dict[str, float] = defaultdict(float)
    ep_router_ms: dict[str, float] = {}

    if dp_req_path.is_file():
        with dp_req_path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                if r.get("status") != 200 or r.get("wave_tag") == "smoke":
                    continue
                arm = r.get("arm", "")
                ttft = r.get("ttft_ms")
                tpot = r.get("tpot_ms")
                tps = r.get("decode_tok_per_s")
                k_ad = int(r.get("peak_distinct_adapters") or 1)

                if arm == "baseline_1lora":
                    if ttft is not None:
                        baseline_1lora_ttft.append(float(ttft))
                    if tpot:
                        baseline_1lora_tpot.append(float(tpot))
                    if tps:
                        baseline_1lora_tps.append(float(tps))
                    continue

                sticky_total += 1
                if r.get("sticky_hit"):
                    sticky_hits += 1
                k_hist[k_ad] += 1
                if ttft is not None:
                    conc_ttft.append(float(ttft))
                    by_k_ttft[k_ad].append(float(ttft))
                if tpot:
                    conc_tpot.append(float(tpot))
                    by_k_tpot[k_ad].append(float(tpot))
                    b_inf = int(r.get("peak_inflight_reqs") or 1)
                    by_b_k_tpot[(b_inf, k_ad)].append(float(tpot))
                if tps:
                    conc_tps.append(float(tps))

                ep_key = str(r.get("episode_key") or "")
                if arm == "arm3_slora":
                    ep_turn_ms_sum[ep_key] += float(r.get("total_turn_ms") or 0.0)
                    if r.get("was_turn0_routed"):
                        ep_router_ms[ep_key] = float(r.get("router_e2e_ms") or 0.0)
                        if ttft is not None:
                            turn0_warm_ttft.append(float(ttft))
                elif arm in ("arm1_ep2", "arm2_lo_s12") and ep_key not in seen_cold_ep:
                    seen_cold_ep.add(ep_key)
                    if ttft is not None:
                        turn0_cold_ttft.append(float(ttft))

    amort_pcts = [
        100.0 * r_ms / ep_turn_ms_sum[ek]
        for ek, r_ms in ep_router_ms.items()
        if ep_turn_ms_sum.get(ek, 0.0) > 0
    ]

    # 2. Parse routing-decisions.jsonl (live zero-leakage routing accuracy on 328 unseen tasks)
    rt_path = telemetry_dir / "routing-decisions.jsonl"
    router_lat_ms: list[float] = []
    dom_conf: dict[str, Counter] = {d: Counter() for d in DOMAINS_10}
    exp_ok = 0
    dom_ok = 0
    matched_routes = 0
    expert_dist: Counter = Counter()

    if rt_path.is_file():
        seen_pass_task: set[tuple[str, str]] = set()
        with rt_path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                wtag = str(r.get("wave_tag") or "")
                if wtag == "smoke":
                    continue
                pass_prefix = wtag.split("_pair")[0] if "_pair" in wtag else wtag
                isha = str(r.get("instruction_sha16") or "")
                dedup_key = (pass_prefix, isha)
                if dedup_key in seen_pass_task:
                    continue
                seen_pass_task.add(dedup_key)
                router_lat_ms.append(float(r.get("router_e2e_ms") or 0.0))
                pred_dom = r.get("predicted_domain", "os")
                chosen_exp = r.get("chosen_adapter", "")
                expert_dist[chosen_exp] += 1
                gt = gt_by_isha.get(isha)
                if gt and gt["domain"] in DOMAINS_10:
                    matched_routes += 1
                    true_dom = gt["domain"]
                    true_exp = DOMAIN_TO_EXPERT[true_dom]
                    dom_conf[true_dom][pred_dom] += 1
                    if pred_dom == true_dom:
                        dom_ok += 1
                    if chosen_exp == true_exp:
                        exp_ok += 1

    # 3. Parse GPU HBM & utilization CSVs
    postload_mib: list[float] = []
    for p in sorted(telemetry_dir.glob("gpu-postload-hbm-*.csv")):
        with p.open("r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                val = str(next((v for k, v in row.items() if "used" in k), "0")).replace("MiB", "").strip()
                try:
                    postload_mib.append(float(val))
                except ValueError:
                    pass

    gpu_util_samples: list[float] = []
    hbm_used_samples: list[float] = []
    power_w_samples: list[float] = []
    for p in sorted(telemetry_dir.glob("gpu-telemetry-*.csv")):
        with p.open("r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                try:
                    u = float(str(row.get("utilization.gpu [%]", "0")).strip())
                    m = float(str(row.get("memory.used [MiB]", "0")).strip())
                    pw = float(str(row.get("power.draw [W]", "0")).strip())
                    gpu_util_samples.append(u)
                    hbm_used_samples.append(m)
                    if pw > 0:
                        power_w_samples.append(pw)
                except ValueError:
                    pass

    # Weight memory analytical + empirical summary (Qwen3.5-4B BF16 = 8.60 GiB + 4 x 0.355 GiB LoRAs = 10.02 GiB vs 4 x 8.60 = 34.40 GiB)
    shared_weights_gib = round(8.60 + 4 * 0.3555, 2)
    separate_4models_weights_gib = round(4 * 8.60, 2)

    # 4. Oracle-routed upper bound comparison if raw_arm_passes provided
    oracle_vs_live: dict[str, Any] = {}
    if raw_arm_passes and min((len(raw_arm_passes[a]) for a in ARMS), default=0) >= 1:
        n_c = min(len(raw_arm_passes[a]) for a in ARMS)
        oracle_p1s = []
        live_p1s = []
        for i in range(n_c):
            p_ep2 = raw_arm_passes["arm1_ep2"][i]["per_task"]
            p_s12 = raw_arm_passes["arm2_lo_s12"][i]["per_task"]
            p_slora = raw_arm_passes["arm3_slora"][i]["per_task"]
            common_tids = sorted(set(p_ep2) & set(p_s12) & set(p_slora))
            if not common_tids:
                continue
            orc_sol = 0
            for tid in common_tids:
                dom = p_ep2[tid]["domain"]
                exp = DOMAIN_TO_EXPERT.get(dom, "lo_rl_step_12")
                if exp == "ep2":
                    orc_sol += int(p_ep2[tid]["solved"] >= 1)
                elif exp == "lo_rl_step_12":
                    orc_sol += int(p_s12[tid]["solved"] >= 1)
                else:
                    orc_sol += int(p_slora[tid]["solved"] >= 1)
            oracle_p1s.append(round(100.0 * orc_sol / len(common_tids), 2))
            live_p1s.append(raw_arm_passes["arm3_slora"][i]["pass_at_1_pct"])
        if oracle_p1s:
            regrets = [round(o - l, 2) for o, l in zip(oracle_p1s, live_p1s)]
            oracle_vs_live = {
                "oracle_domain_routed_pass_at_1": _mean_std(oracle_p1s),
                "live_turn0_routed_pass_at_1": _mean_std(live_p1s),
                "routing_regret_pp": _mean_std(regrets),
            }

    tpot_delta_pct = (
        round(100.0 * (statistics.mean(conc_tpot) - statistics.mean(baseline_1lora_tpot)) / statistics.mean(baseline_1lora_tpot), 2)
        if conc_tpot and baseline_1lora_tpot else None
    )

    return {
        "latency_and_throughput": {
            "baseline_1lora_homogeneous": {
                "ttft_ms": _dist_stats(baseline_1lora_ttft),
                "tpot_ms": _dist_stats(baseline_1lora_tpot),
                "decode_tok_per_s": _dist_stats(baseline_1lora_tps),
            },
            "concurrent_4lora_slora": {
                "ttft_ms": _dist_stats(conc_ttft),
                "tpot_ms": _dist_stats(conc_tpot),
                "decode_tok_per_s": _dist_stats(conc_tps),
                "tpot_overhead_vs_1lora_pct": tpot_delta_pct,
            },
            "by_concurrent_distinct_adapters_k": {
                str(k): {
                    "turns": k_hist[k],
                    "share_pct": round(100.0 * k_hist[k] / max(1, sum(k_hist.values())), 2),
                    "ttft_ms": _dist_stats(by_k_ttft[k]),
                    "tpot_ms": _dist_stats(by_k_tpot[k]),
                }
                for k in sorted(k_hist)
            },
            "matched_inflight_b_tpot_p50_ms": {
                f"B={b}": {
                    f"k={k}": {"p50_ms": _pct(by_b_k_tpot[(b, k)], 0.50), "n": len(by_b_k_tpot[(b, k)])}
                    for k in (1, 2, 3, 4)
                    if len(by_b_k_tpot.get((b, k), [])) >= 15
                }
                for b in (2, 3, 4, 6, 8, 10, 12)
                if any(len(by_b_k_tpot.get((b, k), [])) >= 15 for k in (1, 2, 3, 4))
            },
        },
        "vram_and_gpu_efficiency": {
            "shared_base_plus_4_loras_weights_gib": shared_weights_gib,
            "naive_4_separate_4b_models_weights_gib": separate_4models_weights_gib,
            "weight_vram_compression_factor": round(separate_4models_weights_gib / shared_weights_gib, 2),
            "postload_total_hbm_allocated_mib_per_gpu": [round(x, 1) for x in postload_mib],
            "live_gpu_utilization_pct": _dist_stats(gpu_util_samples),
            "live_hbm_used_mib": _dist_stats(hbm_used_samples),
            "live_power_watts": _dist_stats(power_w_samples),
        },
        "turn0_routing_and_cache_reuse": {
            "router10_e2e_ms": _dist_stats(router_lat_ms),
            "episode_amortized_routing_overhead_pct": _dist_stats(amort_pcts),
            "sticky_replica_affinity_hit_rate_pct": round(100.0 * sticky_hits / max(1, sticky_total), 2),
            "turn0_expert_ttft_warm_vit_ms": _dist_stats(turn0_warm_ttft),
            "turn0_expert_ttft_cold_ms": _dist_stats(turn0_cold_ttft),
            "dispatched_expert_counts": dict(sorted(expert_dist.items())),
        },
        "live_eval328_routing_quality": {
            "matched_official_episodes": matched_routes,
            "domain10_accuracy_pct": round(100.0 * dom_ok / max(1, matched_routes), 2),
            "expert3_dispatch_accuracy_pct": round(100.0 * exp_ok / max(1, matched_routes), 2),
            "oracle_vs_live_regret": oracle_vs_live,
            "domain10_confusion_matrix": {
                t: {p: dom_conf[t][p] for p in DOMAINS_10 if dom_conf[t][p] > 0}
                for t in DOMAINS_10
            },
        },
    }


def generate_stage6_report(run_dir: Path, seeds: list[int], splits_json: Path, out_file: Path) -> dict[str, Any]:
    cap = analyze_capability(run_dir, seeds=seeds)
    raw_passes = cap.pop("_raw_passes", None)
    sys_rep = analyze_slora_systems(run_dir / "telemetry", splits_json=splits_json, raw_arm_passes=raw_passes)
    out = {
        "schema_version": 1,
        "seeds": seeds,
        "cua_lite_reference": {
            "base_4b_think_pass1": 27.1,
            "base_4b_think_mer": "28.50 ± 1.22",
            "gpt55_full_ft_4b_pass1": 44.8,
            "gpt55_full_ft_4b_mer": "46.65 ± 0.11",
        },
        "capability_summary": cap,
        "slora_systems_summary": sys_rep,
    }
    out_file.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_file.with_suffix(".tmp")
    tmp.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    tmp.replace(out_file)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", required=True)
    p.add_argument("--seeds", default="42,43,44")
    p.add_argument("--splits-json", default=str(REPO_ROOT / "configs/eval/osworld-stage3-splits.json"))
    p.add_argument("--out", required=True)
    args = p.parse_args()
    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    rep = generate_stage6_report(Path(args.run_dir), seeds, Path(args.splits_json), Path(args.out))
    print(json.dumps(rep["capability_summary"].get("arm_aggregates", {}), indent=2))


if __name__ == "__main__":
    main()
