#!/usr/bin/env python3
"""Stage 2 Dual-NLL Mini-Probe: select Pareto-optimal LR from Stage 1 ep2.

Initializes every candidate from Stage 1 Champion `ep2` (`init_adapter_path`),
trains 20 optimizer steps (GBS=32, 640 trajs = 460 LibreOffice + 180 replay)
with the EXACT Stage 2 3-phase smooth domain annealing schedule
(`50/50 -> 75/25 -> 87.5/12.5`) and `15%` AdamW cold-start warmup, and evaluates
EVERY candidate on ALL THREE family-disjoint validation sets:
  1. `val_office`    (target specialization gain)
  2. `val_nontarget` (off-domain forgetting guard)
  3. `val_multiapp`  (cross-specialist retention)
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from g1.contracts import BudgetLedger, canonical_json, hash_file, load_config, write_json
from g1.training.data import ActionCollator, load_examples
from g1.training.trajectory import group_trajectories

OFFICE_DOMAINS = ["libreoffice_calc", "libreoffice_impress", "libreoffice_writer"]
SAFE8_TARGETS = [
    "down_proj", "gate_proj", "k_proj", "o_proj", "out_proj", "q_proj", "up_proj", "v_proj",
]
ANNEALING_PHASES = [
    {"end_fraction": 0.25, "target_ratio": 0.50},
    {"end_fraction": 0.75, "target_ratio": 0.75},
    {"end_fraction": 1.00, "target_ratio": 0.875},
]


def _write_subset_bundle(
    src_dir: Path,
    dst_dir: Path,
    selected_entries: list[dict],
    rows_by_tid: dict[str, list[dict]],
    src_meta: dict,
    src_sel: dict,
) -> Path:
    shutil.rmtree(dst_dir, ignore_errors=True)
    dst_dir.mkdir(parents=True, exist_ok=True)
    os.symlink((src_dir / "images").resolve(), dst_dir / "images")

    train_path = dst_dir / "train.jsonl"
    sample_count = supervised_tokens = prompt_tokens = 0
    with train_path.open("w", encoding="utf-8") as f:
        for entry in selected_entries:
            for row in rows_by_tid[entry["trajectory_id"]]:
                f.write(canonical_json(row) + "\n")
                sample_count += 1
                supervised_tokens += row["supervised_tokens"]
                prompt_tokens += row["prompt_tokens"]

    sel_out = dict(src_sel)
    sel_out["requested_trajectories"] = len(selected_entries)
    sel_out["selected_trajectories"] = len(selected_entries)
    sel_out["selected"] = selected_entries
    sel_path = dst_dir / "selected-trajectories.json"
    write_json(sel_path, sel_out)
    sel_hash = hash_file(sel_path)

    meta_out = dict(src_meta)
    meta_out["data_manifest_hash"] = sel_hash
    meta_out["selected_manifest_hash"] = sel_hash
    meta_out["selected_manifest_path"] = sel_path.name
    meta_out["export_hash"] = hash_file(train_path)
    meta_out["sample_count"] = sample_count
    meta_out["trajectory_count"] = len(selected_entries)
    meta_out["selected_trajectory_ids"] = [e["trajectory_id"] for e in selected_entries]
    meta_out["supervised_tokens"] = supervised_tokens
    meta_out["prompt_tokens"] = prompt_tokens
    write_json(dst_dir / "train.jsonl.manifest.json", meta_out)
    return dst_dir


def build_probe_train_subset(office_bundle: Path, work_dir: Path, seed: int = 2026) -> Path:
    """Build exact 640-traj (460 office + 180 replay) subset for a 20-step 3-phase probe."""
    meta = load_config(office_bundle / "train.jsonl.manifest.json")
    sel = load_config(office_bundle / meta["selected_manifest_path"])
    entries = sel["selected"]
    rows = load_examples(office_bundle / "train.jsonl")
    rows_by_tid: dict[str, list[dict]] = {}
    for r in rows:
        rows_by_tid.setdefault(r["trajectory_id"], []).append(r)

    target_set = set(OFFICE_DOMAINS)
    t_entries = [e for e in entries if e["domain"] in target_set]
    r_entries = [e for e in entries if e["domain"] not in target_set]
    rng = random.Random(seed)
    rng.shuffle(t_entries)
    rng.shuffle(r_entries)
    chosen = t_entries[:460] + r_entries[:180]
    if len(chosen) != 640:
        raise RuntimeError(f"Expected 640 probe trajectories (460+180), got {len(chosen)}")
    return _write_subset_bundle(office_bundle, work_dir / "probe-office-640", chosen, rows_by_tid, meta, sel)


def evaluate_multi_val_nll(model_path: str, adapter_dir: str | None, val_dirs: dict[str, Path]) -> dict[str, dict]:
    """Load base + optional adapter ONCE and score all named val bundles."""
    import torch
    import torch.nn.functional as F
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor

    t_load = time.monotonic()
    processor = AutoProcessor.from_pretrained(model_path, local_files_only=True, trust_remote_code=False)
    collator = ActionCollator(processor, 32768)

    device = torch.device("cuda:0")
    model = AutoModelForImageTextToText.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        local_files_only=True,
        trust_remote_code=False,
        attn_implementation="sdpa",
    ).to(device)
    if adapter_dir:
        model = PeftModel.from_pretrained(model, adapter_dir).to(device)
    model.eval()
    load_s = time.monotonic() - t_load

    out: dict[str, dict] = {}
    with torch.no_grad():
        for name, vdir in val_dirs.items():
            t0 = time.monotonic()
            rows = load_examples(vdir / "train.jsonl")
            trajs = group_trajectories(rows)
            total_nll = 0.0
            total_tokens = 0
            traj_means = []
            for traj in trajs:
                traj_nll = 0.0
                traj_toks = 0
                for row in traj["steps"]:
                    batch = collator.batch_turns([row])
                    width = row["supervised_tokens"] + 1
                    labels = batch.pop("labels")[:, -width + 1:].to(device)
                    batch = {k: v.to(device) if hasattr(v, "to") else v for k, v in batch.items()}
                    logits = model(**batch, logits_to_keep=width, use_cache=False).logits[:, :-1]
                    losses = F.cross_entropy(
                        logits.float().flatten(0, 1),
                        labels.flatten(),
                        ignore_index=-100,
                        reduction="sum",
                    )
                    n_tok = int((labels != -100).sum().item())
                    traj_nll += float(losses.item())
                    traj_toks += n_tok
                    del logits, losses, batch, labels
                total_nll += traj_nll
                total_tokens += traj_toks
                if traj_toks > 0:
                    traj_means.append(traj_nll / traj_toks)
            mean_nll = total_nll / total_tokens
            out[name] = {
                "val_token_nll": round(mean_nll, 6),
                "val_perplexity": round(math.exp(min(mean_nll, 20.0)), 4),
                "val_traj_mean_nll": round(sum(traj_means) / len(traj_means), 6),
                "val_tokens": total_tokens,
                "val_trajectories": len(trajs),
                "eval_seconds": round(time.monotonic() - t0, 2),
            }

    del model
    gc.collect()
    torch.cuda.empty_cache()
    out["_load_seconds"] = round(load_s, 2)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", required=True)
    parser.add_argument("--train-python", required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--init-adapter-path", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--cua-checkout", required=True)
    parser.add_argument("--work-dir", required=True)
    parser.add_argument("--lrs", nargs="+", type=float, default=[1e-5, 2e-5, 5e-5])
    parser.add_argument("--ngpu", type=int, default=4)
    parser.add_argument("--warmup-ratio", type=float, default=0.15)
    parser.add_argument("--baseline-json", default=None, help="Optional precomputed Step-0 ep2 baseline JSON.")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    data_root = Path(args.data_root)
    val_dirs = {
        "val_office": data_root / "val_office",
        "val_multiapp": data_root / "val_multiapp",
        "val_nontarget": data_root / "val_nontarget",
    }

    print("[Stage 2 Dual-NLL Probe] Building 640-traj (460 office + 180 replay) 20-step subset...", flush=True)
    probe_train_dir = build_probe_train_subset(data_root / "specialist_office", work_dir)

    if args.baseline_json and Path(args.baseline_json).is_file():
        print(f"[Stage 2 Dual-NLL Probe] Loading precomputed Step-0 ep2 baseline from {args.baseline_json}", flush=True)
        ep2_val = json.loads(Path(args.baseline_json).read_text())
    else:
        print("[Stage 2 Dual-NLL Probe] Scoring Step-0 Stage 1 Champion `ep2` on all 3 disjoint val sets...", flush=True)
        ep2_val = evaluate_multi_val_nll(args.model_path, args.init_adapter_path, val_dirs)
    print(f"Step-0 ep2 baseline:\n{json.dumps(ep2_val, indent=2)}", flush=True)

    policy = work_dir / "probe-policy.json"
    policy.write_text(json.dumps({"schema_version": 1, "cap_usd": 1000.0, "protected_evaluation_usd": 0.0}, indent=2) + "\n")
    ledger_path = work_dir / "probe-ledger.jsonl"
    ledger_path.write_text("")
    ledger = BudgetLedger(ledger_path, cap_usd=1000.0, protected_evaluation_usd=0.0)

    runs_dir = work_dir / "runs"
    runs_dir.mkdir(exist_ok=True)
    ga = 32 // args.ngpu
    results = []

    for lr in args.lrs:
        lr_tag = f"{lr:.0e}".replace("-", "m").replace("+", "p")
        job_id = f"s2probe-{lr_tag}"
        shutil.rmtree(runs_dir / job_id, ignore_errors=True)
        ledger.reserve(job_id=job_id, owner="W4", provider="nersc", authorization_ref="stage2-dual-nll-probe", reserved_usd=0.0)
        cfg = {
            "schema_version": 1,
            "backend": "transformers_peft",
            "mode": "real_cua_sft",
            "stage": "slora",
            "model_id": "Qwen/Qwen3.5-4B",
            "model_revision": "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a",
            "model_path": args.model_path,
            "local_files_only": True,
            "init_adapter_path": args.init_adapter_path,
            "export_path": str(probe_train_dir / "train.jsonl"),
            "export_metadata_path": str(probe_train_dir / "train.jsonl.manifest.json"),
            "output_dir": str(runs_dir),
            "run_id": job_id,
            "code_revision": None,
            "seed": 2026,
            "max_steps": -1,
            "max_length": 32768,
            "microbatch_size": 1,
            "gradient_accumulation_steps": ga,
            "trajectory_grouping": "length",
            "domain_annealing": {
                "target_domains": OFFICE_DOMAINS,
                "phases": ANNEALING_PHASES,
            },
            "learning_rate": lr,
            "save_steps": 999,
            "save_total_limit": 2,
            "max_seconds": 3000,
            "lora_rank": 64,
            "lora_alpha": 128,
            "lora_dropout": 0.0,
            "lora_target_modules": SAFE8_TARGETS,
            "attn_implementation": "sdpa",
            "require_fast_kernels": True,
            "gradient_checkpointing": True,
            "dataloader_num_workers": 4,
            "skip_reload_generation": True,
            "ledger_path": str(ledger_path),
            "budget_policy": str(policy),
            "job_id": job_id,
            "num_train_epochs": 1,
            "expected_trajectories": 640,
            "loss_objective": "mean_assistant_tokens",
            "adam_beta1": 0.9,
            "adam_beta2": 0.95,
            "weight_decay": 0.1,
            "warmup_ratio": args.warmup_ratio,
            "min_lr_ratio": 0.2,
            "generation_max_new_tokens": 256,
            "cua_checkout": args.cua_checkout,
            "cua_revision": "2af69268c0573f4c12aac391cc03125e6d5c7974",
        }
        cfg_path = work_dir / f"{job_id}.json"
        cfg_path.write_text(json.dumps(cfg, indent=2) + "\n")
        log_path = work_dir / f"{job_id}.log"

        env = os.environ.copy()
        env["PYTHONPATH"] = args.repo_root
        env["TOKENIZERS_PARALLELISM"] = "false"
        env["OMP_NUM_THREADS"] = "4"
        if args.ngpu > 1:
            cmd = [
                args.train_python, "-m", "torch.distributed.run",
                "--standalone", "--nproc_per_node", str(args.ngpu),
                str(Path(args.repo_root) / "scripts/train_sft.py"), "--config", str(cfg_path), "--execute",
            ]
        else:
            cmd = [args.train_python, str(Path(args.repo_root) / "scripts/train_sft.py"), "--config", str(cfg_path), "--execute"]

        print(f"\n=== Stage 2 Dual-NLL Probe: lr={lr} (20 steps, 3-phase annealing, warmup={args.warmup_ratio}) ===", flush=True)
        t0 = time.monotonic()
        with log_path.open("w") as lf:
            proc = subprocess.run(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
        train_wall = round(time.monotonic() - t0, 2)

        entry: dict = {"lr": lr, "exit_code": proc.returncode, "train_wall_s": train_wall}
        adapter_dir = runs_dir / job_id / "adapter"
        train_log = runs_dir / job_id / "training.jsonl"
        if proc.returncode == 0 and adapter_dir.is_dir():
            recs = [json.loads(line) for line in train_log.read_text().splitlines() if line.strip()] if train_log.is_file() else []
            losses = [r["loss"] for r in recs if r.get("loss") is not None]
            gnorms = [r["grad_norm"] for r in recs if r.get("grad_norm") is not None]
            val_metrics = evaluate_multi_val_nll(args.model_path, str(adapter_dir), val_dirs)
            d_office = round(val_metrics["val_office"]["val_token_nll"] - ep2_val["val_office"]["val_token_nll"], 6)
            d_nontarget = round(val_metrics["val_nontarget"]["val_token_nll"] - ep2_val["val_nontarget"]["val_token_nll"], 6)
            d_multiapp = round(val_metrics["val_multiapp"]["val_token_nll"] - ep2_val["val_multiapp"]["val_token_nll"], 6)
            pareto = round(d_office + 0.5 * max(0.0, d_nontarget), 6)
            entry.update({
                "status": "PASS",
                "steps_completed": len(recs),
                "train_loss_first": round(losses[0], 6) if losses else None,
                "train_loss_last": round(losses[-1], 6) if losses else None,
                "grad_norm_max": round(max(gnorms), 4) if gnorms else None,
                "grad_norm_mean": round(sum(gnorms) / len(gnorms), 4) if gnorms else None,
                "val": val_metrics,
                "delta_val_office": d_office,
                "delta_val_nontarget": d_nontarget,
                "delta_val_multiapp": d_multiapp,
                "pareto_objective": pareto,
            })
        else:
            entry["status"] = "FAIL"
            entry["log_tail"] = log_path.read_text(errors="replace")[-1500:]
        results.append(entry)
        print(json.dumps(entry, indent=2), flush=True)

    passing = [r for r in results if r.get("status") == "PASS"]
    best = min(passing, key=lambda r: r["pareto_objective"]) if passing else None
    report = {
        "schema_version": 1,
        "init_adapter_path": args.init_adapter_path,
        "warmup_ratio": args.warmup_ratio,
        "annealing_phases": ANNEALING_PHASES,
        "ep2_baseline": ep2_val,
        "results": results,
        "recommended_lr": best["lr"] if best else None,
        "recommended_pareto_objective": best["pareto_objective"] if best else None,
    }
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    print("\n=== STAGE 2 DUAL-NLL MINI-PROBE SUMMARY ===", flush=True)
    print(json.dumps(report, indent=2), flush=True)
    return 0 if best else 1


if __name__ == "__main__":
    raise SystemExit(main())
