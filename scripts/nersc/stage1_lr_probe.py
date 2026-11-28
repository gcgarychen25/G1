#!/usr/bin/env python3
"""Stage 1 mini LR probe: compare candidate LRs on disjoint held-out validation NLL.

Builds a deterministic, family-disjoint split from the exported 5,000-trajectory
Stage 1 bundle (e.g., 480 train trajectories = 15 optimizer steps at GBS=32, and
64 unseen validation trajectories with zero parent_id overlap), evaluates Step-0
base validation NLL, trains each candidate LR with the exact Stage 1 recipe
(mean_assistant_tokens, fast DeltaNet kernels, r=64, alpha=128, warmup=0.10,
cosine decay to 0.2x), and ranks them by exact held-out token-averaged NLL.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from g1.contracts import BudgetLedger, canonical_json, hash_file, load_config, write_json
from g1.training.data import ActionCollator, load_examples
from g1.training.trajectory import group_trajectories

FULL12_TARGETS = [
    "down_proj", "gate_proj", "in_proj_a", "in_proj_b", "in_proj_qkv",
    "in_proj_z", "k_proj", "o_proj", "out_proj", "q_proj", "up_proj", "v_proj",
]
SAFE8_TARGETS = [
    "down_proj", "gate_proj", "k_proj", "o_proj", "out_proj", "q_proj", "up_proj", "v_proj",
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
    sample_count = 0
    supervised_tokens = 0
    prompt_tokens = 0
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


def build_disjoint_split(export_dir: Path, work_dir: Path, n_train: int, n_val: int) -> tuple[Path, Path, dict]:
    meta = load_config(export_dir / "train.jsonl.manifest.json")
    sel = load_config(export_dir / meta["selected_manifest_path"])
    entries = sel["selected"]
    rows = load_examples(export_dir / "train.jsonl")
    rows_by_tid: dict[str, list[dict]] = {}
    for r in rows:
        rows_by_tid.setdefault(r["trajectory_id"], []).append(r)

    # Pick val from the tail of the deterministic seed=42 order, ensuring unique parent families
    val_entries: list[dict] = []
    val_parents: set[str] = set()
    for e in reversed(entries):
        if len(val_entries) >= n_val:
            break
        val_entries.append(e)
        if e.get("parent_id"):
            val_parents.add(e["parent_id"])
    val_tids = {e["trajectory_id"] for e in val_entries}

    # Pick train from the head with zero parent_id or trajectory_id overlap with val
    train_entries: list[dict] = []
    for e in entries:
        if len(train_entries) >= n_train:
            break
        if e["trajectory_id"] in val_tids:
            continue
        if e.get("parent_id") and e["parent_id"] in val_parents:
            continue
        train_entries.append(e)

    if len(train_entries) < n_train or len(val_entries) < n_val:
        raise RuntimeError(f"Insufficient disjoint trajectories: train={len(train_entries)}, val={len(val_entries)}")

    train_dir = _write_subset_bundle(export_dir, work_dir / "probe-train", train_entries, rows_by_tid, meta, sel)
    val_dir = _write_subset_bundle(export_dir, work_dir / "probe-val", val_entries, rows_by_tid, meta, sel)
    split_info = {
        "train_trajectories": len(train_entries),
        "val_trajectories": len(val_entries),
        "val_parent_families": len(val_parents),
        "parent_overlap": len(val_parents & {e.get("parent_id") for e in train_entries if e.get("parent_id")}),
    }
    return train_dir, val_dir, split_info


def evaluate_val_nll(model_path: str, adapter_dir: str | None, val_dir: Path) -> dict:
    import torch
    import torch.nn.functional as F
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor

    t0 = time.monotonic()
    processor = AutoProcessor.from_pretrained(model_path, local_files_only=True, trust_remote_code=False)
    collator = ActionCollator(processor, 32768)
    rows = load_examples(val_dir / "train.jsonl")
    trajs = group_trajectories(rows)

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

    total_nll = 0.0
    total_tokens = 0
    traj_means = []
    with torch.no_grad():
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

    del model
    gc.collect()
    torch.cuda.empty_cache()

    mean_nll = total_nll / total_tokens
    return {
        "val_token_nll": round(mean_nll, 6),
        "val_perplexity": round(math.exp(min(mean_nll, 20.0)), 4),
        "val_traj_mean_nll": round(sum(traj_means) / len(traj_means), 6),
        "val_tokens": total_tokens,
        "val_trajectories": len(trajs),
        "eval_seconds": round(time.monotonic() - t0, 2),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", required=True)
    parser.add_argument("--train-python", required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--export-dir", required=True)
    parser.add_argument("--cua-checkout", required=True)
    parser.add_argument("--work-dir", required=True)
    parser.add_argument("--profile", choices=["full12", "safe8"], default="full12")
    parser.add_argument("--rank", type=int, default=64)
    parser.add_argument("--lrs", nargs="+", type=float, default=[2e-5, 5e-5, 1e-4])
    parser.add_argument("--ngpu", type=int, default=2)
    parser.add_argument("--mbs", type=int, default=2)
    parser.add_argument("--ga", type=int, default=8)
    parser.add_argument("--grad-ckpt", type=int, choices=[0, 1], default=1)
    parser.add_argument("--steps", type=int, default=15)
    parser.add_argument("--val-trajectories", type=int, default=64)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    gbs = args.ngpu * args.mbs * args.ga
    n_train = gbs * args.steps
    print(f"Building disjoint split: n_train={n_train} ({args.steps} steps @ GBS={gbs}), n_val={args.val_trajectories}", flush=True)
    train_dir, val_dir, split_info = build_disjoint_split(Path(args.export_dir), work_dir, n_train, args.val_trajectories)
    print(f"Split ready: {split_info}", flush=True)

    print("=== Evaluating Step-0 Base validation NLL ===", flush=True)
    base_val = evaluate_val_nll(args.model_path, None, val_dir)
    print(f"Base val: {base_val}", flush=True)

    policy = work_dir / "probe-policy.json"
    policy.write_text(json.dumps({"schema_version": 1, "cap_usd": 1000.0, "protected_evaluation_usd": 0.0}, indent=2) + "\n")
    ledger_path = work_dir / "probe-ledger.jsonl"
    ledger_path.write_text("")
    ledger = BudgetLedger(ledger_path, cap_usd=1000.0, protected_evaluation_usd=0.0)
    targets = FULL12_TARGETS if args.profile == "full12" else SAFE8_TARGETS

    runs_dir = work_dir / "runs"
    runs_dir.mkdir(exist_ok=True)
    results = []

    for lr in args.lrs:
        lr_tag = f"{lr:.0e}".replace("-", "m").replace("+", "p")
        job_id = f"lrprobe-{lr_tag}"
        shutil.rmtree(runs_dir / job_id, ignore_errors=True)
        ledger.reserve(job_id=job_id, owner="W4", provider="nersc", authorization_ref="stage1-lr-probe", reserved_usd=0.0)
        cfg = {
            "schema_version": 1,
            "backend": "transformers_peft",
            "mode": "real_cua_sft",
            "stage": "slora",
            "model_id": "Qwen/Qwen3.5-4B",
            "model_revision": "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a",
            "model_path": args.model_path,
            "local_files_only": True,
            "export_path": str(train_dir / "train.jsonl"),
            "export_metadata_path": str(train_dir / "train.jsonl.manifest.json"),
            "output_dir": str(runs_dir),
            "run_id": job_id,
            "code_revision": None,
            "seed": 42,
            "max_steps": args.steps,
            "max_length": 32768,
            "microbatch_size": args.mbs,
            "gradient_accumulation_steps": args.ga,
            "trajectory_grouping": "length",
            "learning_rate": lr,
            "save_steps": 999,
            "save_total_limit": 2,
            "max_seconds": 2400,
            "lora_rank": args.rank,
            "lora_alpha": args.rank * 2,
            "lora_dropout": 0.0,
            "lora_target_modules": targets,
            "attn_implementation": "sdpa",
            "require_fast_kernels": True,
            "gradient_checkpointing": bool(args.grad_ckpt),
            "dataloader_num_workers": 4,
            "skip_reload_generation": True,
            "ledger_path": str(ledger_path),
            "budget_policy": str(policy),
            "job_id": job_id,
            "num_train_epochs": 1,
            "expected_trajectories": n_train,
            "loss_objective": "mean_assistant_tokens",
            "adam_beta1": 0.9,
            "adam_beta2": 0.95,
            "weight_decay": 0.1,
            "warmup_ratio": 0.10,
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

        print(f"\n=== Training LR probe lr={lr} ({args.steps} steps, GBS={gbs}) ===", flush=True)
        t0 = time.monotonic()
        with log_path.open("w") as lf:
            proc = subprocess.run(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
        train_wall = round(time.monotonic() - t0, 2)

        entry = {"lr": lr, "exit_code": proc.returncode, "train_wall_s": train_wall}
        adapter_dir = runs_dir / job_id / "adapter"
        train_log = runs_dir / job_id / "training.jsonl"
        if proc.returncode == 0 and adapter_dir.is_dir():
            losses = [json.loads(line)["loss"] for line in train_log.read_text().splitlines() if line.strip()] if train_log.is_file() else []
            val_metrics = evaluate_val_nll(args.model_path, str(adapter_dir), val_dir)
            entry.update({
                "status": "PASS",
                "train_loss_first": round(losses[0], 6) if losses else None,
                "train_loss_last": round(losses[-1], 6) if losses else None,
                "train_losses": [round(x, 4) for x in losses],
                **val_metrics,
                "delta_val_nll_vs_base": round(val_metrics["val_token_nll"] - base_val["val_token_nll"], 6),
            })
        else:
            entry["status"] = "FAIL"
            entry["log_tail"] = log_path.read_text(errors="replace")[-1200:]
        results.append(entry)
        print(json.dumps(entry, indent=2), flush=True)

    passing = [r for r in results if r.get("status") == "PASS"]
    best = min(passing, key=lambda r: r["val_token_nll"]) if passing else None
    report = {
        "profile": args.profile,
        "rank": args.rank,
        "alpha": args.rank * 2,
        "steps": args.steps,
        "global_batch_trajs": gbs,
        "split": split_info,
        "base_val": base_val,
        "results": results,
        "recommended_lr": best["lr"] if best else None,
        "best_val_token_nll": best["val_token_nll"] if best else None,
    }
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    print("\n=== STAGE 1 MINI LR PROBE SUMMARY ===", flush=True)
    print(json.dumps(report, indent=2), flush=True)
    return 0 if best else 1


if __name__ == "__main__":
    raise SystemExit(main())
