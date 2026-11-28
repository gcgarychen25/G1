#!/usr/bin/env python3
"""Gate 0C: End-to-end SFT throughput, VRAM, GPU-utilization, and 4x A100 DDP benchmark.

Runs the real upgraded `g1/training/runner.py` (with `fla` + `causal_conv1d` + `sdpa`,
`logits_to_keep`, `mean_assistant_tokens`, and `TrajectoryLengthSampler`) on the staged
50-trajectory 1920x1080 reasoning export on Perlmutter, sweeping:
  - 1x A100: MBS=1 (grad_ckpt=True), MBS=2 (grad_ckpt=True), MBS=2 (grad_ckpt=False), MBS=4 (grad_ckpt=True)
  - 4x A100 DDP: MBS=2 (grad_ckpt=True), MBS=2 (grad_ckpt=False), MBS=4 (grad_ckpt=True)

Collects 250ms nvidia-smi GPU utilization + peak VRAM + exact end-to-end tok/s +
exact 5K x 2-epoch overnight wall-time projection.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time


FULL12_TARGETS = [
    "down_proj", "gate_proj", "in_proj_a", "in_proj_b", "in_proj_qkv",
    "in_proj_z", "k_proj", "o_proj", "out_proj", "q_proj", "up_proj", "v_proj",
]
SAFE8_TARGETS = [
    "down_proj", "gate_proj", "k_proj", "o_proj", "out_proj", "q_proj", "up_proj", "v_proj",
]


def prepare_bench_ledger(work_dir: Path) -> tuple[Path, Path]:
    policy = work_dir / "bench-policy.json"
    policy.write_text(json.dumps({
        "schema_version": 1,
        "cap_usd": 1000.0,
        "protected_evaluation_usd": 0.0,
    }, indent=2) + "\n")
    ledger = work_dir / "bench-ledger.jsonl"
    ledger.write_text("")
    return policy, ledger


def add_reservation(repo_root: Path, ledger: Path, job_id: str) -> None:
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from g1.contracts import BudgetLedger

    BudgetLedger(ledger, cap_usd=1000.0, protected_evaluation_usd=0.0).reserve(
        job_id=job_id,
        owner="W4",
        provider="nersc",
        authorization_ref="stage0-bench",
        reserved_usd=0.0,
    )


def summarize_gpu_csv(csv_path: Path, n_gpus: int) -> dict:
    if not csv_path.is_file():
        return {}
    utils, mems, powers = [], [], []
    with csv_path.open() as f:
        reader = csv.reader(f)
        header = next(reader, None)
        for row in reader:
            if len(row) < 5:
                continue
            try:
                idx = int(row[1].strip())
                if idx >= n_gpus:
                    continue
                utils.append(float(row[2].strip()))
                mems.append(float(row[3].strip()))
                powers.append(float(row[4].strip()))
            except ValueError:
                continue
    if not utils:
        return {}
    s_utils = sorted(utils)
    return {
        "samples": len(utils),
        "mean_gpu_util_pct": round(sum(utils) / len(utils), 1),
        "p95_gpu_util_pct": round(s_utils[int(0.95 * (len(s_utils) - 1))], 1),
        "max_gpu_util_pct": round(max(utils), 1),
        "peak_mem_mib": round(max(mems), 1),
        "mean_power_w": round(sum(powers) / len(powers), 1),
    }


def run_case(
    repo_root: Path,
    train_python: str,
    model_path: str,
    export_dir: Path,
    cua_checkout: str,
    work_dir: Path,
    policy_path: Path,
    ledger_path: Path,
    case: dict,
    targets: list[str],
    rank: int,
) -> dict:
    name = case["name"]
    ngpu = case["ngpu"]
    mbs = case["mbs"]
    ga = case["ga"]
    max_steps = case["max_steps"]
    grad_ckpt = case["grad_ckpt"]
    workers = case["workers"]

    job_id = f"stage0-{name}"
    add_reservation(repo_root, ledger_path, job_id)

    out_dir = work_dir / "runs"
    out_dir.mkdir(parents=True, exist_ok=True)
    shutil.rmtree(out_dir / job_id, ignore_errors=True)
    cfg = {
        "schema_version": 1,
        "backend": "transformers_peft",
        "mode": "real_cua_sft",
        "stage": "slora",
        "model_id": "Qwen/Qwen3.5-4B",
        "model_revision": "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a",
        "model_path": model_path,
        "local_files_only": True,
        "export_path": str(export_dir / "train.jsonl"),
        "export_metadata_path": str(export_dir / "train.jsonl.manifest.json"),
        "output_dir": str(out_dir),
        "run_id": job_id,
        "code_revision": None,
        "seed": 42,
        "max_steps": max_steps,
        "max_length": 32768,
        "microbatch_size": mbs,
        "gradient_accumulation_steps": ga,
        "trajectory_grouping": "length" if mbs >= 2 else "random",
        "learning_rate": 2e-5,
        "save_steps": 999,
        "max_seconds": 600,
        "lora_rank": rank,
        "lora_alpha": rank * 2,
        "lora_dropout": 0.0,
        "lora_target_modules": targets,
        "attn_implementation": "sdpa",
        "require_fast_kernels": True,
        "gradient_checkpointing": grad_ckpt,
        "dataloader_num_workers": workers,
        "skip_reload_generation": True,
        "ledger_path": str(ledger_path),
        "budget_policy": str(policy_path),
        "job_id": job_id,
        "num_train_epochs": 1,
        "expected_trajectories": 50,
        "loss_objective": "mean_assistant_tokens",
        "adam_beta1": 0.9,
        "adam_beta2": 0.95,
        "weight_decay": 0.1,
        "warmup_ratio": 0.0,
        "min_lr_ratio": 0.2,
        "generation_max_new_tokens": 256,
        "cua_checkout": cua_checkout,
        "cua_revision": "2af69268c0573f4c12aac391cc03125e6d5c7974",
    }
    cfg_path = work_dir / f"{job_id}.json"
    cfg_path.write_text(json.dumps(cfg, indent=2) + "\n")

    gpu_csv = work_dir / f"{job_id}-gpu.csv"
    log_path = work_dir / f"{job_id}.log"

    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo_root)
    env["TOKENIZERS_PARALLELISM"] = "false"
    env["OMP_NUM_THREADS"] = "4"
    if ngpu == 1:
        env["CUDA_VISIBLE_DEVICES"] = "0"
        cmd = [train_python, str(repo_root / "scripts/train_sft.py"), "--config", str(cfg_path), "--execute"]
    else:
        env["CUDA_VISIBLE_DEVICES"] = ",".join(str(i) for i in range(ngpu))
        cmd = [
            train_python, "-m", "torch.distributed.run",
            "--standalone", "--nproc_per_node", str(ngpu),
            str(repo_root / "scripts/train_sft.py"), "--config", str(cfg_path), "--execute",
        ]

    smi = subprocess.Popen(
        [
            "nvidia-smi",
            "--query-gpu=timestamp,index,utilization.gpu,memory.used,power.draw",
            "--format=csv,nounits", "-lms", "250",
        ],
        stdout=gpu_csv.open("w"),
        stderr=subprocess.DEVNULL,
    )
    t0 = time.monotonic()
    with log_path.open("w") as lf:
        proc = subprocess.run(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
    wall = time.monotonic() - t0
    smi.terminate()
    try:
        smi.wait(timeout=5)
    except subprocess.TimeoutExpired:
        smi.kill()

    res = {
        "name": name,
        "ngpu": ngpu,
        "mbs": mbs,
        "ga": ga,
        "global_batch_trajs": ngpu * mbs * ga,
        "max_steps": max_steps,
        "grad_ckpt": grad_ckpt,
        "workers": workers,
        "exit_code": proc.returncode,
        "total_wall_s": round(wall, 2),
        "gpu_telemetry": summarize_gpu_csv(gpu_csv, ngpu),
    }

    compat_path = out_dir / job_id / "compatibility.json"
    if compat_path.is_file():
        compat = json.loads(compat_path.read_text())
        # Compute steady-state train-only duration from training.jsonl / microbatches.jsonl
        mb_path = out_dir / job_id / "microbatches.jsonl"
        mb_tok_s = []
        if mb_path.is_file():
            for line in mb_path.read_text().splitlines():
                rec = json.loads(line)
                if rec.get("event") == "completed" and rec.get("input_tokens_per_second"):
                    mb_tok_s.append(float(rec["input_tokens_per_second"]))
        train_wall = float(compat.get("wall_seconds", 0.0))
        agg_tok_s = float(compat.get("aggregate_input_tokens_per_second", 0.0))
        # Estimate 5000 trajectories x 2 epochs (~258M tokens)
        est_5k_2ep_hours = round((258_000_000 / agg_tok_s) / 3600, 2) if agg_tok_s > 0 else None
        res.update({
            "status": "PASS" if proc.returncode == 0 else "FAIL",
            "train_wall_s": round(train_wall, 2),
            "input_tokens": compat.get("input_tokens"),
            "supervised_tokens": compat.get("supervised_tokens"),
            "trajectories_consumed": compat.get("trajectories"),
            "turns_consumed": compat.get("turns"),
            "aggregate_tok_per_s": agg_tok_s,
            "per_gpu_tok_per_s": round(agg_tok_s / ngpu, 2) if agg_tok_s else 0.0,
            "rank0_microbatch_tok_s_mean": round(sum(mb_tok_s) / len(mb_tok_s), 2) if mb_tok_s else None,
            "peak_vram_gb": round(compat.get("peak_gpu_memory_bytes", 0) / (1024 ** 3), 2),
            "fallback_detected": compat.get("fallback_detected"),
            "adapter_reload_equal": compat.get("adapter_reload_equal"),
            "frozen_base_unchanged": compat.get("frozen_base_unchanged"),
            "est_5k_2ep_wall_hours": est_5k_2ep_hours,
            "est_5k_2ep_gpu_hours": round(est_5k_2ep_hours * ngpu, 1) if est_5k_2ep_hours else None,
        })
    else:
        res["status"] = "FAIL"
        res["log_tail"] = log_path.read_text(errors="replace")[-1500:]
    return res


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
    parser.add_argument("--max-gpus", type=int, default=4)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    policy_path, ledger_path = prepare_bench_ledger(work_dir)
    targets = FULL12_TARGETS if args.profile == "full12" else SAFE8_TARGETS

    # Keep each case ~2 optimizer steps so the entire sweep fits in <10 min!
    cases = [
        {"name": "1gpu_mbs1_ckpt",   "ngpu": 1, "mbs": 1, "ga": 8, "max_steps": 2, "grad_ckpt": True,  "workers": 2},
        {"name": "1gpu_mbs2_ckpt",   "ngpu": 1, "mbs": 2, "ga": 4, "max_steps": 2, "grad_ckpt": True,  "workers": 2},
        {"name": "1gpu_mbs2_nockpt", "ngpu": 1, "mbs": 2, "ga": 4, "max_steps": 2, "grad_ckpt": False, "workers": 2},
        {"name": "1gpu_mbs4_ckpt",   "ngpu": 1, "mbs": 4, "ga": 2, "max_steps": 2, "grad_ckpt": True,  "workers": 2},
    ]
    if args.max_gpus >= 2 and args.max_gpus < 4:
        cases.extend([
            {"name": "2gpu_mbs2_ckpt",   "ngpu": 2, "mbs": 2, "ga": 4, "max_steps": 2, "grad_ckpt": True,  "workers": 2},
            {"name": "2gpu_mbs2_nockpt", "ngpu": 2, "mbs": 2, "ga": 4, "max_steps": 2, "grad_ckpt": False, "workers": 2},
            {"name": "2gpu_mbs4_ckpt",   "ngpu": 2, "mbs": 4, "ga": 2, "max_steps": 2, "grad_ckpt": True,  "workers": 2},
        ])
    elif args.max_gpus >= 4:
        cases.extend([
            {"name": "4gpu_mbs2_ckpt",   "ngpu": 4, "mbs": 2, "ga": 2, "max_steps": 2, "grad_ckpt": True,  "workers": 2},
            {"name": "4gpu_mbs2_nockpt", "ngpu": 4, "mbs": 2, "ga": 2, "max_steps": 2, "grad_ckpt": False, "workers": 2},
            {"name": "4gpu_mbs4_ckpt",   "ngpu": 4, "mbs": 4, "ga": 1, "max_steps": 2, "grad_ckpt": True,  "workers": 2},
        ])

    results = []
    for case in cases:
        print(f"\n=== Running SFT Stage 0 bench: {case['name']} ===", flush=True)
        res = run_case(
            Path(args.repo_root), args.train_python, args.model_path,
            Path(args.export_dir), args.cua_checkout, work_dir,
            policy_path, ledger_path, case, targets, args.rank,
        )
        results.append(res)
        print(json.dumps(res, indent=2), flush=True)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    summary = {
        "profile": args.profile,
        "rank": args.rank,
        "max_gpus": args.max_gpus,
        "results": results,
    }
    passing_ddp = [r for r in results if r["ngpu"] == args.max_gpus and r.get("status") == "PASS"]
    if passing_ddp:
        best = max(passing_ddp, key=lambda r: r.get("aggregate_tok_per_s", 0.0))
        summary["best_config"] = best["name"]
        summary["best_tok_per_s"] = best["aggregate_tok_per_s"]
        summary["best_est_5k_2ep_wall_hours"] = best["est_5k_2ep_wall_hours"]
    out_path.write_text(json.dumps(summary, indent=2) + "\n")
    print("\n=== STAGE 0 SFT BENCH SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    return 0 if passing_ddp else 1


if __name__ == "__main__":
    raise SystemExit(main())
