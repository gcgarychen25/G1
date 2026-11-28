#!/usr/bin/env python3
"""Verify fixed super-block DDP length sampler and benchmark 2x A100 MBS=1 nockpt vs ckpt."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import scripts.nersc.bench_sft_stage0 as b


def run_slora_case(work: Path, policy: Path, ledger: Path, case: dict) -> dict:
    name = case["name"]
    ngpu = case["ngpu"]
    mbs = case["mbs"]
    ga = case["ga"]
    max_steps = case["max_steps"]
    grad_ckpt = case["grad_ckpt"]
    workers = case["workers"]

    repo_root = Path("/pscratch/sd/u/YOUR_NERSC_USER/g1-stage0-20261127/G1")
    train_python = "/pscratch/sd/u/YOUR_NERSC_USER/g1-opd/train-venv/bin/python"
    job_id = f"stage0-{name}"
    b.add_reservation(repo_root, ledger, job_id)
    out_dir = work / "runs"
    out_dir.mkdir(parents=True, exist_ok=True)
    shutil.rmtree(out_dir / job_id, ignore_errors=True)

    cfg = {
        "schema_version": 1,
        "backend": "transformers_peft",
        "mode": "real_cua_sft",
        "stage": "slora",
        "model_id": "Qwen/Qwen3.5-4B",
        "model_revision": "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a",
        "model_path": "/pscratch/sd/u/YOUR_NERSC_USER/g1-scalecua211/Qwen3.5-4B",
        "local_files_only": True,
        "export_path": "/pscratch/sd/u/YOUR_NERSC_USER/g1-scalecua50-reasoning-20261121/export/train.jsonl",
        "export_metadata_path": "/pscratch/sd/u/YOUR_NERSC_USER/g1-scalecua50-reasoning-20261121/export/train.jsonl.manifest.json",
        "output_dir": str(out_dir),
        "run_id": job_id,
        "code_revision": None,
        "seed": 42,
        "max_steps": max_steps,
        "max_length": 32768,
        "microbatch_size": mbs,
        "gradient_accumulation_steps": ga,
        "trajectory_grouping": "length",
        "learning_rate": 5e-5,
        "save_steps": 999,
        "max_seconds": 600,
        "lora_rank": 64,
        "lora_alpha": 128,
        "lora_dropout": 0.0,
        "lora_target_modules": b.SAFE8_TARGETS,
        "attn_implementation": "sdpa",
        "require_fast_kernels": True,
        "gradient_checkpointing": grad_ckpt,
        "dataloader_num_workers": workers,
        "skip_reload_generation": True,
        "ledger_path": str(ledger),
        "budget_policy": str(policy),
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
        "cua_checkout": "/pscratch/sd/u/YOUR_NERSC_USER/g1-stage1-data/cua-lite-git",
        "cua_revision": "2af69268c0573f4c12aac391cc03125e6d5c7974",
    }
    cfg_path = work / f"{job_id}.json"
    cfg_path.write_text(json.dumps(cfg, indent=2) + "\n")
    gpu_csv = work / f"{job_id}-gpu.csv"
    log_path = work / f"{job_id}.log"

    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo_root)
    env["TOKENIZERS_PARALLELISM"] = "false"
    env["OMP_NUM_THREADS"] = "4"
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
        "grad_ckpt": grad_ckpt,
        "exit_code": proc.returncode,
        "total_wall_s": round(wall, 2),
        "gpu_telemetry": b.summarize_gpu_csv(gpu_csv, ngpu),
    }
    compat_path = out_dir / job_id / "compatibility.json"
    if compat_path.is_file():
        compat = json.loads(compat_path.read_text())
        mb_path = out_dir / job_id / "microbatches.jsonl"
        mb_tok_s = []
        if mb_path.is_file():
            for line in mb_path.read_text().splitlines():
                rec = json.loads(line)
                if rec.get("event") == "completed" and rec.get("input_tokens_per_second"):
                    mb_tok_s.append(float(rec["input_tokens_per_second"]))
        tr_path = out_dir / job_id / "training.jsonl"
        tr_recs = [json.loads(l) for l in tr_path.read_text().splitlines() if l.strip()] if tr_path.is_file() else []
        agg = float(compat.get("aggregate_input_tokens_per_second", 0.0))
        steady_list = mb_tok_s[2:] if len(mb_tok_s) > 3 else mb_tok_s
        steady_agg = round((sum(steady_list) / len(steady_list)) * ngpu, 1) if steady_list else round(agg, 1)
        res.update({
            "status": "PASS" if proc.returncode == 0 else "FAIL",
            "trajectories_consumed": compat.get("trajectories"),
            "turns_consumed": compat.get("turns"),
            "input_tokens": compat.get("input_tokens"),
            "aggregate_tok_per_s": agg,
            "steady_est_agg_tok_per_s": steady_agg,
            "est_5k_2ep_2gpu_wall_h": round((258_000_000 / steady_agg) / 3600, 2) if steady_agg > 0 else None,
            "est_5k_2ep_4gpu_wall_h": round((258_000_000 / (steady_agg * 2)) / 3600, 2) if steady_agg > 0 else None,
            "peak_vram_gb": round(compat.get("peak_gpu_memory_bytes", 0) / (1024 ** 3), 2),
            "fallback_detected": compat.get("fallback_detected"),
            "adapter_reload_equal": compat.get("adapter_reload_equal"),
            "training_logs": tr_recs,
        })
    else:
        res["status"] = "FAIL"
        res["log_tail"] = log_path.read_text(errors="replace")[-1500:]
    return res


def main() -> int:
    work = Path("/pscratch/sd/u/YOUR_NERSC_USER/g1-stage0-20261127/sft-bench-mbs1")
    work.mkdir(parents=True, exist_ok=True)
    policy, ledger = b.prepare_bench_ledger(work)
    cases = [
        {"name": "2gpu_mbs1_nockpt", "ngpu": 2, "mbs": 1, "ga": 8, "max_steps": 2, "grad_ckpt": False, "workers": 4},
        {"name": "2gpu_mbs1_ckpt",   "ngpu": 2, "mbs": 1, "ga": 8, "max_steps": 2, "grad_ckpt": True,  "workers": 4},
        {"name": "2gpu_mbs2_ckpt_fix", "ngpu": 2, "mbs": 2, "ga": 4, "max_steps": 2, "grad_ckpt": True, "workers": 4},
    ]
    results = []
    for c in cases:
        print(f"=== Running {c['name']} ===", flush=True)
        r = run_slora_case(work, policy, ledger, c)
        results.append(r)
        print(json.dumps(r, indent=2), flush=True)
    out = Path("/pscratch/sd/u/YOUR_NERSC_USER/g1-stage0-20261127/results/sft-ddp-bench-mbs1.json")
    out.write_text(json.dumps({"results": results}, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
