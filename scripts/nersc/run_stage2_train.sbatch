#!/usr/bin/env bash
#SBATCH --job-name=g1-stage2-sft
#SBATCH --account=YOUR_NERSC_GPU_ACCOUNT
#SBATCH --qos=regular
#SBATCH --constraint=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --gpus-per-node=4
#SBATCH --time=04:00:00
#SBATCH --no-requeue
#SBATCH --output=/pscratch/sd/u/YOUR_NERSC_USER/g1-stage2/slurm-%j.log
set -euo pipefail

# Reusable Stage 2 S-LoRA Specialist & Matched-Control Trainer.
# Required env vars: RUN_ID, EXPORT, LR
# Optional env vars: TARGET_DOMAINS (comma-separated -> enables 3-phase domain annealing)
WORK="${WORK:-/pscratch/sd/u/YOUR_NERSC_USER/g1-stage2}"
REPO="${REPO:-/pscratch/sd/u/YOUR_NERSC_USER/g1-stage0-20261127/G1}"
MODEL="${MODEL:-/pscratch/sd/u/YOUR_NERSC_USER/g1-scalecua211/Qwen3.5-4B}"
INIT_ADAPTER="${INIT_ADAPTER:-/pscratch/sd/u/YOUR_NERSC_USER/g1-stage1-gen/runs/stage1-gpt55-5k-2ep-r64-p2/adapter}"
CUA="${CUA:-/pscratch/sd/u/YOUR_NERSC_USER/g1-stage1-data/cua-lite-git}"
IMAGE="docker.io/lmsysorg/sglang:v0.5.9-cu129-amd64"
TRAIN_PY="/pscratch/sd/u/YOUR_NERSC_USER/g1-opd/train-venv/bin/python"

RUN_ID="${RUN_ID:?Must set RUN_ID}"
EXPORT="${EXPORT:?Must set EXPORT}"
LR="${LR:?Must set LR}"
TARGET_DOMAINS="${TARGET_DOMAINS:-}"
SEED="${SEED:-2026}"
EPOCHS="${EPOCHS:-2}"
NUM_TRAJ="${NUM_TRAJ:-1280}"
SAVE_STEPS="${SAVE_STEPS:-20}"
SAVE_TOTAL_LIMIT="${SAVE_TOTAL_LIMIT:-8}"
WARMUP_RATIO="${WARMUP_RATIO:-0.15}"
MIN_LR_RATIO="${MIN_LR_RATIO:-0.2}"
MAX_SECONDS="${MAX_SECONDS:-13800}"
GRACEFUL_STOP_SECONDS="${GRACEFUL_STOP_SECONDS:-13200}"
RESUME_FROM="${RESUME_FROM:-}"

mkdir -p "$WORK/runs"
NGPU=$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l | tr -d ' ')
MBS=1
GBS=32
GA=$((GBS / (NGPU * MBS)))

echo "[$(date -u +%H:%M:%SZ)] Node=$(hostname) Job=$SLURM_JOB_ID NGPU=$NGPU RUN_ID=$RUN_ID"
echo "Config: export=$EXPORT lr=$LR warmup=$WARMUP_RATIO epochs=$EPOCHS num_traj=$NUM_TRAJ target_domains=${TARGET_DOMAINS:-NONE(general_ctrl)}"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv

POLICY="$WORK/budget-policy.json"
LEDGER="$WORK/budget-ledger.jsonl"
CFG="$WORK/${RUN_ID}.json"

podman-hpc run -i --rm \
    -v /pscratch/sd/u/YOUR_NERSC_USER:/pscratch/sd/u/YOUR_NERSC_USER \
    -w "$REPO" \
    -e PYTHONPATH="$REPO" \
    "$IMAGE" \
    "$TRAIN_PY" - <<PY
import json, pathlib
from g1.contracts import BudgetLedger

policy = pathlib.Path("$POLICY")
policy.write_text(json.dumps({"schema_version": 1, "cap_usd": 1000.0, "protected_evaluation_usd": 0.0}, indent=2) + "\n")
ledger = BudgetLedger("$LEDGER", cap_usd=1000.0, protected_evaluation_usd=0.0)
if "$RUN_ID" not in ledger.summary().get("jobs", {}):
    ledger.reserve(
        job_id="$RUN_ID",
        owner="W4",
        provider="nersc",
        authorization_ref="stage2-slora",
        reserved_usd=0.0,
    )

safe8 = ["down_proj", "gate_proj", "k_proj", "o_proj", "out_proj", "q_proj", "up_proj", "v_proj"]
raw_targets = "$TARGET_DOMAINS".strip()
annealing = None
if raw_targets:
    annealing = {
        "target_domains": [d.strip() for d in raw_targets.split(",") if d.strip()],
        "phases": [
            {"end_fraction": 0.25, "target_ratio": 0.50},
            {"end_fraction": 0.75, "target_ratio": 0.75},
            {"end_fraction": 1.00, "target_ratio": 0.875},
        ],
    }

cfg = {
    "schema_version": 1,
    "backend": "transformers_peft",
    "mode": "real_cua_sft",
    "stage": "slora",
    "model_id": "Qwen/Qwen3.5-4B",
    "model_revision": "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a",
    "model_path": "$MODEL",
    "local_files_only": True,
    "init_adapter_path": "$INIT_ADAPTER",
    "export_path": "$EXPORT/train.jsonl",
    "export_metadata_path": "$EXPORT/train.jsonl.manifest.json",
    "output_dir": "$WORK/runs",
    "run_id": "$RUN_ID",
    "code_revision": None,
    "seed": int("$SEED"),
    "max_steps": -1,
    "max_length": 32768,
    "microbatch_size": int("$MBS"),
    "gradient_accumulation_steps": int("$GA"),
    "trajectory_grouping": "length",
    **({"domain_annealing": annealing} if annealing is not None else {}),
    "learning_rate": float("$LR"),
    "save_steps": int("$SAVE_STEPS"),
    "save_total_limit": int("$SAVE_TOTAL_LIMIT"),
    "max_seconds": int("$MAX_SECONDS"),
    **({"graceful_stop_seconds": int("$GRACEFUL_STOP_SECONDS")} if "$GRACEFUL_STOP_SECONDS" else {}),
    "lora_rank": 64,
    "lora_alpha": 128,
    "lora_dropout": 0.0,
    "lora_target_modules": safe8,
    "attn_implementation": "sdpa",
    "require_fast_kernels": True,
    "gradient_checkpointing": True,
    "dataloader_num_workers": 4,
    "skip_reload_generation": False,
    "ledger_path": "$LEDGER",
    "budget_policy": "$POLICY",
    "job_id": "$RUN_ID",
    "num_train_epochs": int("$EPOCHS"),
    "expected_trajectories": int("$NUM_TRAJ"),
    "loss_objective": "mean_assistant_tokens",
    "adam_beta1": 0.9,
    "adam_beta2": 0.95,
    "weight_decay": 0.1,
    "warmup_ratio": float("$WARMUP_RATIO"),
    "min_lr_ratio": float("$MIN_LR_RATIO"),
    "generation_max_new_tokens": 1024,
    "cua_checkout": "$CUA",
    "cua_revision": "2af69268c0573f4c12aac391cc03125e6d5c7974",
}
pathlib.Path("$CFG").write_text(json.dumps(cfg, indent=2) + "\n")
PY

TELEM="$WORK/${RUN_ID}-gpu-telemetry.csv"
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used,power.draw --format=csv,nounits -l 1 > "$TELEM" &
SMI_PID=$!
trap 'kill $SMI_PID 2>/dev/null || true' EXIT

RESUME_ARGS=()
if [ -n "$RESUME_FROM" ]; then
    RESUME_ARGS=(--resume-from "$RESUME_FROM")
fi

podman-hpc run --rm --gpu --net=host --ipc=host \
    -v /pscratch/sd/u/YOUR_NERSC_USER:/pscratch/sd/u/YOUR_NERSC_USER \
    -w "$REPO" \
    -e PYTHONPATH="$REPO" \
    -e HF_HUB_OFFLINE=1 \
    -e TOKENIZERS_PARALLELISM=false \
    -e OMP_NUM_THREADS=4 \
    -e SLURM_JOB_ID="$SLURM_JOB_ID" \
    "$IMAGE" \
    "$TRAIN_PY" -m torch.distributed.run --standalone --nproc_per_node "$NGPU" \
        scripts/train_sft.py --config "$CFG" --execute "${RESUME_ARGS[@]+"${RESUME_ARGS[@]}"}"

echo "[$(date -u +%H:%M:%SZ)] Stage 2 training complete: $WORK/runs/$RUN_ID"
