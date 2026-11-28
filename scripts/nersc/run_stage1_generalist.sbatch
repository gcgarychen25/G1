#!/usr/bin/env bash
#SBATCH --job-name=g1-stage1-gen
#SBATCH --account=YOUR_NERSC_GPU_ACCOUNT
#SBATCH --qos=regular
#SBATCH --constraint=gpu&hbm80g
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --gpus-per-node=4
#SBATCH --time=08:00:00
#SBATCH --no-requeue
#SBATCH --output=/pscratch/sd/u/YOUR_NERSC_USER/g1-stage1-gen/slurm-%j.log
set -euo pipefail

# Stage 1 Flagship Generalist LoRA (GPT-5.5 + <think> x highr.i1, 5K trajs x 2 epochs).
# Tunable via environment variables (defaults populated from Stage 0 Gate 0A/0C):
WORK="${WORK:-/pscratch/sd/u/YOUR_NERSC_USER/g1-stage1-gen}"
REPO="${REPO:-/pscratch/sd/u/YOUR_NERSC_USER/g1-stage0-20261127/G1}"
EXPORT="${EXPORT:-/pscratch/sd/u/YOUR_NERSC_USER/g1-stage1-data/export-gpt55-5k-reasoning}"
MODEL="${MODEL:-/pscratch/sd/u/YOUR_NERSC_USER/g1-scalecua211/Qwen3.5-4B}"
CUA="${CUA:-/pscratch/sd/u/YOUR_NERSC_USER/g1-stage1-data/cua-lite-git}"
IMAGE="docker.io/lmsysorg/sglang:v0.5.9-cu129-amd64"
TRAIN_PY="/pscratch/sd/u/YOUR_NERSC_USER/g1-opd/train-venv/bin/python"

RUN_ID="${RUN_ID:-stage1-gpt55-5k-2ep-r64}"
PROFILE="${PROFILE:-safe8}"
RANK="${RANK:-64}"
ALPHA="${ALPHA:-128}"
MBS="${MBS:-1}"
GBS="${GBS:-32}"
GRAD_CKPT="${GRAD_CKPT:-1}"
WORKERS="${WORKERS:-4}"
LR="${LR:-1e-4}"
EPOCHS="${EPOCHS:-2}"
NUM_TRAJ="${NUM_TRAJ:-5000}"
SAVE_STEPS="${SAVE_STEPS:-30}"
SAVE_TOTAL_LIMIT="${SAVE_TOTAL_LIMIT:-14}"
WARMUP_RATIO="${WARMUP_RATIO:-0.1}"
MAX_SECONDS="${MAX_SECONDS:-27000}"
GRACEFUL_STOP_SECONDS="${GRACEFUL_STOP_SECONDS:-}"
RESUME_FROM="${RESUME_FROM:-}"

mkdir -p "$WORK/runs"
NGPU=$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l | tr -d ' ')
GA="${GA:-$((GBS / (NGPU * MBS)))}"
echo "[$(date -u +%H:%M:%SZ)] Node=$(hostname) Job=$SLURM_JOB_ID NGPU=$NGPU RUN_ID=$RUN_ID"
echo "Config: profile=$PROFILE r=$RANK alpha=$ALPHA mbs=$MBS ga=$GA global_batch=$((NGPU*MBS*GA)) grad_ckpt=$GRAD_CKPT lr=$LR epochs=$EPOCHS"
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
        authorization_ref="stage1-generalist",
        reserved_usd=0.0,
    )

full12 = ["down_proj", "gate_proj", "in_proj_a", "in_proj_b", "in_proj_qkv",
          "in_proj_z", "k_proj", "o_proj", "out_proj", "q_proj", "up_proj", "v_proj"]
safe8 = ["down_proj", "gate_proj", "k_proj", "o_proj", "out_proj", "q_proj", "up_proj", "v_proj"]
targets = full12 if "$PROFILE" == "full12" else safe8

cfg = {
    "schema_version": 1,
    "backend": "transformers_peft",
    "mode": "real_cua_sft",
    "stage": "slora",
    "model_id": "Qwen/Qwen3.5-4B",
    "model_revision": "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a",
    "model_path": "$MODEL",
    "local_files_only": True,
    "export_path": "$EXPORT/train.jsonl",
    "export_metadata_path": "$EXPORT/train.jsonl.manifest.json",
    "output_dir": "$WORK/runs",
    "run_id": "$RUN_ID",
    "code_revision": None,
    "seed": 42,
    "max_steps": -1,
    "max_length": 32768,
    "microbatch_size": int("$MBS"),
    "gradient_accumulation_steps": int("$GA"),
    "trajectory_grouping": "length",
    "learning_rate": float("$LR"),
    "save_steps": int("$SAVE_STEPS"),
    "save_total_limit": int("$SAVE_TOTAL_LIMIT"),
    "max_seconds": int("$MAX_SECONDS"),
    **({"graceful_stop_seconds": int("$GRACEFUL_STOP_SECONDS")} if "$GRACEFUL_STOP_SECONDS" else {}),
    "lora_rank": int("$RANK"),
    "lora_alpha": int("$ALPHA"),
    "lora_dropout": 0.0,
    "lora_target_modules": targets,
    "attn_implementation": "sdpa",
    "require_fast_kernels": True,
    "gradient_checkpointing": "$GRAD_CKPT" == "1",
    "dataloader_num_workers": int("$WORKERS"),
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
    "min_lr_ratio": 0.2,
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

if [ "$NGPU" -gt 1 ]; then
    LAUNCH=("$TRAIN_PY" -m torch.distributed.run --standalone --nproc_per_node "$NGPU" scripts/train_sft.py --config "$CFG" --execute "${RESUME_ARGS[@]+"${RESUME_ARGS[@]}"}")
else
    LAUNCH=("$TRAIN_PY" scripts/train_sft.py --config "$CFG" --execute "${RESUME_ARGS[@]+"${RESUME_ARGS[@]}"}")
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
    "${LAUNCH[@]}"

echo "[$(date -u +%H:%M:%SZ)] Stage 1 training complete: $WORK/runs/$RUN_ID"
