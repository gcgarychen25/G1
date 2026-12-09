#!/usr/bin/env bash
#SBATCH --job-name=g1-qwen4-sft
#SBATCH --account=YOUR_NERSC_GPU_ACCOUNT
#SBATCH --constraint=gpu&hbm80g
#SBATCH --qos=regular
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=128
#SBATCH --time=06:00:00
#SBATCH --no-requeue
#SBATCH --output=/pscratch/sd/u/YOUR_NERSC_USER/g1-qwen4/logs/slurm-qwen4-sft-%j.log
#
# Perlmutter 4x A100-80GB FSDP2 + 41GB PLE CPU Offload LoRA SFT Launcher for Qwen/Qwen4-35B-A3B.
# Launches `torchrun --nproc_per_node=4 -m g1.training.qwen4_moe.sft_trainer` inside podman-hpc
# with:
#   - 2-Epoch LoRA SFT + 0.25 / 0.5 / 1.0 / 2.0 epoch Entropy Audit checkpoints
#   - Strictly frozen MoE Router Gate (mlp.gate) & Vision Encoder (LoRA Without Regret)
#   - `graceful_stop_seconds` + automatic lossless multi-chunk checkpoint resume
#   - 1s GPU HBM/util telemetry + 5s host-RAM telemetry (< 220 GB / 256 GB PLE ceiling)
#   - Isolated per-job `/tmp` JIT caches (eliminates GPFS flock stalls)
#
# Usage examples:
#   sbatch scripts/eval/qwen4_moe/run_qwen4_sft.sbatch
#   sbatch --qos=debug --time=00:30:00 --export=ALL,RUN_ID=qwen4-sft-smoke,MAX_STEPS=8 scripts/eval/qwen4_moe/run_qwen4_sft.sbatch
#   sbatch --export=ALL,RUN_ID=qwen4-35b-sft-2ep,RESUME_FROM=/pscratch/.../latest_checkpoint scripts/eval/qwen4_moe/run_qwen4_sft.sbatch
set -euo pipefail

WORK_ROOT="${WORK_ROOT:-/pscratch/sd/u/YOUR_NERSC_USER/g1-qwen4}"
TRAIN_IMAGE="${TRAIN_IMAGE:-docker.io/vllm/vllm-openai:qwen4}"
TRAIN_VENV="${TRAIN_VENV:-$WORK_ROOT/train-venv}"
TRAIN_SITE_PACKAGES="${TRAIN_SITE_PACKAGES:-}"
MODEL_PATH="${MODEL_PATH:-$WORK_ROOT/models/Qwen4-35B-A3B}"
EXPORT_DIR="${EXPORT_DIR:-/pscratch/sd/u/YOUR_NERSC_USER/g1-stage1-data/export-gpt55-5k-reasoning}"
EXPORT_JSONL="${EXPORT_JSONL:-$EXPORT_DIR/train.jsonl}"
EXPORT_MANIFEST="${EXPORT_MANIFEST:-$EXPORT_DIR/train.jsonl.manifest.json}"

RUN_ID="${RUN_ID:-qwen4-35b-sft-2ep}"
OUT_DIR="${OUT_DIR:-$WORK_ROOT/sft/$RUN_ID}"
JOB_TAG="${SLURM_JOB_ID:-interactive-$(date -u +%Y%m%dT%H%M%SZ)}"

# Core MoE LoRA SFT hyperparameters (override via --export=ALL,KEY=VAL)
LORA_PROFILE="${LORA_PROFILE:-all_linear_moe}"   # shared_backbone | all_linear_moe
LORA_RANK="${LORA_RANK:-32}"                     # 64 for shared_backbone; 16-32 for all_linear_moe
LORA_ALPHA="${LORA_ALPHA:-64}"                   # 128 for shared_backbone; 32-64 for all_linear_moe
LORA_DROPOUT="${LORA_DROPOUT:-0.0}"
EPOCHS="${EPOCHS:-2}"
MAX_STEPS="${MAX_STEPS:-0}"
MBS="${MBS:-1}"
GBS="${GBS:-32}"
LR="${LR:-1e-4}"
MIN_LR_RATIO="${MIN_LR_RATIO:-0.1}"
WARMUP_RATIO="${WARMUP_RATIO:-0.05}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.01}"
ADAM_BETA1="${ADAM_BETA1:-0.9}"
ADAM_BETA2="${ADAM_BETA2:-0.95}"
MAX_GRAD_NORM="${MAX_GRAD_NORM:-1.0}"
MAX_LENGTH="${MAX_LENGTH:-32768}"
SEED="${SEED:-42}"
NUM_WORKERS="${NUM_WORKERS:-4}"
PLE_CPU_OFFLOAD="${PLE_CPU_OFFLOAD:-1}"
GRAD_CKPT="${GRAD_CKPT:-1}"

# Stage 7C Entropy Audit checkpoints + lossless Slurm chunk handoff
AUDIT_EPOCHS="${AUDIT_EPOCHS:-0.25,0.5,1.0,2.0}"
SAVE_STEPS="${SAVE_STEPS:-40}"
GRACEFUL_STOP_SECONDS="${GRACEFUL_STOP_SECONDS:-20400}"  # 5h40m inside 6h00m wall cap
RESUME_FROM="${RESUME_FROM:-}"
AUTO_RESUME="${AUTO_RESUME:-1}"
HOST_RSS_CAP_GB="${HOST_RSS_CAP_GB:-220}"

# Resolve repository root reliably across both `sbatch` (spooled script) and interactive `salloc`.
if [[ -z "${REPO_DIR:-}" ]]; then
    SCRIPT_CAND="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." 2>/dev/null && pwd || true)"
    if [[ -n "${SLURM_SUBMIT_DIR:-}" && -f "${SLURM_SUBMIT_DIR}/scripts/eval/qwen4_moe/run_qwen4_sft.sbatch" ]]; then
        REPO_DIR="${SLURM_SUBMIT_DIR}"
    elif [[ -n "${SCRIPT_CAND}" && -f "${SCRIPT_CAND}/scripts/eval/qwen4_moe/run_qwen4_sft.sbatch" ]]; then
        REPO_DIR="${SCRIPT_CAND}"
    elif [[ -f "$WORK_ROOT/G1/scripts/eval/qwen4_moe/run_qwen4_sft.sbatch" ]]; then
        REPO_DIR="$WORK_ROOT/G1"
    else
        echo "ERROR: Could not locate G1 repository root. Set REPO_DIR explicitly." >&2
        exit 1
    fi
fi

if [[ -z "${TRAIN_PY:-}" ]]; then
    if [[ -x "$TRAIN_VENV/bin/python" ]]; then
        TRAIN_PY="$TRAIN_VENV/bin/python"
    else
        TRAIN_PY="python3"
    fi
fi

TRAIN_PYTHONPATH="$REPO_DIR"
if [[ -n "$TRAIN_SITE_PACKAGES" ]]; then
    TRAIN_PYTHONPATH="${TRAIN_SITE_PACKAGES}:${TRAIN_PYTHONPATH}"
fi

# Auto-detect lossless resume checkpoint when AUTO_RESUME=1 and RESUME_FROM is unset
if [[ -z "$RESUME_FROM" && "$AUTO_RESUME" == "1" && -d "$OUT_DIR/latest_checkpoint" ]]; then
    RESUME_FROM="$OUT_DIR/latest_checkpoint"
fi

mkdir -p "$WORK_ROOT/logs" "$OUT_DIR"

NGPU=$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l | tr -d ' ')
GA="${GA:-$((GBS / (NGPU * MBS)))}"
if (( GA < 1 )); then
    GA=1
fi

echo "========================================================================"
echo "[$(date -u +%H:%M:%SZ)] Qwen4-35B-A3B FSDP2 + PLE LoRA SFT"
echo "  Node:          $(hostname -s)"
echo "  Job Tag:       ${JOB_TAG}"
echo "  NGPU:          ${NGPU} (MBS=${MBS}, GA=${GA}, GBS=$((NGPU * MBS * GA)))"
echo "  Repo:          ${REPO_DIR}"
echo "  Train Image:   ${TRAIN_IMAGE}"
echo "  Train Python:  ${TRAIN_PY}"
echo "  Model:         ${MODEL_PATH}"
echo "  Export JSONL:  ${EXPORT_JSONL}"
echo "  Run ID:        ${RUN_ID}"
echo "  Output Dir:    ${OUT_DIR}"
echo "  LoRA:          profile=${LORA_PROFILE} r=${LORA_RANK} alpha=${LORA_ALPHA} dropout=${LORA_DROPOUT}"
echo "  Schedule:      epochs=${EPOCHS} max_steps=${MAX_STEPS} lr=${LR} warmup=${WARMUP_RATIO} audit_epochs=${AUDIT_EPOCHS}"
echo "  Checkpointing: save_steps=${SAVE_STEPS} graceful_stop_s=${GRACEFUL_STOP_SECONDS} resume=${RESUME_FROM:-none}"
echo "  PLE Offload:   ${PLE_CPU_OFFLOAD} | Grad Ckpt: ${GRAD_CKPT} | Max Len: ${MAX_LENGTH}"
echo "========================================================================"

nvidia-smi --query-gpu=index,name,memory.total,memory.used,driver_version --format=csv \
    | tee "$OUT_DIR/gpu-device-${JOB_TAG}.csv"
free -h || true

MOUNT_ARGS=(-v /pscratch/sd/u/YOUR_NERSC_USER:/pscratch/sd/u/YOUR_NERSC_USER)
if [[ "$REPO_DIR" != /pscratch/sd/u/YOUR_NERSC_USER && "$REPO_DIR" != /pscratch/sd/u/YOUR_NERSC_USER/* ]]; then
    MOUNT_ARGS+=(-v "$REPO_DIR:$REPO_DIR")
fi

# Isolated per-job `/tmp` JIT caches (prevents Perlmutter GPFS flock contention)
CACHE_DIR="/tmp/qwen4-sft-${JOB_TAG}"
mkdir -p "$CACHE_DIR/vllm" "$CACHE_DIR/inductor" "$CACHE_DIR/triton" "$CACHE_DIR/flashinfer" "$CACHE_DIR/xdg/torch/kernels" "$CACHE_DIR/tmp"

# 1s GPU telemetry + 5s host RAM telemetry
GPU_CSV="$OUT_DIR/gpu-telemetry-${JOB_TAG}.csv"
RAM_CSV="$OUT_DIR/host-ram-${JOB_TAG}.csv"

nvidia-smi --query-gpu=timestamp,index,utilization.gpu,utilization.memory,memory.used,memory.free,power.draw \
    --format=csv,nounits -l 1 > "$GPU_CSV" &
SMI_PID=$!

(
    echo "timestamp_utc,mem_total_mib,mem_used_mib,mem_available_mib"
    while true; do
        ts=$(date -u +%Y-%m-%dT%H:%M:%SZ)
        read -r tot used avail < <(free -m | awk '/^Mem:/ {print $2, $3, $7}')
        echo "${ts},${tot},${used},${avail}"
        sleep 5
    done
) > "$RAM_CSV" &
RAM_PID=$!

cleanup() {
    local rc=$?
    set +e
    kill "$SMI_PID" "$RAM_PID" 2>/dev/null || true
    wait "$SMI_PID" "$RAM_PID" 2>/dev/null || true
    if [[ -s "$GPU_CSV" ]]; then
        awk -F',' 'NR>1 {
            gsub(/^[ \t]+|[ \t]+$/, "", $5);
            if ($5+0 > max_hbm) max_hbm = $5+0;
        } END {
            printf "[Telemetry] Peak GPU HBM: %.0f MiB (%.2f GiB / 80.00 GiB)\n", max_hbm, max_hbm/1024.0;
        }' "$GPU_CSV" || true
    fi
    if [[ -s "$RAM_CSV" ]]; then
        awk -F',' -v cap="$HOST_RSS_CAP_GB" 'NR>1 {
            if ($3+0 > max_ram) max_ram = $3+0;
            tot = $2+0;
        } END {
            gb = max_ram / 1024.0;
            tot_gb = tot / 1024.0;
            status = (gb < cap) ? "PASS" : "WARN_EXCEEDS_CAP";
            printf "[Telemetry] Peak Node Host RAM: %.2f GB / %.2f GB (cap < %s GB => %s)\n", gb, tot_gb, cap, status;
        }' "$RAM_CSV" || true
    fi
    if [[ "${KEEP_TMP_CACHES:-0}" != "1" && "$CACHE_DIR" == /tmp/* ]]; then
        rm -rf "$CACHE_DIR" 2>/dev/null || true
    fi
    echo "[$(date -u +%H:%M:%SZ)] Qwen4 SFT launcher exit (rc=${rc})."
    exit "$rc"
}
trap cleanup EXIT
trap 'exit 143' TERM INT HUP

TRAIN_ARGS=(
    --model-path "$MODEL_PATH"
    --train-jsonl "$EXPORT_JSONL"
    --output-dir "$OUT_DIR"
    --lora-profile "$LORA_PROFILE"
    --lora-r "$LORA_RANK"
    --lora-alpha "$LORA_ALPHA"
    --lora-dropout "$LORA_DROPOUT"
    --num-epochs "$EPOCHS"
    --max-steps "$MAX_STEPS"
    --microbatch-size "$MBS"
    --gradient-accumulation-steps "$GA"
    --learning-rate "$LR"
    --min-lr-ratio "$MIN_LR_RATIO"
    --warmup-ratio "$WARMUP_RATIO"
    --weight-decay "$WEIGHT_DECAY"
    --adam-beta1 "$ADAM_BETA1"
    --adam-beta2 "$ADAM_BETA2"
    --max-grad-norm "$MAX_GRAD_NORM"
    --max-seq-len "$MAX_LENGTH"
    --seed "$SEED"
    --entropy-audit-fractions "$AUDIT_EPOCHS"
    --save-steps "$SAVE_STEPS"
    --graceful-stop-seconds "$GRACEFUL_STOP_SECONDS"
    --max-seconds "$((GRACEFUL_STOP_SECONDS + 900))"
    --host-ram-gb 256
)

if [[ "$GRAD_CKPT" == "0" ]]; then
    TRAIN_ARGS+=(--no-grad-ckpt)
fi
if [[ -n "$RESUME_FROM" ]]; then
    if [[ -d "$RESUME_FROM/adapter" ]]; then
        TRAIN_ARGS+=(--init-adapter "$RESUME_FROM/adapter")
    elif [[ -f "$RESUME_FROM/adapter_model.safetensors" ]]; then
        TRAIN_ARGS+=(--init-adapter "$RESUME_FROM")
    fi
    if [[ -f "$RESUME_FROM/optimizer.pt" ]]; then
        TRAIN_ARGS+=(--init-optimizer "$RESUME_FROM/optimizer.pt")
    fi
    if [[ -f "$RESUME_FROM/resume_state.json" ]]; then
        RESUME_STEP=$(python3 -c 'import json,sys; print(int(json.load(open(sys.argv[1])).get("completed_steps", 0)))' "$RESUME_FROM/resume_state.json" 2>/dev/null || echo 0)
        if (( RESUME_STEP > 0 )); then
            TRAIN_ARGS+=(--resume-step "$RESUME_STEP")
            echo "[$(date -u +%H:%M:%SZ)] Lossless resume detected: resuming after completed_steps=${RESUME_STEP}"
        fi
    fi
fi

# Note: docker.io/vllm/vllm-openai:qwen4 defines ENTRYPOINT ["vllm"], so --entrypoint "" is mandatory.
podman-hpc run --rm --gpu --net=host --ipc=host --entrypoint "" \
    "${MOUNT_ARGS[@]}" \
    -v "$CACHE_DIR:$CACHE_DIR" \
    -w "$REPO_DIR" \
    -e PYTHONPATH="$TRAIN_PYTHONPATH" \
    -e HOME="$CACHE_DIR" \
    -e XDG_CACHE_HOME="$CACHE_DIR/xdg" \
    -e VLLM_CACHE_ROOT="$CACHE_DIR/vllm" \
    -e TORCHINDUCTOR_CACHE_DIR="$CACHE_DIR/inductor" \
    -e TRITON_CACHE_DIR="$CACHE_DIR/triton" \
    -e FLASHINFER_WORKSPACE_BASE="$CACHE_DIR/flashinfer" \
    -e TMPDIR="$CACHE_DIR/tmp" \
    -e HF_HUB_OFFLINE=1 \
    -e TRANSFORMERS_OFFLINE=1 \
    -e USE_HUB_KERNELS=0 \
    -e VLLM_NO_USAGE_STATS=1 \
    -e TOKENIZERS_PARALLELISM=false \
    -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    -e TORCH_NCCL_ASYNC_ERROR_HANDLING=1 \
    -e OMP_NUM_THREADS=4 \
    -e PYTHONUNBUFFERED=1 \
    -e SLURM_JOB_ID="${JOB_TAG}" \
    "$TRAIN_IMAGE" \
    "$TRAIN_PY" -m torch.distributed.run \
        --standalone \
        --nproc_per_node="$NGPU" \
        -m g1.training.qwen4_moe.sft_trainer \
        "${TRAIN_ARGS[@]}" \
        "$@"

echo "========================================================================"
echo "[$(date -u +%H:%M:%SZ)] Qwen4-35B-A3B SFT complete -> ${OUT_DIR}"
echo "========================================================================"
