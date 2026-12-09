#!/usr/bin/env bash
#SBATCH --job-name=g1-qwen4-rl-wave
#SBATCH --account=YOUR_NERSC_GPU_ACCOUNT
#SBATCH --constraint=gpu&hbm80g
#SBATCH --qos=regular
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=128
#SBATCH --time=01:30:00
#SBATCH --no-requeue
#SBATCH --output=/pscratch/sd/u/YOUR_NERSC_USER/g1-qwen4/logs/slurm-qwen4-rl-wave-%j.log
#
# Perlmutter 4x A100-80GB FSDP2 + 41GB PLE CPU Offload Online MoE RL Burst Learner
# for Qwen/Qwen4-35B-A3B (`g1.training.qwen4_moe.rl_learner`):
#   - Supports GSPO / CISPO + Score Centering (MTP k=3 ON) and R3 routing replay (MTP OFF)
#   - Exact `prompt_token_ids` + `output_token_ids` pass-through (zero re-tokenization drift)
#   - Persistent AdamW state across RL waves (`INIT_OPTIM` -> `OUT_OPTIM`)
#   - Atomic flat vLLM LoRA export (`adapter_model.safetensors` + `adapter_config.json`)
#     ready for 0-second hot-swap on M1 (`ACTIVE_ADAPTER_FILE`)
#   - 1s GPU telemetry + 5s host-RAM telemetry + isolated `/tmp` JIT caches
#
# Usage examples:
#   sbatch --export=ALL,WAVE_TAG=7b3_gspo,RL_ALGO=gspo,JOINED_JSONL=/pscratch/.../joined.jsonl \
#       scripts/eval/qwen4_moe/run_qwen4_rl_wave.sbatch
#   sbatch --export=ALL,WAVE_TAG=7b3_r3,RL_ALGO=r3,ENABLE_R3_ROUTING_REPLAY=1,JOINED_JSONL=/pscratch/.../joined-r3.jsonl \
#       scripts/eval/qwen4_moe/run_qwen4_rl_wave.sbatch
set -euo pipefail

WORK_ROOT="${WORK_ROOT:-/pscratch/sd/u/YOUR_NERSC_USER/g1-qwen4}"
TRAIN_IMAGE="${TRAIN_IMAGE:-docker.io/vllm/vllm-openai:qwen4}"
TRAIN_VENV="${TRAIN_VENV:-$WORK_ROOT/train-venv}"
TRAIN_SITE_PACKAGES="${TRAIN_SITE_PACKAGES:-}"
MODEL_PATH="${MODEL_PATH:-$WORK_ROOT/models/Qwen4-35B-A3B}"

WAVE_TAG="${WAVE_TAG:-wave_01}"
JOINED_JSONL="${JOINED_JSONL:?Set JOINED_JSONL to joined RL wave episodes JSONL}"
IMAGES_DIR="${IMAGES_DIR:-$WORK_ROOT/rl/capture/images}"
INIT_ADAPTER="${INIT_ADAPTER:-}"   # Empty => Direct Zero-RL from Base with fresh LoRA init
REF_ADAPTER="${REF_ADAPTER:-}"     # Optional frozen SFT reference adapter for Schulman k3 KL
OUT_ADAPTER_DIR="${OUT_ADAPTER_DIR:-$WORK_ROOT/rl/adapters/${WAVE_TAG}}"
OUT_SUMMARY="${OUT_SUMMARY:-$WORK_ROOT/rl/waves/${WAVE_TAG}/learner-summary.json}"
INIT_OPTIM="${INIT_OPTIM:-}"
OUT_OPTIM="${OUT_OPTIM:-$WORK_ROOT/rl/optim/${WAVE_TAG}}"
ACTIVE_ADAPTER_FILE="${ACTIVE_ADAPTER_FILE:-}"  # Optional: atomically triggers 0s hot-swap on M1

JOB_TAG="${SLURM_JOB_ID:-interactive-$(date -u +%Y%m%dT%H%M%SZ)}"

# MoE RL objective & stabilizer configuration
RL_ALGO="${RL_ALGO:-gspo}"                      # gspo | cispo | r3
case "$RL_ALGO" in
    gspo|cispo|r3) ;;
    *)
        echo "ERROR: Invalid RL_ALGO='${RL_ALGO}'. Must be one of: gspo, cispo, r3." >&2
        exit 2
        ;;
esac
SCORE_CENTERING="${SCORE_CENTERING:-1}"
ENABLE_R3_ROUTING_REPLAY="${ENABLE_R3_ROUTING_REPLAY:-0}"
if [[ "$RL_ALGO" == "r3" ]]; then
    ENABLE_R3_ROUTING_REPLAY="1"
fi
USE_EXACT_PROMPT_TOKEN_IDS="${USE_EXACT_PROMPT_TOKEN_IDS:-1}"

LORA_PROFILE="${LORA_PROFILE:-all_linear_moe}"  # shared_backbone | all_linear_moe
LORA_RANK="${LORA_RANK:-32}"
LORA_ALPHA="${LORA_ALPHA:-64}"
LR="${LR:-2e-5}"
ADAM_BETA1="${ADAM_BETA1:-0.9}"
ADAM_BETA2="${ADAM_BETA2:-0.98}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.01}"
PPO_EPOCHS="${PPO_EPOCHS:-1}"
TASKS_PER_STEP="${TASKS_PER_STEP:-2}"
BETA_KL="${BETA_KL:-0.002}"
EPS_LOW="${EPS_LOW:-0.20}"
EPS_HIGH="${EPS_HIGH:-0.28}"
TIS_CAP="${TIS_CAP:-2.0}"
ADV_MODE="${ADV_MODE:-grpo_std}"                # grpo_std | rloo | dr_grpo
LOSS_NORM_MODE="${LOSS_NORM_MODE:-trajectory_mean}"  # 1/L trajectory normalization
MAX_GRAD_NORM="${MAX_GRAD_NORM:-0.5}"
MAX_ENGINE_LOGP_DRIFT="${MAX_ENGINE_LOGP_DRIFT:-0.25}"
MAX_TURNS_PER_EPISODE="${MAX_TURNS_PER_EPISODE:-30}"
SEED="${SEED:-42}"
PLE_CPU_OFFLOAD="${PLE_CPU_OFFLOAD:-1}"
GRAD_CKPT="${GRAD_CKPT:-1}"
HOST_RSS_CAP_GB="${HOST_RSS_CAP_GB:-220}"

# Resolve repository root reliably across both `sbatch` (spooled script) and interactive `salloc`.
if [[ -z "${REPO_DIR:-}" ]]; then
    SCRIPT_CAND="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." 2>/dev/null && pwd || true)"
    if [[ -n "${SLURM_SUBMIT_DIR:-}" && -f "${SLURM_SUBMIT_DIR}/scripts/eval/qwen4_moe/run_qwen4_rl_wave.sbatch" ]]; then
        REPO_DIR="${SLURM_SUBMIT_DIR}"
    elif [[ -n "${SCRIPT_CAND}" && -f "${SCRIPT_CAND}/scripts/eval/qwen4_moe/run_qwen4_rl_wave.sbatch" ]]; then
        REPO_DIR="${SCRIPT_CAND}"
    elif [[ -f "$WORK_ROOT/G1/scripts/eval/qwen4_moe/run_qwen4_rl_wave.sbatch" ]]; then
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

SUMMARY_DIR="$(dirname "$OUT_SUMMARY")"
mkdir -p "$WORK_ROOT/logs" "$(dirname "$OUT_ADAPTER_DIR")" "$SUMMARY_DIR" "$(dirname "$OUT_OPTIM")"

NGPU=$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l | tr -d ' ')

echo "========================================================================"
echo "[$(date -u +%H:%M:%SZ)] Qwen4-35B-A3B Online MoE RL Burst Learner (${WAVE_TAG})"
echo "  Node:             $(hostname -s)"
echo "  Job Tag:          ${JOB_TAG}"
echo "  NGPU:             ${NGPU}"
echo "  Repo:             ${REPO_DIR}"
echo "  Train Image:      ${TRAIN_IMAGE}"
echo "  Train Python:     ${TRAIN_PY}"
echo "  Model:            ${MODEL_PATH}"
echo "  Joined JSONL:     ${JOINED_JSONL}"
echo "  Images Dir:       ${IMAGES_DIR}"
echo "  Init Adapter:     ${INIT_ADAPTER:-<base_zero_rl>}"
echo "  Ref Adapter:      ${REF_ADAPTER:-<frozen_base>}"
echo "  Out Adapter:      ${OUT_ADAPTER_DIR}"
echo "  Init -> Out Opt:  ${INIT_OPTIM:-none} -> ${OUT_OPTIM}"
echo "  RL Stabilizer:    algo=${RL_ALGO} score_centering=${SCORE_CENTERING} r3_replay=${ENABLE_R3_ROUTING_REPLAY} exact_prompt_ids=${USE_EXACT_PROMPT_TOKEN_IDS}"
echo "  Hyperparams:      lr=${LR} beta2=${ADAM_BETA2} wd=${WEIGHT_DECAY} epochs=${PPO_EPOCHS} tasks/step=${TASKS_PER_STEP} beta_kl=${BETA_KL} tis_cap=${TIS_CAP} drift_cap=${MAX_ENGINE_LOGP_DRIFT}"
echo "  LoRA Profile:     ${LORA_PROFILE} (r=${LORA_RANK}, alpha=${LORA_ALPHA}) | PLE Offload=${PLE_CPU_OFFLOAD}"
echo "========================================================================"

nvidia-smi --query-gpu=index,name,memory.total,memory.used,driver_version --format=csv \
    | tee "$SUMMARY_DIR/gpu-device-${JOB_TAG}.csv"
free -h || true

MOUNT_ARGS=(-v /pscratch/sd/u/YOUR_NERSC_USER:/pscratch/sd/u/YOUR_NERSC_USER)
if [[ "$REPO_DIR" != /pscratch/sd/u/YOUR_NERSC_USER && "$REPO_DIR" != /pscratch/sd/u/YOUR_NERSC_USER/* ]]; then
    MOUNT_ARGS+=(-v "$REPO_DIR:$REPO_DIR")
fi

# Isolated per-job `/tmp` JIT caches
CACHE_DIR="/tmp/qwen4-rl-${WAVE_TAG}-${JOB_TAG}"
mkdir -p "$CACHE_DIR/vllm" "$CACHE_DIR/inductor" "$CACHE_DIR/triton" "$CACHE_DIR/flashinfer" "$CACHE_DIR/xdg/torch/kernels" "$CACHE_DIR/tmp"

# 1s GPU telemetry + 5s host RAM telemetry
GPU_CSV="$SUMMARY_DIR/learner-gpu-${JOB_TAG}.csv"
RAM_CSV="$SUMMARY_DIR/learner-ram-${JOB_TAG}.csv"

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
    echo "[$(date -u +%H:%M:%SZ)] Qwen4 RL burst learner exit (rc=${rc})."
    exit "$rc"
}
trap cleanup EXIT
trap 'exit 143' TERM INT HUP

POLICY_LOSS_MODE="${POLICY_LOSS_MODE:-}"
TIM_CORRECTION_MODE="${TIM_CORRECTION_MODE:-}"
if [[ -z "$POLICY_LOSS_MODE" ]]; then
    if [[ "$RL_ALGO" == "r3" ]]; then
        POLICY_LOSS_MODE="gspo"
    else
        POLICY_LOSS_MODE="$RL_ALGO"
    fi
fi
if [[ -z "$TIM_CORRECTION_MODE" ]]; then
    if [[ "$ENABLE_R3_ROUTING_REPLAY" == "1" ]]; then
        TIM_CORRECTION_MODE="r3"
    elif [[ "$SCORE_CENTERING" == "1" ]]; then
        TIM_CORRECTION_MODE="score_centering"
    else
        TIM_CORRECTION_MODE="tis"
    fi
fi
FORMAT_REWARD_WEIGHT="${FORMAT_REWARD_WEIGHT:-0.0}"

RL_ARGS=(
    --model-path "$MODEL_PATH"
    --joined-jsonl "$JOINED_JSONL"
    --images-dir "$IMAGES_DIR"
    --output-adapter-dir "$OUT_ADAPTER_DIR"
    --out-summary "$OUT_SUMMARY"
    --policy-loss-mode "$POLICY_LOSS_MODE"
    --tim-correction-mode "$TIM_CORRECTION_MODE"
    --lora-profile "$LORA_PROFILE"
    --lora-r "$LORA_RANK"
    --lora-alpha "$LORA_ALPHA"
    --lr "$LR"
    --adam-beta1 "$ADAM_BETA1"
    --adam-beta2 "$ADAM_BETA2"
    --weight-decay "$WEIGHT_DECAY"
    --ppo-epochs "$PPO_EPOCHS"
    --tasks-per-step "$TASKS_PER_STEP"
    --beta-kl "$BETA_KL"
    --eps-low "$EPS_LOW"
    --eps-high "$EPS_HIGH"
    --tis-cap "$TIS_CAP"
    --advantage-mode "$ADV_MODE"
    --loss-norm-mode "$LOSS_NORM_MODE"
    --format-reward-weight "$FORMAT_REWARD_WEIGHT"
    --max-grad-norm "$MAX_GRAD_NORM"
    --max-engine-logp-drift "$MAX_ENGINE_LOGP_DRIFT"
    --max-turns-per-episode "$MAX_TURNS_PER_EPISODE"
    --host-ram-gb 256
    --seed "$SEED"
)

if [[ -n "$INIT_ADAPTER" ]]; then
    RL_ARGS+=(--init-adapter "$INIT_ADAPTER")
fi
if [[ -n "$REF_ADAPTER" ]]; then
    RL_ARGS+=(--ref-adapter "$REF_ADAPTER")
fi
if [[ -n "$INIT_OPTIM" ]]; then
    RL_ARGS+=(--init-optimizer "$INIT_OPTIM")
fi
if [[ -n "$OUT_OPTIM" ]]; then
    RL_ARGS+=(--output-optimizer "$OUT_OPTIM")
fi
if [[ "$GRAD_CKPT" == "0" ]]; then
    RL_ARGS+=(--no-grad-ckpt)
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
        -m g1.training.qwen4_moe.rl_learner \
        "${RL_ARGS[@]}" \
        "$@"

# Verify atomic flat vLLM LoRA export integrity before exposing to M1 0s hot-swap
if [[ ! -s "$OUT_ADAPTER_DIR/adapter_model.safetensors" || ! -s "$OUT_ADAPTER_DIR/adapter_config.json" ]]; then
    echo "ERROR: Atomic flat vLLM LoRA export incomplete at ${OUT_ADAPTER_DIR}" >&2
    ls -la "$OUT_ADAPTER_DIR" 2>&1 || true
    exit 1
fi
if [[ ! -s "$OUT_SUMMARY" ]]; then
    echo "ERROR: Learner summary JSON missing at ${OUT_SUMMARY}" >&2
    exit 1
fi

if [[ -n "$ACTIVE_ADAPTER_FILE" ]]; then
    TMP_PTR="${ACTIVE_ADAPTER_FILE}.tmp.${JOB_TAG}"
    printf '%s=%s\n' "$WAVE_TAG" "$OUT_ADAPTER_DIR" > "$TMP_PTR"
    mv -f "$TMP_PTR" "$ACTIVE_ADAPTER_FILE"
    echo "[$(date -u +%H:%M:%SZ)] Atomically updated 0s M1 hot-swap pointer: ${ACTIVE_ADAPTER_FILE} -> ${WAVE_TAG}=${OUT_ADAPTER_DIR}"
fi

echo "========================================================================"
echo "[$(date -u +%H:%M:%SZ)] Qwen4-35B-A3B RL Wave (${WAVE_TAG}) COMPLETE!"
echo "  Exported vLLM LoRA: ${OUT_ADAPTER_DIR}"
echo "  Persistent AdamW:   ${OUT_OPTIM}"
echo "  Wave Summary JSON:  ${OUT_SUMMARY}"
echo "========================================================================"
