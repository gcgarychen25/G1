#!/usr/bin/env bash
#SBATCH --job-name=g1-qwen4-qad
#SBATCH --account=YOUR_NERSC_GPU_ACCOUNT
#SBATCH --constraint=gpu&hbm80g
#SBATCH --qos=regular
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=128
#SBATCH --time=02:00:00
#SBATCH --no-requeue
#SBATCH --output=/pscratch/sd/u/YOUR_NERSC_USER/g1-qwen4/logs/slurm-qwen4-qad-%j.log
#
# Perlmutter 4x A100-80GB Stage 8 Mixed-Precision 4-Bit On-Policy QAD Trainer & Exporter
# for Qwen/Qwen4-35B-A3B (`g1.training.qad.qad_trainer`):
#   - Supports all 3 Stage 8 arms:
#       * ARM=ptq_eval       (0 training steps, direct bit-exact W4A16 export)
#       * ARM=static_qad     (off-policy BF16 RL trajectories + Top-64 JSD_0.5 / Reverse-KL)
#       * ARM=on_policy_qad  (OPD-QAD on 4-bit student rollouts + frozen BF16 RL Champion teacher)
#   - Two-pass VRAM architecture (Pass 0 caches TeacherTopKTargets to CPU/disk, then frees
#     the 72.7 GB BF16 teacher before Pass 1 loads the 4-bit fake-quantized student)
#   - Locked W4A16 mixed-precision grid (group_size in {64, 128}, affine symmetric=False):
#       * Quantizes ONLY routed MoE experts (2D linear & fused 3D Qwen4MoeTextExperts)
#       * Preserves Vision, MoE Router Gate, DeltaNet, QSA, Shared Expert, lm_head in BF16
#   - 0-ULP train-to-export checkpoint (`model.safetensors` + `quant_manifest.json`)
#     compatible with vLLM Marlin W4A16 and Apple Silicon MLX 4-bit
#   - 1s GPU telemetry + 5s host-RAM telemetry + isolated `/tmp` JIT caches
#
# Usage examples:
#   sbatch --export=ALL,ARM=ptq_eval,GROUP_SIZE=64,QAD_TAG=stage8_ptq_g64 \
#       scripts/eval/qwen4_moe/run_qwen4_qad.sbatch
#   sbatch --export=ALL,ARM=static_qad,DISTILL_LOSS=jsd_0.5,TRAJECTORIES_JSONL=/pscratch/.../bf16_rl.jsonl \
#       scripts/eval/qwen4_moe/run_qwen4_qad.sbatch
#   sbatch --export=ALL,ARM=on_policy_qad,DISTILL_LOSS=reverse_kl,TRAJECTORIES_JSONL=/pscratch/.../w4_rollouts.jsonl \
#       scripts/eval/qwen4_moe/run_qwen4_qad.sbatch
set -euo pipefail

WORK_ROOT="${WORK_ROOT:-/pscratch/sd/u/YOUR_NERSC_USER/g1-qwen4}"
TRAIN_IMAGE="${TRAIN_IMAGE:-docker.io/vllm/vllm-openai:qwen4}"
TRAIN_VENV="${TRAIN_VENV:-$WORK_ROOT/train-venv}"
TRAIN_SITE_PACKAGES="${TRAIN_SITE_PACKAGES:-}"
MODEL_PATH="${MODEL_PATH:-$WORK_ROOT/models/Qwen4-35B-A3B}"
TEACHER_MODEL_PATH="${TEACHER_MODEL_PATH:-$MODEL_PATH}"
TEACHER_ADAPTER="${TEACHER_ADAPTER:-}"
PLE_CACHE_PATH="${PLE_CACHE_PATH:-$WORK_ROOT/models/ple-cache-bf16.bin}"

# Stage 8 arm, distillation objective, and W4A16 quantization grid
ARM="${ARM:-on_policy_qad}"                 # ptq_eval | static_qad | on_policy_qad
case "$ARM" in
    ptq_eval|static_qad|on_policy_qad) ;;
    *)
        echo "ERROR: Invalid ARM='${ARM}'. Must be one of: ptq_eval, static_qad, on_policy_qad." >&2
        exit 2
        ;;
esac

DISTILL_LOSS="${DISTILL_LOSS:-reverse_kl}"  # reverse_kl | jsd_0.5 | hybrid_rkl_jsd
case "$DISTILL_LOSS" in
    reverse_kl|jsd_0.5|hybrid_rkl_jsd) ;;
    *)
        echo "ERROR: Invalid DISTILL_LOSS='${DISTILL_LOSS}'. Must be one of: reverse_kl, jsd_0.5, hybrid_rkl_jsd." >&2
        exit 2
        ;;
esac

GROUP_SIZE="${GROUP_SIZE:-64}"              # 64 | 128
case "$GROUP_SIZE" in
    64|128) ;;
    *)
        echo "ERROR: Invalid GROUP_SIZE='${GROUP_SIZE}'. Must be 64 or 128." >&2
        exit 2
        ;;
esac

DRY_RUN="${DRY_RUN:-0}"
QAD_TAG="${QAD_TAG:-stage8_${ARM}_${DISTILL_LOSS}_g${GROUP_SIZE}}"
TRAJECTORIES_JSONL="${TRAJECTORIES_JSONL:-}"
IMAGES_DIR="${IMAGES_DIR:-}"
if [[ "$ARM" != "ptq_eval" && "$DRY_RUN" != "1" && -z "$TRAJECTORIES_JSONL" ]]; then
    echo "ERROR: ARM='${ARM}' requires TRAJECTORIES_JSONL to be set (unless DRY_RUN=1)." >&2
    exit 2
fi

TEACHER_CACHE_DIR="${TEACHER_CACHE_DIR:-$WORK_ROOT/qad/${QAD_TAG}/teacher_cache}"
EXPORT_DIR="${EXPORT_DIR:-$WORK_ROOT/qad/${QAD_TAG}/export_w4a16_g${GROUP_SIZE}}"
OUT_SUMMARY="${OUT_SUMMARY:-$WORK_ROOT/qad/${QAD_TAG}/qad-summary.json}"
JOB_TAG="${SLURM_JOB_ID:-interactive-$(date -u +%Y%m%dT%H%M%SZ)}"

# QA-LoRA, learnable scales, and distillation hyperparameters
QA_LORA_RANK="${QA_LORA_RANK:-16}"          # 0 => direct STE / scale-only QAD; >0 => QA-LoRA + scales
QA_LORA_ALPHA="${QA_LORA_ALPHA:-}"
LEARNABLE_SCALES="${LEARNABLE_SCALES:-1}"
FREEZE_BASE_WEIGHT="${FREEZE_BASE_WEIGHT:-1}"
TOPK="${TOPK:-64}"
TAU="${TAU:-1.0}"
RKL_WEIGHT="${RKL_WEIGHT:-0.7}"
THINK_END_TOKEN_ID="${THINK_END_TOKEN_ID:-248069}"
if [[ "$ARM" == "ptq_eval" ]]; then
    NUM_STEPS="0"
else
    NUM_STEPS="${NUM_STEPS:-100}"
fi
LR="${LR:-1e-4}"
SCALE_LR="${SCALE_LR:-}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.0}"
ADAM_BETA1="${ADAM_BETA1:-0.9}"
ADAM_BETA2="${ADAM_BETA2:-0.98}"
MAX_GRAD_NORM="${MAX_GRAD_NORM:-1.0}"
GRAD_ACCUM_STEPS="${GRAD_ACCUM_STEPS:-1}"
BATCH_TURNS_PER_RANK="${BATCH_TURNS_PER_RANK:-}"
WARMUP_RATIO="${WARMUP_RATIO:-0.05}"
MIN_LR_RATIO="${MIN_LR_RATIO:-0.1}"
SEED="${SEED:-42}"
MAX_SEQ_LEN="${MAX_SEQ_LEN:-32768}"
MAX_TURNS="${MAX_TURNS:-}"
GRAD_CKPT="${GRAD_CKPT:-1}"
PLE_CPU_OFFLOAD="${PLE_CPU_OFFLOAD:-1}"
HOST_RSS_CAP_GB="${HOST_RSS_CAP_GB:-220}"
TARGET_FORMATS="${TARGET_FORMATS:-vllm_marlin mlx_4bit}"

# Resolve repository root reliably across both `sbatch` (spooled script) and interactive `salloc`.
if [[ -z "${REPO_DIR:-}" ]]; then
    SCRIPT_CAND="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." 2>/dev/null && pwd || true)"
    if [[ -n "${SLURM_SUBMIT_DIR:-}" && -f "${SLURM_SUBMIT_DIR}/scripts/eval/qwen4_moe/run_qwen4_qad.sbatch" ]]; then
        REPO_DIR="${SLURM_SUBMIT_DIR}"
    elif [[ -n "${SCRIPT_CAND}" && -f "${SCRIPT_CAND}/scripts/eval/qwen4_moe/run_qwen4_qad.sbatch" ]]; then
        REPO_DIR="${SCRIPT_CAND}"
    elif [[ -f "$WORK_ROOT/G1/scripts/eval/qwen4_moe/run_qwen4_qad.sbatch" ]]; then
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
mkdir -p "$WORK_ROOT/logs" "$TEACHER_CACHE_DIR" "$EXPORT_DIR" "$SUMMARY_DIR"

NGPU=$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l | tr -d ' ')

echo "========================================================================"
echo "[$(date -u +%H:%M:%SZ)] Qwen4-35B-A3B Stage 8 Mixed-Precision W4A16 QAD (${QAD_TAG})"
echo "  Node:             $(hostname -s)"
echo "  Job Tag:          ${JOB_TAG}"
echo "  NGPU:             ${NGPU}"
echo "  Repo:             ${REPO_DIR}"
echo "  Train Image:      ${TRAIN_IMAGE}"
echo "  Train Python:     ${TRAIN_PY}"
echo "  Arm / Loss:       arm=${ARM} distill_loss=${DISTILL_LOSS} topk=${TOPK} tau=${TAU} rkl_w=${RKL_WEIGHT}"
echo "  W4A16 Grid:       bits=4 group_size=${GROUP_SIZE} symmetric=False (Vision+Router BF16 locked)"
echo "  Parameterization: qa_lora_rank=${QA_LORA_RANK} learnable_scales=${LEARNABLE_SCALES} freeze_base=${FREEZE_BASE_WEIGHT}"
echo "  Student Model:    ${MODEL_PATH}"
echo "  Teacher Model:    ${TEACHER_MODEL_PATH} (adapter=${TEACHER_ADAPTER:-<none>})"
echo "  PLE Mmap Cache:   ${PLE_CACHE_PATH}"
echo "  Trajectories:     ${TRAJECTORIES_JSONL:-<none>}"
echo "  Images Dir:       ${IMAGES_DIR:-<none>}"
echo "  Teacher Cache:    ${TEACHER_CACHE_DIR}"
echo "  Export Dir:       ${EXPORT_DIR}"
echo "  Out Summary:      ${OUT_SUMMARY}"
echo "  Hyperparams:      steps=${NUM_STEPS} lr=${LR} beta2=${ADAM_BETA2} grad_clip=${MAX_GRAD_NORM} dry_run=${DRY_RUN}"
echo "========================================================================"

nvidia-smi --query-gpu=index,name,memory.total,memory.used,driver_version --format=csv \
    | tee "$SUMMARY_DIR/gpu-device-${JOB_TAG}.csv"
free -h || true

MOUNT_ARGS=(-v /pscratch/sd/u/YOUR_NERSC_USER:/pscratch/sd/u/YOUR_NERSC_USER)
if [[ "$REPO_DIR" != /pscratch/sd/u/YOUR_NERSC_USER && "$REPO_DIR" != /pscratch/sd/u/YOUR_NERSC_USER/* ]]; then
    MOUNT_ARGS+=(-v "$REPO_DIR:$REPO_DIR")
fi
if [[ -n "$IMAGES_DIR" && "$IMAGES_DIR" != /pscratch/sd/u/YOUR_NERSC_USER && "$IMAGES_DIR" != /pscratch/sd/u/YOUR_NERSC_USER/* ]]; then
    MOUNT_ARGS+=(-v "$IMAGES_DIR:$IMAGES_DIR")
fi

# Isolated per-job `/tmp` JIT caches
CACHE_DIR="/tmp/qwen4-qad-${QAD_TAG}-${JOB_TAG}"
mkdir -p "$CACHE_DIR/vllm" "$CACHE_DIR/inductor" "$CACHE_DIR/triton" "$CACHE_DIR/flashinfer" "$CACHE_DIR/xdg" "$CACHE_DIR/tmp"

# 1s GPU telemetry + 5s host RAM telemetry
GPU_CSV="$SUMMARY_DIR/qad-gpu-${JOB_TAG}.csv"
RAM_CSV="$SUMMARY_DIR/qad-ram-${JOB_TAG}.csv"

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
    echo "[$(date -u +%H:%M:%SZ)] Qwen4 Stage 8 QAD job exit (rc=${rc})."
    exit "$rc"
}
trap cleanup EXIT
trap 'exit 143' TERM INT HUP

# shellcheck disable=SC2206
TARGET_FORMATS_ARR=($TARGET_FORMATS)

QAD_ARGS=(
    --arm "$ARM"
    --distill-loss "$DISTILL_LOSS"
    --group-size "$GROUP_SIZE"
    --model-path "$MODEL_PATH"
    --teacher-model-path "$TEACHER_MODEL_PATH"
    --teacher-cache-dir "$TEACHER_CACHE_DIR"
    --export-dir "$EXPORT_DIR"
    --out-summary "$OUT_SUMMARY"
    --qa-lora-rank "$QA_LORA_RANK"
    --topk "$TOPK"
    --tau "$TAU"
    --rkl-weight "$RKL_WEIGHT"
    --think-end-token-id "$THINK_END_TOKEN_ID"
    --num-steps "$NUM_STEPS"
    --lr "$LR"
    --weight-decay "$WEIGHT_DECAY"
    --adam-beta1 "$ADAM_BETA1"
    --adam-beta2 "$ADAM_BETA2"
    --max-grad-norm "$MAX_GRAD_NORM"
    --grad-accum-steps "$GRAD_ACCUM_STEPS"
    --warmup-ratio "$WARMUP_RATIO"
    --min-lr-ratio "$MIN_LR_RATIO"
    --seed "$SEED"
    --max-seq-len "$MAX_SEQ_LEN"
    --host-ram-gb 256
    --target-formats "${TARGET_FORMATS_ARR[@]}"
)

if [[ -n "$TRAJECTORIES_JSONL" ]]; then
    QAD_ARGS+=(--trajectories-jsonl "$TRAJECTORIES_JSONL")
fi
if [[ -n "$IMAGES_DIR" ]]; then
    QAD_ARGS+=(--images-dir "$IMAGES_DIR")
fi
if [[ -n "$PLE_CACHE_PATH" ]]; then
    QAD_ARGS+=(--ple-cache-path "$PLE_CACHE_PATH")
fi
if [[ -n "$TEACHER_ADAPTER" ]]; then
    QAD_ARGS+=(--teacher-adapter "$TEACHER_ADAPTER")
fi
if [[ -n "$MAX_TURNS" ]]; then
    QAD_ARGS+=(--max-turns "$MAX_TURNS")
fi
if [[ -n "$BATCH_TURNS_PER_RANK" ]]; then
    QAD_ARGS+=(--batch-turns-per-rank "$BATCH_TURNS_PER_RANK")
fi
if [[ -n "$QA_LORA_ALPHA" ]]; then
    QAD_ARGS+=(--qa-lora-alpha "$QA_LORA_ALPHA")
fi
if [[ -n "$SCALE_LR" ]]; then
    QAD_ARGS+=(--scale-lr "$SCALE_LR")
fi
if [[ "$LEARNABLE_SCALES" == "0" ]]; then
    QAD_ARGS+=(--no-learnable-scales)
fi
if [[ "$FREEZE_BASE_WEIGHT" == "0" ]]; then
    QAD_ARGS+=(--unfreeze-base-weight)
fi
if [[ "$GRAD_CKPT" == "0" ]]; then
    QAD_ARGS+=(--no-grad-ckpt)
fi
if [[ "$PLE_CPU_OFFLOAD" == "0" ]]; then
    QAD_ARGS+=(--no-ple-cpu-offload)
fi
if [[ "$DRY_RUN" == "1" ]]; then
    QAD_ARGS+=(--dry-run)
fi

# Choose single-process fast streaming for ptq_eval/dry-run vs 4x A100-80GB FSDP2 torchrun for QAD training arms.
if [[ "$DRY_RUN" == "1" || "$ARM" == "ptq_eval" ]]; then
    LAUNCH_CMD=("$TRAIN_PY" -m g1.training.qad.qad_trainer)
else
    NPROC="${NPROC_PER_NODE:-${NGPU:-4}}"
    if [[ -z "$NPROC" || "$NPROC" -lt 1 ]]; then
        NPROC=4
    fi
    LAUNCH_CMD=("$TRAIN_PY" -m torch.distributed.run --standalone --nproc_per_node="$NPROC" -m g1.training.qad.qad_trainer)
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
    "${LAUNCH_CMD[@]}" \
        "${QAD_ARGS[@]}" \
        "$@"

if [[ ! -s "$OUT_SUMMARY" ]]; then
    echo "ERROR: Stage 8 QAD summary JSON missing at ${OUT_SUMMARY}" >&2
    exit 1
fi

if [[ "$DRY_RUN" != "1" ]]; then
    HAS_SHARDED=0
    HAS_SINGLE=0
    if [[ -s "$EXPORT_DIR/model.safetensors.index.json" && -s "$EXPORT_DIR/config.json" ]]; then
        HAS_SHARDED=1
    fi
    if [[ -s "$EXPORT_DIR/model.safetensors" ]]; then
        HAS_SINGLE=1
    fi
    if [[ ( "$HAS_SHARDED" != "1" && "$HAS_SINGLE" != "1" ) || ! -s "$EXPORT_DIR/quant_manifest.json" ]]; then
        echo "ERROR: Mixed-precision W4A16 checkpoint export incomplete at ${EXPORT_DIR}" >&2
        ls -la "$EXPORT_DIR" 2>&1 || true
        exit 1
    fi
fi

echo "========================================================================"
echo "[$(date -u +%H:%M:%SZ)] Qwen4-35B-A3B Stage 8 QAD (${QAD_TAG}) COMPLETE!"
echo "  Arm / Loss:       ${ARM} / ${DISTILL_LOSS}"
echo "  Exported W4A16:   ${EXPORT_DIR}"
echo "  Summary JSON:     ${OUT_SUMMARY}"
echo "========================================================================"
