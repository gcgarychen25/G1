#!/usr/bin/env bash
# Stage 5 Task 2 Same-Base Multi-Teacher On-Policy Distillation (MOPD) 4x A100 DDP burst entrypoint.
# Co-hosts student + 3 frozen safe8 r=64 teachers (lo_rl_step_12, specialist_calc_rl, ep2) over ONE frozen 4B base.
set -euo pipefail

REPO="${REPO:-/pscratch/sd/u/YOUR_NERSC_USER/g1-stage0-20261127/G1}"
MODEL="${MODEL:-/pscratch/sd/u/YOUR_NERSC_USER/g1-scalecua211/Qwen3.5-4B}"
IMAGE="docker.io/lmsysorg/sglang:v0.5.9-cu129-amd64"
TRAIN_PY="/pscratch/sd/u/YOUR_NERSC_USER/g1-opd/train-venv/bin/python"

INIT_STUDENT="${1:?init_student_adapter_dir}"
TEACHER_IW="${2:?teacher_iw_adapter_dir}"
TEACHER_CALC="${3:?teacher_calc_adapter_dir}"
TEACHER_ANCHOR="${4:?teacher_anchor_adapter_dir}"
JOINED_JSONL="${5:?joined_episodes_jsonl}"
IMAGES_DIR="${6:?images_dir}"
OUT_ADAPTER_DIR="${7:?output_adapter_dir}"
OUT_SUMMARY="${8:?output_summary_json}"
LR="${9:-2e-5}"
EPISODES_PER_STEP="${10:-8}"
INIT_OPTIM="${11:-}"
OUT_OPTIM="${12:-}"
SEED="${13:-42}"

NGPU=$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l | tr -d ' ')
mkdir -p "$(dirname "$OUT_ADAPTER_DIR")" "$(dirname "$OUT_SUMMARY")"
TELEM="$(dirname "$OUT_SUMMARY")/mopd-gpu-${SLURM_JOB_ID:-local}.csv"

echo "[$(date -u +%H:%M:%SZ)] Stage5 MOPD Learner Burst: Node=$(hostname -s) Job=${SLURM_JOB_ID:-local} NGPU=${NGPU}"
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used,power.draw \
    --format=csv,nounits -l 1 > "$TELEM" &
SMI_PID=$!
trap 'kill $SMI_PID 2>/dev/null || true' EXIT

EXTRA_ARGS=()
if [[ -n "$INIT_OPTIM" ]]; then
    EXTRA_ARGS+=(--init-optimizer "$INIT_OPTIM")
fi
if [[ -n "$OUT_OPTIM" ]]; then
    EXTRA_ARGS+=(--output-optimizer "$OUT_OPTIM")
fi
if [[ "${CALC_VERIFIER_GATE:-0}" == "1" ]]; then
    EXTRA_ARGS+=(--calc-verifier-gate)
fi

podman-hpc run --rm --gpu --net=host --ipc=host \
    -v /pscratch/sd/u/YOUR_NERSC_USER:/pscratch/sd/u/YOUR_NERSC_USER \
    -w "$REPO" \
    -e PYTHONPATH="$REPO" \
    -e HF_HUB_OFFLINE=1 \
    -e TRANSFORMERS_OFFLINE=1 \
    -e TOKENIZERS_PARALLELISM=false \
    -e OMP_NUM_THREADS=4 \
    -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    -e SLURM_JOB_ID="${SLURM_JOB_ID:-0}" \
    "$IMAGE" \
    "$TRAIN_PY" -m torch.distributed.run --standalone --nproc_per_node "$NGPU" \
        -m g1.training.opd.mopd_learner \
        --model-path "$MODEL" \
        --init-student "$INIT_STUDENT" \
        --teacher-iw-adapter "$TEACHER_IW" \
        --teacher-calc-adapter "$TEACHER_CALC" \
        --teacher-anchor-adapter "$TEACHER_ANCHOR" \
        --joined-jsonl "$JOINED_JSONL" \
        --images-dir "$IMAGES_DIR" \
        --output-adapter-dir "$OUT_ADAPTER_DIR" \
        --out-summary "$OUT_SUMMARY" \
        --loss-name jsd_0.5 \
        --topk 64 \
        --tau 1.0 \
        --lr "$LR" \
        --adam-beta2 0.98 \
        --weight-decay 0.01 \
        --epochs 1 \
        --episodes-per-step "$EPISODES_PER_STEP" \
        --max-grad-norm 1.0 \
        --seed "$SEED" \
        --calc-poe-alpha "${CALC_POE_ALPHA:-0.55}" \
        --log-grad-cosine \
        "${EXTRA_ARGS[@]}"

echo "[$(date -u +%H:%M:%SZ)] Stage5 MOPD Learner Burst COMPLETE -> $OUT_ADAPTER_DIR"
