#!/usr/bin/env bash
#SBATCH --job-name=g1-qwen4-r4-r5
#SBATCH --account=YOUR_NERSC_GPU_ACCOUNT
#SBATCH --constraint=gpu&hbm80g
#SBATCH --qos=regular
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=128
#SBATCH --time=01:30:00
#SBATCH --no-requeue
#SBATCH --output=/pscratch/sd/u/YOUR_NERSC_USER/g1-qwen4/logs/slurm-r4-r5-%j.log
#
# Perlmutter R4-R5 Offline 5-Config MoE Roofline, MTP Batch-Scaling, Logprob Parity,
# and `--enable-lora` Smoke Benchmark Suite for Qwen/Qwen4-35B-A3B.
#
# Supports both `sbatch` and `salloc -q interactive` execution:
#   sbatch scripts/eval/qwen4_moe/run_r4_r5_offline.sbatch
#   CAPTURE_DIR=/pscratch/sd/u/YOUR_NERSC_USER/g1-qwen4/capture bash scripts/eval/qwen4_moe/run_r4_r5_offline.sbatch
#   bash scripts/eval/qwen4_moe/run_r4_r5_offline.sbatch --configs C3 C5 M1 M2
set -euo pipefail

WORK_ROOT="${WORK_ROOT:-/pscratch/sd/u/YOUR_NERSC_USER/g1-qwen4}"
IMAGE="${IMAGE:-docker.io/vllm/vllm-openai:qwen4}"
MODEL_BF16="${MODEL_BF16:-$WORK_ROOT/models/Qwen4-35B-A3B}"
MODEL_FP8="${MODEL_FP8:-$WORK_ROOT/models/Qwen4-35B-A3B-FP8}"
CAPTURE_DIR="${CAPTURE_DIR:-$WORK_ROOT/capture}"
JOB_TAG="${SLURM_JOB_ID:-interactive-$(date -u +%Y%m%dT%H%M%SZ)}"
FIXTURE_DIR="${FIXTURE_DIR:-$WORK_ROOT/r4_r5/fixtures}"
OUT_DIR="${OUT_DIR:-$WORK_ROOT/r4_r5/results-${JOB_TAG}}"
REPLAY_COUNT="${REPLAY_COUNT:-64}"
PARITY_COUNT="${PARITY_COUNT:-16}"

# Resolve repository root reliably across both `sbatch` (spooled script) and interactive `salloc`.
if [[ -z "${REPO_DIR:-}" ]]; then
    SCRIPT_CAND="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." 2>/dev/null && pwd || true)"
    if [[ -n "${SLURM_SUBMIT_DIR:-}" && -f "${SLURM_SUBMIT_DIR}/scripts/eval/qwen4_moe/bench_qwen4_roofline.py" ]]; then
        REPO_DIR="${SLURM_SUBMIT_DIR}"
    elif [[ -n "${SCRIPT_CAND}" && -f "${SCRIPT_CAND}/scripts/eval/qwen4_moe/bench_qwen4_roofline.py" ]]; then
        REPO_DIR="${SCRIPT_CAND}"
    elif [[ -f "$WORK_ROOT/G1/scripts/eval/qwen4_moe/bench_qwen4_roofline.py" ]]; then
        REPO_DIR="$WORK_ROOT/G1"
    else
        echo "ERROR: Could not locate scripts/eval/qwen4_moe/bench_qwen4_roofline.py. Set REPO_DIR explicitly." >&2
        exit 1
    fi
fi

mkdir -p "$WORK_ROOT/logs" "$FIXTURE_DIR" "$OUT_DIR"

echo "========================================================================"
echo "[$(date -u +%H:%M:%SZ)] Qwen4-35B-A3B R4-R5 Offline Roofline & Parity"
echo "  Node:        $(hostname)"
echo "  Job Tag:     ${JOB_TAG}"
echo "  Repo:        ${REPO_DIR}"
echo "  Image:       ${IMAGE}"
echo "  BF16 Model:  ${MODEL_BF16}"
echo "  FP8 Model:   ${MODEL_FP8}"
echo "  Capture Dir: ${CAPTURE_DIR}"
echo "  Fixture Dir: ${FIXTURE_DIR}"
echo "  Output Dir:  ${OUT_DIR}"
echo "  Extra Args:  $*"
echo "========================================================================"

nvidia-smi --query-gpu=index,name,memory.total,memory.used,driver_version --format=csv
free -h || true

MOUNT_ARGS=(-v /pscratch/sd/u/YOUR_NERSC_USER:/pscratch/sd/u/YOUR_NERSC_USER)
if [[ "$REPO_DIR" != /pscratch/sd/u/YOUR_NERSC_USER && "$REPO_DIR" != /pscratch/sd/u/YOUR_NERSC_USER/* ]]; then
    MOUNT_ARGS+=(-v "$REPO_DIR:$REPO_DIR")
fi

REPLAY_JSON="${FIXTURE_DIR}/replay-fixture-${REPLAY_COUNT}.json"
PARITY_JSON="${FIXTURE_DIR}/parity-fixture-${PARITY_COUNT}.json"

# ----------------------------------------------------------------------------
# Step 1: Build frozen 64-turn replay & 16-turn parity fixtures from CAPTURE_DIR
# ----------------------------------------------------------------------------
if [[ "${REUSE_FIXTURES:-0}" == "1" && -s "$REPLAY_JSON" && -s "$PARITY_JSON" ]]; then
    echo "[$(date -u +%H:%M:%SZ)] Reusing existing fixtures: $REPLAY_JSON and $PARITY_JSON"
else
    echo "[$(date -u +%H:%M:%SZ)] Building R4 replay (${REPLAY_COUNT}) and R5 parity (${PARITY_COUNT}) fixtures..."
    FIXTURE_ARGS=(
        --capture-dir "$CAPTURE_DIR"
        --output-dir "$FIXTURE_DIR"
        --replay-count "$REPLAY_COUNT"
        --parity-count "$PARITY_COUNT"
    )
    if [[ -n "${FIXTURE_ARMS:-}" ]]; then
        # Space-separated arm names, e.g. FIXTURE_ARMS="r1_bf16_half_a r2_bf16_mtp_half_b"
        read -r -a _ARMS_ARR <<< "$FIXTURE_ARMS"
        FIXTURE_ARGS+=(--arms "${_ARMS_ARR[@]}")
    fi
    if [[ "${ALLOW_SYNTHETIC_FALLBACK:-0}" == "1" ]]; then
        FIXTURE_ARGS+=(--synthetic-fallback)
    fi

    podman-hpc run --rm --net=host \
        --entrypoint "" \
        "${MOUNT_ARGS[@]}" \
        -w "$REPO_DIR" \
        -e PYTHONUNBUFFERED=1 \
        "$IMAGE" \
        python3 "$REPO_DIR/scripts/eval/qwen4_moe/build_replay_fixture.py" \
            "${FIXTURE_ARGS[@]}"
fi

# ----------------------------------------------------------------------------
# Step 2: Run 5-Config MoE Roofline (C1-C5) + MTP Winners (M1-M2) + R5 Gates
# ----------------------------------------------------------------------------
echo "[$(date -u +%H:%M:%SZ)] Launching bench_qwen4_roofline.py inside ${IMAGE}..."

# Note: docker.io/vllm/vllm-openai:qwen4 defines ENTRYPOINT ["vllm"], so --entrypoint "" is required.
podman-hpc run --rm --gpu --net=host --ipc=host \
    --entrypoint "" \
    "${MOUNT_ARGS[@]}" \
    -w "$REPO_DIR" \
    -e HF_HUB_OFFLINE=1 \
    -e TRANSFORMERS_OFFLINE=1 \
    -e VLLM_NO_USAGE_STATS=1 \
    -e PYTHONUNBUFFERED=1 \
    -e SLURM_JOB_ID="${JOB_TAG}" \
    "$IMAGE" \
    python3 "$REPO_DIR/scripts/eval/qwen4_moe/bench_qwen4_roofline.py" \
        --model-bf16 "$MODEL_BF16" \
        --model-fp8 "$MODEL_FP8" \
        --replay-fixture "$REPLAY_JSON" \
        --parity-fixture "$PARITY_JSON" \
        --output-dir "$OUT_DIR" \
        --cache-base "/tmp/vllm-qwen4-roofline-${JOB_TAG}" \
        --run-r5 \
        "$@"

echo "========================================================================"
echo "[$(date -u +%H:%M:%SZ)] R4-R5 Offline Suite Complete!"
echo "  Results JSON: ${OUT_DIR}/roofline-results.json"
echo "  Report MD:    ${OUT_DIR}/roofline-report.md"
echo "========================================================================"
