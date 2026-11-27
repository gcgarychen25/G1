#!/bin/bash
#SBATCH --account=YOUR_NERSC_GPU_ACCOUNT
#SBATCH --qos=shared
#SBATCH --constraint=gpu&hbm80g
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --gpus=2
#SBATCH --time=03:00:00
#SBATCH --job-name=g1-opd-wave
#SBATCH --output=/pscratch/sd/u/YOUR_NERSC_USER/g1-opd/logs/%x-%j.out

set -euo pipefail

CONFIG="${1:?Usage: sbatch train-opd.slurm CONFIG OUTPUT_DIR POOL_URL [EXTRA_ARGS...]}"
OUTPUT_DIR="${2:?Missing OUTPUT_DIR}"
POOL_URL="${3:?Missing POOL_URL}"
shift 3

REPO_DIR="${G1_REPO_DIR:-/pscratch/sd/u/YOUR_NERSC_USER/g1-opd/G1}"
IMAGE="${G1_OPD_IMAGE:-docker.io/lmsysorg/sglang:v0.5.9-cu129-amd64}"
TRAIN_PY="${G1_TRAIN_PYTHON:-/pscratch/sd/u/YOUR_NERSC_USER/g1-opd/train-venv/bin/python}"
MODEL_4B="${G1_MODEL_4B:-/pscratch/sd/u/YOUR_NERSC_USER/g1-scalecua211/Qwen3.5-4B}"
PORT="${G1_SGLANG_PORT:-30000}"

mkdir -p "$OUTPUT_DIR" /pscratch/sd/u/YOUR_NERSC_USER/g1-opd/logs

# UTC timestamps align GPU samples with the trainer's phase records.
TZ=UTC nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used,memory.total,power.draw \
    --format=csv -l "${G1_GPU_SAMPLE_SECONDS:-5}" > "$OUTPUT_DIR/gpu-metrics.csv" &
NSMI_PID=$!

cleanup() {
    kill "${SGLANG_PID:-}" "${NSMI_PID:-}" 2>/dev/null || true
}
trap cleanup EXIT

echo "Starting SGLang TP=1 rollout server on GPU 0 (port $PORT, hot-reload via /update_weights_from_disk)..."
podman-hpc run --rm --gpu --net=host --ipc=host \
    -e CUDA_VISIBLE_DEVICES=0 \
    -v /pscratch/sd/u/YOUR_NERSC_USER:/pscratch/sd/u/YOUR_NERSC_USER \
    "$IMAGE" \
    /usr/bin/python3 -m sglang.launch_server \
        --model-path "$MODEL_4B" \
        --host 127.0.0.1 \
        --port "$PORT" \
        --tp-size 1 \
        --dtype bfloat16 \
        --mem-fraction-static 0.80 \
        --log-level warning \
    > "$OUTPUT_DIR/sglang.log" 2>&1 &
SGLANG_PID=$!

# Wait for SGLang /health.
for i in $(seq 1 120); do
    if curl -fsS "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
        echo "SGLang ready after $((i * 2))s"
        break
    fi
    if ! kill -0 "$SGLANG_PID" 2>/dev/null; then
        echo "SGLang exited prematurely:" >&2
        tail -n 60 "$OUTPUT_DIR/sglang.log" >&2
        exit 1
    fi
    sleep 2
done

if [[ -z "${G1_POOL_AUTH_TOKEN:-}" && -f /pscratch/sd/u/YOUR_NERSC_USER/g1-opd/.pool.token ]]; then
    G1_POOL_AUTH_TOKEN="$(cat /pscratch/sd/u/YOUR_NERSC_USER/g1-opd/.pool.token)"
fi

echo "Starting OPD wave-sync trainer on GPU 1..."
podman-hpc run --rm --gpu --net=host --ipc=host \
    -e CUDA_VISIBLE_DEVICES=1 \
    -e PYTHONPATH="$REPO_DIR" \
    -e G1_POOL_AUTH_TOKEN="${G1_POOL_AUTH_TOKEN:?Export G1_POOL_AUTH_TOKEN or stage /pscratch/sd/u/YOUR_NERSC_USER/g1-opd/.pool.token}" \
    -v /pscratch/sd/u/YOUR_NERSC_USER:/pscratch/sd/u/YOUR_NERSC_USER \
    -w "$REPO_DIR" \
    "$IMAGE" \
    "$TRAIN_PY" scripts/train_opd.py \
        --mode wave-sync \
        --config "$CONFIG" \
        --output-dir "$OUTPUT_DIR" \
        --pool-url "$POOL_URL" \
        --pool-ca-cert "${G1_POOL_CA_CERT:-/pscratch/sd/u/YOUR_NERSC_USER/g1-opd/harbor-tls.crt}" \
        --sglang-url "http://127.0.0.1:${PORT}" \
        "$@"
