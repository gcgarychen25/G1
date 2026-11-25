#!/usr/bin/env bash
# Runs Gate A.3 final clean receipt + Gate A.4 HTTP 200 auth check + Gate B live serial MVP
# inside ONE 1x A100 80GB shared_interactive allocation on Perlmutter.
set -euo pipefail

GATE_A_DIR="${1:-/pscratch/sd/u/YOUR_NERSC_USER/g1-opd/gate-a}"
GATE_B_DIR="${2:-/pscratch/sd/u/YOUR_NERSC_USER/g1-opd/gate-b}"
POOL_URL="${3:-https://203.0.113.10}"
REPO_DIR="${G1_REPO_DIR:-/pscratch/sd/u/YOUR_NERSC_USER/g1-opd/G1}"
IMAGE="${G1_OPD_IMAGE:-docker.io/lmsysorg/sglang:v0.5.9-cu129-amd64}"
TRAIN_PY="${G1_TRAIN_PYTHON:-/pscratch/sd/u/YOUR_NERSC_USER/g1-opd/train-venv/bin/python}"
MODEL_4B="/pscratch/sd/u/YOUR_NERSC_USER/g1-scalecua211/Qwen3.5-4B"
CA_CERT="/pscratch/sd/u/YOUR_NERSC_USER/g1-opd/harbor-tls.crt"
TOKEN_FILE="/pscratch/sd/u/YOUR_NERSC_USER/g1-opd/.pool.token"
PORT="${G1_SGLANG_PORT:-30000}"

mkdir -p "$GATE_A_DIR" "$GATE_B_DIR"
export G1_POOL_AUTH_TOKEN="$(cat "$TOKEN_FILE")"

echo "=== [Gate A.4] Authenticated Perlmutter Compute -> GCP Harbor HTTPS 200 Check ==="
hostname
curl -fsS --cacert "$CA_CERT" \
    -H "Authorization: Bearer $G1_POOL_AUTH_TOKEN" \
    "${POOL_URL}/health" | tee "$GATE_A_DIR/harbor-health-from-nersc.json"
echo ""

if [[ "${G1_SKIP_GATE_A3:-0}" != "1" ]]; then
echo "=== [Gate A.3] Final Clean SGLang TP=1 update_weights_from_disk Parity Receipt ==="
podman-hpc run --rm --gpu --net=host --ipc=host \
    -v /pscratch/sd/u/YOUR_NERSC_USER:/pscratch/sd/u/YOUR_NERSC_USER \
    -w "$REPO_DIR" \
    -e PYTHONPATH="$REPO_DIR" \
    -e G1_SGLANG_PYTHON=/usr/bin/python3 \
    "$IMAGE" \
    "$TRAIN_PY" scripts/nersc/verify_sglang_lora_parity.py \
        --model-path "$MODEL_4B" \
        --output "$GATE_A_DIR/sglang-lora-parity.json" \
        --port 30111
fi

echo "=== [Gate B] Starting SGLang TP=1 (mem_fraction=0.35) on GPU 0 for 1-GPU Serial MVP ==="
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used,memory.total,power.draw \
    --format=csv -l 5 > "$GATE_B_DIR/gpu-metrics.csv" &
NSMI_PID=$!

SGLANG_PID=""
cleanup() {
    kill "${SGLANG_PID:-}" "${NSMI_PID:-}" 2>/dev/null || true
}
trap cleanup EXIT

podman-hpc run --rm --gpu --net=host --ipc=host \
    -v /pscratch/sd/u/YOUR_NERSC_USER:/pscratch/sd/u/YOUR_NERSC_USER \
    "$IMAGE" \
    /usr/bin/python3 -m sglang.launch_server \
        --model-path "$MODEL_4B" \
        --host 127.0.0.1 \
        --port "$PORT" \
        --tp-size 1 \
        --dtype bfloat16 \
        --mem-fraction-static 0.35 \
        --log-level warning \
    > "$GATE_B_DIR/sglang.log" 2>&1 &
SGLANG_PID=$!

for i in $(seq 1 120); do
    if curl -fsS "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
        echo "SGLang ready after $((i * 2))s"
        break
    fi
    if ! kill -0 "$SGLANG_PID" 2>/dev/null; then
        echo "SGLang exited prematurely:" >&2
        tail -n 60 "$GATE_B_DIR/sglang.log" >&2
        exit 1
    fi
    sleep 2
done

echo "=== [Gate B] Running live Serial OPD MVP (v0 rollout -> 9B Top-64 -> 1 JSD_0.5 step -> v1 hot-reload + confirm) ==="
podman-hpc run --rm --gpu --net=host --ipc=host \
    -v /pscratch/sd/u/YOUR_NERSC_USER:/pscratch/sd/u/YOUR_NERSC_USER \
    -w "$REPO_DIR" \
    -e PYTHONPATH="$REPO_DIR" \
    -e G1_POOL_AUTH_TOKEN="$G1_POOL_AUTH_TOKEN" \
    "$IMAGE" \
    "$TRAIN_PY" scripts/train_opd.py \
        --mode serial-mvp \
        --config configs/opd/mvp-chrome.json \
        --output-dir "$GATE_B_DIR" \
        --pool-url "$POOL_URL" \
        --pool-ca-cert "$CA_CERT" \
        --sglang-url "http://127.0.0.1:${PORT}"

echo "GATE_A_AND_B_COMPLETE"
