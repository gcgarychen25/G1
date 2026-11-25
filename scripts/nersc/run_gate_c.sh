#!/usr/bin/env bash
# Runs Gate C.1 (13 dev tasks x 2 matched seeds: Qwen3.5-4B vs Qwen3.5-9B teacher qualification)
# on 1x A100 80GB, or Gate C.2 (2-GPU Wave-Sync 16-episode smoke with forced checkpoint resume)
# on 2x A100 80GB.
set -euo pipefail

SUBMODE="${1:?Usage: run_gate_c.sh (qual|smoke) OUT_DIR [POOL_URL]}"
OUT_DIR="${2:?Missing OUT_DIR}"
POOL_URL="${3:-https://203.0.113.10}"
REPO_DIR="${G1_REPO_DIR:-/pscratch/sd/u/YOUR_NERSC_USER/g1-opd/G1}"
IMAGE="${G1_OPD_IMAGE:-docker.io/lmsysorg/sglang:v0.5.9-cu129-amd64}"
TRAIN_PY="${G1_TRAIN_PYTHON:-/pscratch/sd/u/YOUR_NERSC_USER/g1-opd/train-venv/bin/python}"
MODEL_4B="/pscratch/sd/u/YOUR_NERSC_USER/g1-scalecua211/Qwen3.5-4B"
MODEL_9B="/pscratch/sd/u/YOUR_NERSC_USER/g1-opd/Qwen3.5-9B"
CA_CERT="/pscratch/sd/u/YOUR_NERSC_USER/g1-opd/harbor-tls.crt"
TOKEN_FILE="/pscratch/sd/u/YOUR_NERSC_USER/g1-opd/.pool.token"
PORT="${G1_SGLANG_PORT:-30000}"

mkdir -p "$OUT_DIR"
export G1_POOL_AUTH_TOKEN="$(cat "$TOKEN_FILE")"

nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used,memory.total,power.draw \
    --format=csv -l 5 > "$OUT_DIR/gpu-metrics.csv" &
NSMI_PID=$!
SGLANG_PID=""

cleanup() {
    kill "${SGLANG_PID:-}" "${NSMI_PID:-}" 2>/dev/null || true
    wait "${SGLANG_PID:-}" 2>/dev/null || true
}
trap cleanup EXIT

start_sglang() {
    local model_path="$1"
    local gpu_id="$2"
    local mem_frac="$3"
    local log_file="$4"
    echo "Starting SGLang TP=1 on GPU $gpu_id ($model_path, mem=$mem_frac)..."
    podman-hpc run --rm --gpu --net=host --ipc=host \
        -e CUDA_VISIBLE_DEVICES="$gpu_id" \
        -v /pscratch/sd/u/YOUR_NERSC_USER:/pscratch/sd/u/YOUR_NERSC_USER \
        "$IMAGE" \
        /usr/bin/python3 -m sglang.launch_server \
            --model-path "$model_path" \
            --host 127.0.0.1 \
            --port "$PORT" \
            --tp-size 1 \
            --dtype bfloat16 \
            --mem-fraction-static "$mem_frac" \
            --log-level warning \
        > "$log_file" 2>&1 &
    SGLANG_PID=$!
    for i in $(seq 1 150); do
        if curl -fsS "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
            echo "SGLang ready after $((i * 2))s"
            return 0
        fi
        if ! kill -0 "$SGLANG_PID" 2>/dev/null; then
            echo "SGLang exited prematurely:" >&2
            tail -n 60 "$log_file" >&2
            return 1
        fi
        sleep 2
    done
    echo "Timed out waiting for SGLang" >&2
    return 1
}

stop_sglang() {
    if [[ -n "${SGLANG_PID:-}" ]]; then
        kill "$SGLANG_PID" 2>/dev/null || true
        wait "$SGLANG_PID" 2>/dev/null || true
        SGLANG_PID=""
        sleep 5
    fi
}

if [[ "$SUBMODE" == "qual" ]]; then
    echo "=== [Gate C.1a] Teacher Qualification: Qwen3.5-4B Student on 13 Dev Tasks x 2 Seeds ==="
    start_sglang "$MODEL_4B" 0 0.80 "$OUT_DIR/sglang-4b.log"
    podman-hpc run --rm --net=host --ipc=host \
        -v /pscratch/sd/u/YOUR_NERSC_USER:/pscratch/sd/u/YOUR_NERSC_USER \
        -w "$REPO_DIR" \
        -e PYTHONPATH="$REPO_DIR" \
        -e G1_POOL_AUTH_TOKEN="$G1_POOL_AUTH_TOKEN" \
        "$IMAGE" \
        "$TRAIN_PY" scripts/train_opd.py \
            --mode eval \
            --config configs/opd/gate-c-eval.json \
            --output-dir "$OUT_DIR/qual-4b" \
            --pool-url "$POOL_URL" \
            --pool-ca-cert "$CA_CERT" \
            --sglang-url "http://127.0.0.1:${PORT}" \
            --route-name base_4b \
            --agent-model-id Qwen/Qwen3.5-4B
    stop_sglang

    echo "=== [Gate C.1b] Teacher Qualification: Qwen3.5-9B Teacher on 13 Dev Tasks x 2 Seeds ==="
    start_sglang "$MODEL_9B" 0 0.80 "$OUT_DIR/sglang-9b.log"
    podman-hpc run --rm --net=host --ipc=host \
        -v /pscratch/sd/u/YOUR_NERSC_USER:/pscratch/sd/u/YOUR_NERSC_USER \
        -w "$REPO_DIR" \
        -e PYTHONPATH="$REPO_DIR" \
        -e G1_POOL_AUTH_TOKEN="$G1_POOL_AUTH_TOKEN" \
        "$IMAGE" \
        "$TRAIN_PY" scripts/train_opd.py \
            --mode eval \
            --config configs/opd/gate-c-eval.json \
            --output-dir "$OUT_DIR/qual-9b" \
            --pool-url "$POOL_URL" \
            --pool-ca-cert "$CA_CERT" \
            --sglang-url "http://127.0.0.1:${PORT}" \
            --route-name teacher_9b \
            --agent-model-id Qwen/Qwen3.5-9B
    stop_sglang
    echo "GATE_C_QUAL_COMPLETE"

elif [[ "$SUBMODE" == "smoke" ]]; then
    echo "=== [Gate C.2] 2-GPU Wave-Sync Smoke (Wave 1 -> Forced Checkpoint Resume -> Wave 2) ==="
    start_sglang "$MODEL_4B" 0 0.80 "$OUT_DIR/sglang-gpu0.log"

    echo "--- [Gate C.2 Wave 1] 8 concurrent Chrome episodes -> 9B streaming score -> v1 checkpoint ---"
    podman-hpc run --rm --gpu --net=host --ipc=host \
        -e CUDA_VISIBLE_DEVICES=1 \
        -v /pscratch/sd/u/YOUR_NERSC_USER:/pscratch/sd/u/YOUR_NERSC_USER \
        -w "$REPO_DIR" \
        -e PYTHONPATH="$REPO_DIR" \
        -e G1_POOL_AUTH_TOKEN="$G1_POOL_AUTH_TOKEN" \
        "$IMAGE" \
        "$TRAIN_PY" scripts/train_opd.py \
            --mode wave-sync \
            --config configs/opd/chrome.json \
            --output-dir "$OUT_DIR/smoke" \
            --pool-url "$POOL_URL" \
            --pool-ca-cert "$CA_CERT" \
            --sglang-url "http://127.0.0.1:${PORT}" \
            --max-updates 1

    cp "$OUT_DIR/smoke/summary.json" "$OUT_DIR/smoke/summary-wave1.json"

    echo "--- [Gate C.2 Forced Resume -> Wave 2] Resuming from checkpoints/state-v1.pt -> v2 ---"
    podman-hpc run --rm --gpu --net=host --ipc=host \
        -e CUDA_VISIBLE_DEVICES=1 \
        -v /pscratch/sd/u/YOUR_NERSC_USER:/pscratch/sd/u/YOUR_NERSC_USER \
        -w "$REPO_DIR" \
        -e PYTHONPATH="$REPO_DIR" \
        -e G1_POOL_AUTH_TOKEN="$G1_POOL_AUTH_TOKEN" \
        "$IMAGE" \
        "$TRAIN_PY" scripts/train_opd.py \
            --mode wave-sync \
            --config configs/opd/chrome.json \
            --output-dir "$OUT_DIR/smoke" \
            --pool-url "$POOL_URL" \
            --pool-ca-cert "$CA_CERT" \
            --sglang-url "http://127.0.0.1:${PORT}" \
            --resume "$OUT_DIR/smoke/checkpoints/state-v1.pt" \
            --max-updates 1

    cp "$OUT_DIR/smoke/summary.json" "$OUT_DIR/smoke/summary-wave2-resumed.json"
    stop_sglang
    echo "GATE_C_SMOKE_COMPLETE"
else
    echo "Unknown submode: $SUBMODE" >&2
    exit 2
fi
