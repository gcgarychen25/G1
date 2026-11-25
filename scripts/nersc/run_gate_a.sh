#!/usr/bin/env bash
# Runs all Gate A live GPU validations inside a single 1x A100 80GB Perlmutter allocation.
set -euo pipefail

OUT_DIR="${1:-/pscratch/sd/u/YOUR_NERSC_USER/g1-opd/gate-a}"
POOL_URL="${2:-}"
REPO_DIR="${G1_REPO_DIR:-/pscratch/sd/u/YOUR_NERSC_USER/g1-opd/G1}"
IMAGE="${G1_OPD_IMAGE:-docker.io/lmsysorg/sglang:v0.5.9-cu129-amd64}"
TRAIN_PY="${G1_TRAIN_PYTHON:-/pscratch/sd/u/YOUR_NERSC_USER/g1-opd/train-venv/bin/python}"
MODEL_4B="/pscratch/sd/u/YOUR_NERSC_USER/g1-scalecua211/Qwen3.5-4B"
MODEL_9B="/pscratch/sd/u/YOUR_NERSC_USER/g1-opd/Qwen3.5-9B"

mkdir -p "$OUT_DIR"

echo "=== [Gate A.1] Node, GPU & Outbound Egress Identity ==="
hostname
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
EGRESS_IP="$(curl -fsS --max-time 15 https://ifconfig.me || echo UNKNOWN)"
echo "PERLMUTTER_COMPUTE_EGRESS_IP=$EGRESS_IP" | tee "$OUT_DIR/egress-ip.txt"

echo "=== [Gate A.2] Kernel Throughput Benchmark (Qwen3.5-4B + 9B) ==="
podman-hpc run --rm --gpu --ipc=host --shm-size=16g \
    -v /pscratch/sd/u/YOUR_NERSC_USER:/pscratch/sd/u/YOUR_NERSC_USER \
    -w "$REPO_DIR" \
    -e PYTHONPATH="$REPO_DIR" \
    "$IMAGE" \
    "$TRAIN_PY" scripts/nersc/benchmark_kernels.py \
        --model-path "$MODEL_4B" \
        --teacher-path "$MODEL_9B" \
        --attn-implementation sdpa \
        --output "$OUT_DIR/kernel-bench.json"

echo "=== [Gate A.3] SGLang TP=1 vs PEFT Unmerged LoRA Parity (r=16) ==="
podman-hpc run --rm --gpu --net=host --ipc=host --shm-size=16g \
    -v /pscratch/sd/u/YOUR_NERSC_USER:/pscratch/sd/u/YOUR_NERSC_USER \
    -w "$REPO_DIR" \
    -e PYTHONPATH="$REPO_DIR" \
    -e G1_SGLANG_PYTHON=/usr/bin/python3 \
    "$IMAGE" \
    "$TRAIN_PY" scripts/nersc/verify_sglang_lora_parity.py \
        --model-path "$MODEL_4B" \
        --output "$OUT_DIR/sglang-lora-parity.json" \
        --port 30111

if [[ -n "$POOL_URL" && -n "${G1_POOL_AUTH_TOKEN:-}" ]]; then
    echo "=== [Gate A.4] Perlmutter -> GCP Harbor Pool Pinned TLS HTTPS 200 Check ==="
    curl -fsS --cacert /pscratch/sd/u/YOUR_NERSC_USER/g1-opd/harbor-tls.crt \
        -H "Authorization: Bearer $G1_POOL_AUTH_TOKEN" \
        "${POOL_URL}/health" | tee "$OUT_DIR/harbor-health-from-nersc.json"
    echo ""
fi

echo "GATE_A_GPU_CHECKS_DONE"
