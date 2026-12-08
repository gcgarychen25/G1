#!/usr/bin/env bash
# Stage 6 Multi-Tenant S-LoRA Compute-Node Entrypoint (`2x A100-80GB`).
# Co-hosts 1 shared frozen `Qwen3.5-4B` base + all 4 `safe8 r=64` LoRA adapters:
#   - ep2           (Stage 1 Generalist LoRA SFT)
#   - lo_rl_step_12 (Stage 3B Single RL LoRA Champion)
#   - mopd_step_8   (Stage 5B Writer MOPD Specialist)
#   - router10      (Stage 6 10-App Turn-0 Visual+Instruction Router)
# Plus 10s `nvidia-smi` HBM/utilization telemetry + `dp_router_stage6.py` + 4-adapter smoke test.
set -euo pipefail

WORK="${1:?work dir}"
CAPTURE_DIR="${2:-$WORK/slora-capture}"
SCRATCH_ROOT="${G1_NERSC_SCRATCH:-${SCRATCH:-/pscratch/sd/u/${USER}}}"
REPO_DIR="${G1_REPO_DIR:-$SCRATCH_ROOT/g1-stage0-20261127/G1}"
cd "$WORK"

PORT=18186
BASE_PORT=18190
VLLM_PY="${G1_VLLM_PYTHON:-$SCRATCH_ROOT/g1-opd/flash-next-smoke/env-034/bin/python}"
MODEL_DIR="${G1_MODEL_DIR:-$SCRATCH_ROOT/g1-scalecua211/Qwen3.5-4B}"
EP2_DIR="${G1_EP2_DIR:-$SCRATCH_ROOT/g1-stage1-gen/runs/stage1-gpt55-5k-2ep-r64-p2/adapter}"
LO_S12_DIR="${G1_LO_S12_DIR:-$SCRATCH_ROOT/g1-stage3-rl/lo-spec-grpo-20261129/adapters/rl_step_12}"
MOPD_S8_DIR="${G1_MOPD_S8_DIR:-$SCRATCH_ROOT/g1-stage5-mopd/mopd-3teacher-v2-20261205/adapters/mopd_step_8}"
ROUTER10_DIR="${G1_ROUTER10_DIR:-$SCRATCH_ROOT/g1-stage6-eval328/router10-lora/adapter}"

for d in "$EP2_DIR" "$LO_S12_DIR" "$MOPD_S8_DIR" "$ROUTER10_DIR"; do
    test -f "$d/adapter_model.safetensors" || { echo "ERROR: Missing adapter_model.safetensors in $d" >&2; exit 1; }
done

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export VLLM_NO_USAGE_STATS=1
export VLLM_ALLOW_LONG_MAX_MODEL_LEN=1
export PYTHONPATH="$REPO_DIR"

mkdir -p "$CAPTURE_DIR" "$WORK/slora-logs"
IFS= read -r TOKEN < endpoint-token
printf 'ep2\n' > active-adapter.txt
if [[ ! -f active-wave.txt ]]; then
    printf 'smoke\n' > active-wave.txt
fi

mapfile -t GPU_INDICES < <(nvidia-smi --query-gpu=index --format=csv,noheader | tr -d ' ')
NGPU="${#GPU_INDICES[@]}"
echo "[$(date -u +%H:%M:%SZ)] Stage6-SLoRA Node=$(hostname -s) Job=${SLURM_JOB_ID} NGPU=${NGPU} Capture=${CAPTURE_DIR}"
nvidia-smi --query-gpu=index,uuid,name,memory.total --format=csv > "$WORK/slora-logs/gpu-device-${SLURM_JOB_ID}.csv"
cat "$WORK/slora-logs/gpu-device-${SLURM_JOB_ID}.csv"

PIDS=()
cleanup() {
    for p in "${PIDS[@]:-}"; do
        kill "$p" 2>/dev/null || true
    done
    wait 2>/dev/null || true
    rm -f "ready-${SLURM_JOB_ID}"
}
trap cleanup EXIT
trap 'exit 143' TERM INT HUP

# Start 10-second nvidia-smi HBM & GPU utilization sampler
(
    echo "timestamp,index,utilization.gpu [%],utilization.memory [%],memory.used [MiB],memory.free [MiB],memory.total [MiB],power.draw [W]"
    while true; do
        nvidia-smi --query-gpu=timestamp,index,utilization.gpu,utilization.memory,memory.used,memory.free,memory.total,power.draw --format=csv,noheader,nounits 2>/dev/null || true
        sleep 10
    done
) >> "$WORK/slora-logs/gpu-telemetry-${SLURM_JOB_ID}.csv" &
PIDS+=($!)

printf '%s %s %s %s\n' "$(hostname -s)" "$PORT" "$SLURM_JOB_ID" "$NGPU" > "node-${SLURM_JOB_ID}"

BACKENDS=()
BACKEND_ARGS=()
for i in "${!GPU_INDICES[@]}"; do
    gid="${GPU_INDICES[$i]}"
    rport=$((BASE_PORT + i))
    BACKENDS+=("http://127.0.0.1:${rport}")
    BACKEND_ARGS+=("--backend" "http://127.0.0.1:${rport}")
    rcache="/tmp/vllm-s6slora-${USER}-gpu${i}"
    mkdir -p "$rcache/vllm" "$rcache/inductor" "$rcache/triton" "$rcache/flashinfer" "$rcache/xdg"
    (( i > 0 )) && sleep 6
    echo "[$(date -u +%H:%M:%SZ)] Starting Stage6 S-LoRA vLLM replica $i on GPU $gid port $rport (4 co-resident r=64 LoRAs)"
    PYTHONUNBUFFERED=1 \
        CUDA_VISIBLE_DEVICES="$gid" \
        HOME="$rcache" \
        XDG_CACHE_HOME="$rcache/xdg" \
        VLLM_CACHE_ROOT="$rcache/vllm" \
        TORCHINDUCTOR_CACHE_DIR="$rcache/inductor" \
        TRITON_CACHE_DIR="$rcache/triton" \
        FLASHINFER_WORKSPACE_BASE="$rcache/flashinfer" \
        TMPDIR="$rcache" \
        "$VLLM_PY" "$REPO_DIR/scripts/eval/stage3_rl/serve_rl_vllm.py" \
        --model "$MODEL_DIR" \
        --host 127.0.0.1 \
        --port "$rport" \
        --max-model-len 32768 \
        --gpu-memory-utilization 0.85 \
        --max-num-seqs 48 \
        --max-lora-rank 64 \
        --max-loras 8 \
        --lora-module "ep2=${EP2_DIR}" \
        --lora-module "lo_rl_step_12=${LO_S12_DIR}" \
        --lora-module "mopd_step_8=${MOPD_S8_DIR}" \
        --lora-module "router10=${ROUTER10_DIR}" \
        --active-adapter-file "$WORK/active-adapter.txt" \
        --wave-tag-file "$WORK/active-wave.txt" \
        --token-file "$WORK/endpoint-token" \
        --capture-dir "$CAPTURE_DIR" \
        --capture-logprobs \
        > "replica-${i}-${SLURM_JOB_ID}.log" 2>&1 &
    PIDS+=($!)
done

deadline=$((SECONDS + 780))
for i in "${!BACKENDS[@]}"; do
    url="${BACKENDS[$i]}/health"
    until curl -fsS --max-time 3 "$url" >/dev/null 2>&1; do
        if ! kill -0 "${PIDS[$((i + 1))]}" 2>/dev/null || ((SECONDS >= deadline)); then
            echo "ERROR: Replica $i failed to start!" >&2
            tail -n 60 "replica-${i}-${SLURM_JOB_ID}.log" >&2 || true
            exit 1
        fi
        sleep 4
    done
    echo "[$(date -u +%H:%M:%SZ)] Replica $i healthy ($url)"
done

# Record exact post-load GPU HBM footprint of 1 shared 4B base + 4 r=64 LoRAs + KV pool
nvidia-smi --query-gpu=index,memory.used,memory.free,memory.total --format=csv > "$WORK/slora-logs/gpu-postload-hbm-${SLURM_JOB_ID}.csv"

# Launch Stage 6 Multi-Arm S-LoRA Router on PORT 18186
PYTHONUNBUFFERED=1 "$VLLM_PY" "$REPO_DIR/scripts/eval/stage5_eval328/dp_router_stage6.py" \
    --host 0.0.0.0 \
    --port "$PORT" \
    "${BACKEND_ARGS[@]}" \
    --token-file "$WORK/endpoint-token" \
    --requests-log "$WORK/slora-logs/dp-requests.jsonl" \
    --routing-log "$WORK/slora-logs/routing-decisions.jsonl" \
    --wave-tag-file "$WORK/active-wave.txt" \
    --router-adapter router10 \
    > "router-${SLURM_JOB_ID}.log" 2>&1 &
ROUTER_PID=$!
PIDS+=("$ROUTER_PID")

until curl -fsS --max-time 3 "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; do
    if ! kill -0 "$ROUTER_PID" 2>/dev/null || ((SECONDS >= deadline)); then
        echo "ERROR: dp_router_stage6 failed to start!" >&2
        cat "router-${SLURM_JOB_ID}.log" >&2 || true
        exit 1
    fi
    sleep 2
done

echo "[$(date -u +%H:%M:%SZ)] Running built-in 4-adapter multimodal smoke test across all 3 arms..."
"$VLLM_PY" - "$PORT" "$TOKEN" << 'PY'
import base64, io, json, sys, urllib.request
from PIL import Image

port = int(sys.argv[1])
token = sys.argv[2]
im = Image.new("RGB", (320, 240), (240, 240, 245))
buf = io.BytesIO()
im.save(buf, format="PNG")
b64 = base64.b64encode(buf.getvalue()).decode("ascii")

prompt = (
    "<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>"
    "Instruction: In LibreOffice Writer, make the document title bold and centered.\n\n"
    "Previous actions:\nNone<|im_end|>\n<|im_start|>assistant\n<think>\n"
)

def call(arm: str, wtag: str = "smoke"):
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/{arm}/generate",
        data=json.dumps({
            "text": prompt,
            "image_data": [b64],
            "sampling_params": {"temperature": 0.0, "top_p": 1.0, "max_new_tokens": 24},
        }).encode("utf-8"),
        headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json", "X-G1-Wave-Tag": wtag},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=90) as r:
        assert r.status == 200
        return json.loads(r.read().decode("utf-8"))

r1 = call("arm1_ep2")
assert r1["meta_info"]["adapter"] == "ep2", r1
r2 = call("arm2_lo_s12")
assert r2["meta_info"]["adapter"] == "lo_rl_step_12", r2
r3_t0 = call("arm3_slora")
r3_t1 = call("arm3_slora")  # Turn 1 must hit sticky route cache -> 0 extra router calls!
assert r3_t0["meta_info"]["adapter"] in ("ep2", "lo_rl_step_12", "mopd_step_8"), r3_t0
assert r3_t1["meta_info"]["adapter"] == r3_t0["meta_info"]["adapter"], (r3_t0, r3_t1)
assert "ttft_ms" in r3_t0["meta_info"] and "tpot_ms" in r3_t0["meta_info"], r3_t0
print("STAGE6_4ADAPTER_SMOKE_OK:", {
    "arm1": r1["meta_info"]["adapter"],
    "arm2": r2["meta_info"]["adapter"],
    "arm3": r3_t0["meta_info"]["adapter"],
    "ttft_ms": r3_t0["meta_info"]["ttft_ms"],
})
PY

printf 'READY %s %s %s\n' "$(hostname -s)" "$PORT" "$NGPU" > "ready-${SLURM_JOB_ID}"
echo "[$(date -u +%H:%M:%SZ)] Stage 6 S-LoRA READY: $(cat "ready-${SLURM_JOB_ID}")"

while [[ ! -f "$WORK/STOP" ]]; do
    for p in "${PIDS[@]}"; do
        if ! kill -0 "$p" 2>/dev/null; then
            echo "[$(date -u +%H:%M:%SZ)] Child PID $p exited unexpectedly!" >&2
            exit 1
        fi
    done
    sleep 10
done
echo "[$(date -u +%H:%M:%SZ)] STOP file detected; shutting down cleanly."
