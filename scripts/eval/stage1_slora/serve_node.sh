#!/usr/bin/env bash
# Perlmutter compute-node entrypoint: start DP=NGPU vLLM 0.34.0 S-LoRA replicas + least-inflight router.
# Runs an end-to-end multimodal smoke test across base, ep1, and ep2 before writing ready-$SLURM_JOB_ID.
set -euo pipefail

WORK="${1:?work dir}"
cd "$WORK"
PORT=18186
BASE_PORT=18190
VLLM_PY="/pscratch/sd/u/YOUR_NERSC_USER/g1-opd/flash-next-smoke/env-034/bin/python"
MODEL_DIR="/pscratch/sd/u/YOUR_NERSC_USER/g1-scalecua211/Qwen3.5-4B"
EP1_DIR="/pscratch/sd/u/YOUR_NERSC_USER/g1-stage1-gen/runs/stage1-gpt55-5k-2ep-r64-p1/checkpoints/checkpoint-157"
CKPT240_DIR="/pscratch/sd/u/YOUR_NERSC_USER/g1-stage1-gen/runs/stage1-gpt55-5k-2ep-r64-p2/checkpoints/checkpoint-240"
EP2_DIR="/pscratch/sd/u/YOUR_NERSC_USER/g1-stage1-gen/runs/stage1-gpt55-5k-2ep-r64-p2/adapter"

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export VLLM_NO_USAGE_STATS=1
export VLLM_ALLOW_LONG_MAX_MODEL_LEN=1

IFS= read -r TOKEN < endpoint-token
if [[ ! -f active-adapter.txt ]]; then
    printf 'ep2\n' > active-adapter.txt
fi

mapfile -t GPU_INDICES < <(nvidia-smi --query-gpu=index --format=csv,noheader | tr -d ' ')
NGPU="${#GPU_INDICES[@]}"
echo "[$(date -u +%H:%M:%SZ)] Node=$(hostname -s) Job=${SLURM_JOB_ID} NGPU=${NGPU}"
nvidia-smi --query-gpu=index,uuid,name,memory.total --format=csv > "gpu-device-${SLURM_JOB_ID}.csv"
cat "gpu-device-${SLURM_JOB_ID}.csv"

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

printf '%s %s %s %s\n' "$(hostname -s)" "$PORT" "$SLURM_JOB_ID" "$NGPU" > "node-${SLURM_JOB_ID}"

BACKENDS=()
for i in "${!GPU_INDICES[@]}"; do
    gid="${GPU_INDICES[$i]}"
    rport=$((BASE_PORT + i))
    BACKENDS+=("http://127.0.0.1:${rport}")
    rcache="/tmp/vllm-slora-${SLURM_JOB_ID}-gpu${i}"
    mkdir -p "$rcache/vllm" "$rcache/inductor" "$rcache/triton" "$rcache/flashinfer" "$rcache/xdg"
    echo "[$(date -u +%H:%M:%SZ)] Starting vLLM S-LoRA replica $i on GPU $gid port $rport (cache=$rcache)"
    CUDA_VISIBLE_DEVICES="$gid" \
        HOME="$rcache" \
        XDG_CACHE_HOME="$rcache/xdg" \
        VLLM_CACHE_ROOT="$rcache/vllm" \
        TORCHINDUCTOR_CACHE_DIR="$rcache/inductor" \
        TRITON_CACHE_DIR="$rcache/triton" \
        FLASHINFER_WORKSPACE_BASE="$rcache/flashinfer" \
        TMPDIR="$rcache" \
        "$VLLM_PY" "$WORK/serve_slora_vllm.py" \
        --model "$MODEL_DIR" \
        --host 127.0.0.1 \
        --port "$rport" \
        --max-model-len 32768 \
        --gpu-memory-utilization 0.85 \
        --max-num-seqs 32 \
        --max-lora-rank 64 \
        --lora-module "ep1=${EP1_DIR}" \
        --lora-module "ckpt240=${CKPT240_DIR}" \
        --lora-module "ep2=${EP2_DIR}" \
        --active-adapter-file "$WORK/active-adapter.txt" \
        --token-file "$WORK/endpoint-token" \
        > "replica-${i}-${SLURM_JOB_ID}.log" 2>&1 &
    PIDS+=($!)
done

# Wait for every replica to become healthy
deadline=$((SECONDS + 360))
for i in "${!BACKENDS[@]}"; do
    url="${BACKENDS[$i]}/health"
    until curl -fsS --max-time 3 "$url" >/dev/null 2>&1; do
        if ! kill -0 "${PIDS[$i]}" 2>/dev/null || ((SECONDS >= deadline)); then
            echo "ERROR: Replica $i failed to start!" >&2
            tail -n 60 "replica-${i}-${SLURM_JOB_ID}.log" >&2 || true
            exit 1
        fi
        sleep 3
    done
    echo "[$(date -u +%H:%M:%SZ)] Replica $i healthy ($url)"
done

# Start least-inflight DP router on port 18186
BACKENDS_CSV="$(IFS=,; echo "${BACKENDS[*]}")"
"$VLLM_PY" "$WORK/dp_router.py" \
    --host 0.0.0.0 \
    --port "$PORT" \
    --backends "$BACKENDS_CSV" \
    --token-file "$WORK/endpoint-token" \
    --stats-log "$WORK/router-${SLURM_JOB_ID}.tsv" \
    > "router-${SLURM_JOB_ID}.log" 2>&1 &
ROUTER_PID=$!
PIDS+=($ROUTER_PID)

until curl -fsS --max-time 3 "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; do
    if ! kill -0 "$ROUTER_PID" 2>/dev/null; then
        echo "ERROR: Router failed to start!" >&2
        tail -n 40 "router-${SLURM_JOB_ID}.log" >&2 || true
        exit 1
    fi
    sleep 1
done

# Built-in S-LoRA multimodal smoke test across base, ep1, ep2
"$VLLM_PY" - << PY > "smoke-${SLURM_JOB_ID}.json"
import base64, io, json, urllib.request
from PIL import Image, ImageDraw
from transformers import AutoProcessor

tok = open("endpoint-token").read().strip()
proc = AutoProcessor.from_pretrained("${MODEL_DIR}", local_files_only=True)
img = Image.new("RGB", (1920, 1080), (30, 44, 70))
ImageDraw.Draw(img).rectangle([40, 40, 400, 120], fill=(230, 230, 230))
buf = io.BytesIO()
img.save(buf, format="PNG")
b64 = base64.b64encode(buf.getvalue()).decode("ascii")

msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "Click the top-left rectangle."}]}]
prompt = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True)

results = {}
for adapter in ("base", "ep1", "ep2"):
    req = urllib.request.Request(
        "http://127.0.0.1:${PORT}/generate",
        data=json.dumps({
            "text": prompt,
            "image_data": [f"data:image/png;base64,{b64}"],
            "sampling_params": {"temperature": 0.0, "max_new_tokens": 96},
            "adapter": adapter,
        }).encode(),
        headers={"Authorization": f"Bearer {tok}", "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=60) as r:
        body = json.loads(r.read().decode())
    results[adapter] = {
        "meta_info": body["meta_info"],
        "text_preview": body["text"][:200],
    }
assert results["base"]["text_preview"] != results["ep2"]["text_preview"], "Base and ep2 produced identical smoke text!"
print(json.dumps(results, indent=2))
PY
echo "[$(date -u +%H:%M:%SZ)] S-LoRA smoke test PASSED:"
cat "smoke-${SLURM_JOB_ID}.json"

# Start 1s GPU telemetry sampler
TZ=UTC nvidia-smi --query-gpu=timestamp,index,utilization.gpu,utilization.memory,memory.used,power.draw \
    --format=csv,nounits -l 1 > "gpu-${SLURM_JOB_ID}.csv" &
PIDS+=($!)

printf 'READY %s %s %s\n' "$(hostname -s)" "$PORT" "$NGPU" > "ready-${SLURM_JOB_ID}"
echo "[$(date -u +%H:%M:%SZ)] ALL $NGPU S-LoRA REPLICAS + ROUTER READY on $(hostname -s):$PORT"

# Keep alive until STOP file appears or router/replica dies
while true; do
    if [[ -f "$WORK/STOP" ]]; then
        echo "[$(date -u +%H:%M:%SZ)] Received STOP signal."
        break
    fi
    if ! kill -0 "$ROUTER_PID" 2>/dev/null; then
        echo "ERROR: DP router exited unexpectedly!" >&2
        exit 1
    fi
    sleep 2
done
