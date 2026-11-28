#!/usr/bin/env bash
# Stage 2 Perlmutter compute-node entrypoint:
# Start DP=NGPU vLLM 0.34.0 S-LoRA replicas serving:
#   base + ep2 + specialist_office + specialist_multiapp + general_matched_ctrl
# PLUS live Step-0 Zero-Shot Semantic Router inside dp_router.py (`active-adapter.txt = routed`).
set -euo pipefail

WORK="${1:?work dir}"
cd "$WORK"
PORT=18186
BASE_PORT=18190
VLLM_PY="/pscratch/sd/u/YOUR_NERSC_USER/g1-opd/flash-next-smoke/env-034/bin/python"
MODEL_DIR="/pscratch/sd/u/YOUR_NERSC_USER/g1-scalecua211/Qwen3.5-4B"

# Adapter paths passed via env vars (defaults point to Stage 1 ep2 + Stage 2 champions)
EP2_DIR="${EP2_DIR:-/pscratch/sd/u/YOUR_NERSC_USER/g1-stage1-gen/runs/stage1-gpt55-5k-2ep-r64-p2/adapter}"
OFFICE_DIR="${OFFICE_DIR:?Set OFFICE_DIR to winning specialist_office adapter}"
MULTIAPP_DIR="${MULTIAPP_DIR:?Set MULTIAPP_DIR to winning specialist_multiapp adapter}"
CTRL_DIR="${CTRL_DIR:?Set CTRL_DIR to general_matched_ctrl adapter}"
ROUTER_ADAPTER="${ROUTER_ADAPTER:-base}"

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

LORA_ARGS=(
    --lora-module "ep2=${EP2_DIR}"
    --lora-module "specialist_office=${OFFICE_DIR}"
    --lora-module "specialist_multiapp=${MULTIAPP_DIR}"
    --lora-module "general_matched_ctrl=${CTRL_DIR}"
)
if [[ "$ROUTER_ADAPTER" != "base" && -n "${ROUTER_ADAPTER_DIR:-}" ]]; then
    LORA_ARGS+=(--lora-module "${ROUTER_ADAPTER}=${ROUTER_ADAPTER_DIR}")
fi

BACKENDS=()
for i in "${!GPU_INDICES[@]}"; do
    gid="${GPU_INDICES[$i]}"
    rport=$((BASE_PORT + i))
    BACKENDS+=("http://127.0.0.1:${rport}")
    rcache="/tmp/vllm-slora-${SLURM_JOB_ID}-gpu${i}"
    mkdir -p "$rcache/vllm" "$rcache/inductor" "$rcache/triton" "$rcache/flashinfer" "$rcache/xdg"
    echo "[$(date -u +%H:%M:%SZ)] Starting Stage 2 vLLM S-LoRA replica $i on GPU $gid port $rport"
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
        "${LORA_ARGS[@]}" \
        --active-adapter-file "$WORK/active-adapter.txt" \
        --token-file "$WORK/endpoint-token" \
        > "replica-${i}-${SLURM_JOB_ID}.log" 2>&1 &
    PIDS+=($!)
done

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

BACKENDS_CSV="$(IFS=,; echo "${BACKENDS[*]}")"
"$VLLM_PY" "$WORK/dp_router.py" \
    --host 0.0.0.0 \
    --port "$PORT" \
    --backends "$BACKENDS_CSV" \
    --token-file "$WORK/endpoint-token" \
    --active-adapter-file "$WORK/active-adapter.txt" \
    --routing-log "$WORK/routing-decisions-${SLURM_JOB_ID}.jsonl" \
    --router-adapter "$ROUTER_ADAPTER" \
    --stats-log "$WORK/router-${SLURM_JOB_ID}.tsv" \
    > "router-${SLURM_JOB_ID}.log" 2>&1 &
ROUTER_PID=$!
PIDS+=($ROUTER_PID)

until curl -fsS --max-time 3 "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; do
    if ! kill -0 "$ROUTER_PID" 2>/dev/null; then
        echo "ERROR: DP Router failed to start!" >&2
        tail -n 40 "router-${SLURM_JOB_ID}.log" >&2 || true
        exit 1
    fi
    sleep 1
done

# Smoke test all 5 adapters + live Step-0 routed mode
"$VLLM_PY" - << PY > "smoke-${SLURM_JOB_ID}.json"
import base64, io, json, pathlib, urllib.request
from PIL import Image, ImageDraw
from transformers import AutoProcessor

tok = open("endpoint-token").read().strip()
proc = AutoProcessor.from_pretrained("${MODEL_DIR}", local_files_only=True)
img = Image.new("RGB", (1920, 1080), (30, 44, 70))
ImageDraw.Draw(img).rectangle([40, 40, 400, 120], fill=(230, 230, 230))
buf = io.BytesIO()
img.save(buf, format="PNG")
b64 = base64.b64encode(buf.getvalue()).decode("ascii")

def call(prompt, adapter=None):
    payload = {
        "text": prompt,
        "image_data": [f"data:image/png;base64,{b64}"],
        "sampling_params": {"temperature": 0.0, "max_new_tokens": 48},
    }
    if adapter is not None:
        payload["adapter"] = adapter
    req = urllib.request.Request(
        "http://127.0.0.1:${PORT}/generate",
        data=json.dumps(payload).encode(),
        headers={"Authorization": f"Bearer {tok}", "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read().decode())

msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "Instruction: Sum column B in LibreOffice Calc.\n\nPrevious actions:\nNone"}]}]
prompt = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True)

results = {}
for adapter in ("base", "ep2", "specialist_office", "specialist_multiapp", "general_matched_ctrl"):
    body = call(prompt, adapter=adapter)
    results[adapter] = {"meta_info": body["meta_info"], "text_preview": body["text"][:120]}

# Test live routed mode end-to-end
pathlib.Path("active-adapter.txt").write_text("routed\n")
body_routed = call(prompt, adapter=None)
results["routed_smoke"] = {"meta_info": body_routed["meta_info"], "text_preview": body_routed["text"][:120]}
# Reset cache & default back to ep2
req_reset = urllib.request.Request(
    "http://127.0.0.1:${PORT}/reset_route_cache",
    data=b"{}",
    headers={"Authorization": f"Bearer {tok}", "Content-Type": "application/json"},
    method="POST",
)
urllib.request.urlopen(req_reset, timeout=10).read()
pathlib.Path("active-adapter.txt").write_text("ep2\n")
print(json.dumps(results, indent=2))
PY
echo "[$(date -u +%H:%M:%SZ)] Stage 2 S-LoRA + Live Routed smoke test PASSED:"
cat "smoke-${SLURM_JOB_ID}.json"

TZ=UTC nvidia-smi --query-gpu=timestamp,index,utilization.gpu,utilization.memory,memory.used,power.draw \
    --format=csv,nounits -l 1 > "gpu-${SLURM_JOB_ID}.csv" &
PIDS+=($!)

printf 'READY %s %s %s\n' "$(hostname -s)" "$PORT" "$NGPU" > "ready-${SLURM_JOB_ID}"
echo "[$(date -u +%H:%M:%SZ)] ALL $NGPU STAGE 2 S-LoRA REPLICAS + ROUTER READY on $(hostname -s):$PORT"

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
