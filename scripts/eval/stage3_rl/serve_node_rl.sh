#!/usr/bin/env bash
# Perlmutter compute-node entrypoint for Stage 3 Online RL serving.
# Starts DP=NGPU vLLM 0.34.0 S-LoRA replicas (default 1x A100 via shared_interactive for
# maximum GPU efficiency; supports 2x or 4x seamlessly) with:
#   - logprobs=1 capture + dedup PNG capture on $PSCRATCH
#   - dynamic 0-second LoRA hot-swap via active-adapter.txt ("name" or "name=/abs/path")
#   - wave-tag stamping via active-wave.txt
# Runs a built-in multimodal + logprobs + hot-swap smoke test before writing ready-$SLURM_JOB_ID.
set -euo pipefail

WORK="${1:?work dir}"
cd "$WORK"
PORT=18186
BASE_PORT=18190
VLLM_PY="/pscratch/sd/u/YOUR_NERSC_USER/g1-opd/flash-next-smoke/env-034/bin/python"
MODEL_DIR="/pscratch/sd/u/YOUR_NERSC_USER/g1-scalecua211/Qwen3.5-4B"
EP2_DIR="/pscratch/sd/u/YOUR_NERSC_USER/g1-stage1-gen/runs/stage1-gpt55-5k-2ep-r64-p2/adapter"
CAPTURE_DIR="${2:-$WORK/rl-capture}"

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export VLLM_NO_USAGE_STATS=1
export VLLM_ALLOW_LONG_MAX_MODEL_LEN=1

mkdir -p "$CAPTURE_DIR"
IFS= read -r TOKEN < endpoint-token
if [[ ! -f active-adapter.txt ]]; then
    printf 'ep2\n' > active-adapter.txt
fi
if [[ ! -f active-wave.txt ]]; then
    printf 'smoke\n' > active-wave.txt
fi

mapfile -t GPU_INDICES < <(nvidia-smi --query-gpu=index --format=csv,noheader | tr -d ' ')
NGPU="${#GPU_INDICES[@]}"
echo "[$(date -u +%H:%M:%SZ)] Stage3-RL Node=$(hostname -s) Job=${SLURM_JOB_ID} NGPU=${NGPU} Capture=${CAPTURE_DIR}"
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
    rcache="/tmp/vllm-s3rl-${USER}-gpu${i}"
    mkdir -p "$rcache/vllm" "$rcache/inductor" "$rcache/triton" "$rcache/flashinfer" "$rcache/xdg"
    (( i > 0 )) && sleep 6
    echo "[$(date -u +%H:%M:%SZ)] Starting Stage3 RL vLLM replica $i on GPU $gid port $rport (cache=$rcache)"
    PYTHONUNBUFFERED=1 \
        CUDA_VISIBLE_DEVICES="$gid" \
        HOME="$rcache" \
        XDG_CACHE_HOME="$rcache/xdg" \
        VLLM_CACHE_ROOT="$rcache/vllm" \
        TORCHINDUCTOR_CACHE_DIR="$rcache/inductor" \
        TRITON_CACHE_DIR="$rcache/triton" \
        FLASHINFER_WORKSPACE_BASE="$rcache/flashinfer" \
        TMPDIR="$rcache" \
        "$VLLM_PY" "$WORK/serve_rl_vllm.py" \
        --model "$MODEL_DIR" \
        --host 127.0.0.1 \
        --port "$rport" \
        --max-model-len 32768 \
        --gpu-memory-utilization 0.85 \
        --max-num-seqs 32 \
        --max-lora-rank 64 \
        --max-loras 8 \
        --lora-module "ep2=${EP2_DIR}" \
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

# Built-in Stage 3 smoke test: verifies multimodal generation, logprobs=1 capture,
# dynamic 0s LoRA hot-swap via name=/path, and turns-gpu*.jsonl recording.
"$VLLM_PY" - << PY > "smoke-${SLURM_JOB_ID}.json"
import base64, glob, io, json, pathlib, urllib.request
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

def call(adapter_spec, temp=0.0):
    req = urllib.request.Request(
        "http://127.0.0.1:${PORT}/generate",
        data=json.dumps({
            "text": prompt,
            "image_data": [f"data:image/png;base64,{b64}"],
            "sampling_params": {"temperature": temp, "top_p": 1.0, "max_new_tokens": 48, "sampling_seed": 123},
            "adapter": adapter_spec,
            "return_logprob": True,
        }).encode(),
        headers={"Authorization": f"Bearer {tok}", "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read().decode())

before_turns = sum(len(pathlib.Path(f).read_text().splitlines()) for f in glob.glob("${CAPTURE_DIR}/turns-*.jsonl"))
before_pngs = len(glob.glob("${CAPTURE_DIR}/images/*.png"))

r_ep2 = call("ep2", temp=0.7)
r_hot = call("ep2_hotswap=${EP2_DIR}", temp=0.7)
assert r_ep2["meta_info"]["has_logprobs"] is True
assert len(r_ep2["meta_info"]["output_token_logprobs"]) == r_ep2["meta_info"]["completion_tokens"] > 0
assert r_hot["meta_info"]["adapter"] == "ep2_hotswap"
assert r_hot["meta_info"]["adapter_int_id"] != r_ep2["meta_info"]["adapter_int_id"]

turn_files = sorted(glob.glob("${CAPTURE_DIR}/turns-*.jsonl"))
assert turn_files, "No turns-*.jsonl written!"
rec_count = sum(len(pathlib.Path(f).read_text().splitlines()) for f in turn_files)
assert rec_count - before_turns >= 2, f"Expected >=2 new recorded turns, got {rec_count - before_turns}"
png_files = sorted(glob.glob("${CAPTURE_DIR}/images/*.png"))
added_pngs = len(png_files) - before_pngs
assert added_pngs in {0, 1}, f"Expected 0 or 1 newly deduplicated smoke PNG, got {added_pngs} (total={len(png_files)})"

print(json.dumps({
    "ep2_meta": {k: v for k, v in r_ep2["meta_info"].items() if k != "output_token_logprobs"},
    "hotswap_meta": {k: v for k, v in r_hot["meta_info"].items() if k != "output_token_logprobs"},
    "recorded_turns_total": rec_count,
    "recorded_turns_added": rec_count - before_turns,
    "dedup_pngs_total": len(png_files),
    "dedup_pngs_added": added_pngs,
    "sample_logprob_0": r_ep2["meta_info"]["output_token_logprobs"][0],
}, indent=2))
PY
echo "[$(date -u +%H:%M:%SZ)] Stage 3 RL smoke test PASSED:"
cat "smoke-${SLURM_JOB_ID}.json"

# Reset active-adapter & active-wave cleanly after smoke test
printf 'ep2\n' > active-adapter.txt
printf 'idle\n' > active-wave.txt

TZ=UTC nvidia-smi --query-gpu=timestamp,index,utilization.gpu,utilization.memory,memory.used,power.draw \
    --format=csv,nounits -l 1 > "gpu-${SLURM_JOB_ID}.csv" &
PIDS+=($!)

printf 'READY %s %s %s\n' "$(hostname -s)" "$PORT" "$NGPU" > "ready-${SLURM_JOB_ID}"
echo "[$(date -u +%H:%M:%SZ)] ALL $NGPU Stage3 RL S-LoRA REPLICAS + ROUTER READY on $(hostname -s):$PORT"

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
