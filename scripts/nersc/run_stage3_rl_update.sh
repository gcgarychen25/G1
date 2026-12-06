#!/usr/bin/env bash
# Stage 3 Online RL 4x A100 (or 2x A100) DDP burst learner entrypoint on Perlmutter compute node.
# Runs one RLOO-N + TIS + frozen-ep2 KL wave update inside the verified sglang+train-venv container.
set -euo pipefail

REPO="${REPO:-/pscratch/sd/u/YOUR_NERSC_USER/g1-stage0-20261127/G1}"
MODEL="${MODEL:-/pscratch/sd/u/YOUR_NERSC_USER/g1-scalecua211/Qwen3.5-4B}"
REF_ADAPTER="${REF_ADAPTER:-/pscratch/sd/u/YOUR_NERSC_USER/g1-stage1-gen/runs/stage1-gpt55-5k-2ep-r64-p2/adapter}"
IMAGE="docker.io/lmsysorg/sglang:v0.5.9-cu129-amd64"
TRAIN_PY="/pscratch/sd/u/YOUR_NERSC_USER/g1-opd/train-venv/bin/python"

INIT_ADAPTER="${1:?init_adapter_dir}"
JOINED_JSONL="${2:?joined_episodes_jsonl}"
IMAGES_DIR="${3:?images_dir}"
OUT_ADAPTER_DIR="${4:?output_adapter_dir}"
OUT_SUMMARY="${5:?output_summary_json}"
LR="${6:-2e-5}"
PPO_EPOCHS="${7:-1}"
BETA_KL="${8:-0.002}"
EPS_HIGH="${9:-0.28}"
TIS_CAP="${10:-2.0}"
ADV_MODE="${11:-grpo_std}"
TERM_DONE_W="${12:-1.0}"
LOSS_NORM_MODE="${13:-trajectory_mean}"
TASKS_PER_STEP="${14:-2}"
ADAM_BETA2="${15:-0.98}"
WEIGHT_DECAY="${16:-0.01}"
INIT_OPTIM="${17:-}"
OUT_OPTIM="${18:-}"
SEED="${19:-42}"

NGPU=$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l | tr -d ' ')
mkdir -p "$(dirname "$OUT_ADAPTER_DIR")" "$(dirname "$OUT_SUMMARY")"
TELEM="$(dirname "$OUT_SUMMARY")/learner-gpu-${SLURM_JOB_ID:-local}.csv"

echo "[$(date -u +%H:%M:%SZ)] Stage3 RL Learner Burst: Node=$(hostname -s) Job=${SLURM_JOB_ID:-local} NGPU=${NGPU}"
echo "  init=$INIT_ADAPTER -> out=$OUT_ADAPTER_DIR"
echo "  joined=$JOINED_JSONL lr=$LR epochs=$PPO_EPOCHS tasks_per_step=$TASKS_PER_STEP loss_norm=$LOSS_NORM_MODE beta_kl=$BETA_KL adv=$ADV_MODE"
echo "  init_optim=${INIT_OPTIM:-none} -> out_optim=${OUT_OPTIM:-none}"
nvidia-smi --query-gpu=index,name,memory.total --format=csv

nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used,power.draw \
    --format=csv,nounits -l 1 > "$TELEM" &
SMI_PID=$!
trap 'kill $SMI_PID 2>/dev/null || true' EXIT

EXTRA_OPTIM_ARGS=()
if [[ -n "$INIT_OPTIM" ]]; then
    EXTRA_OPTIM_ARGS+=(--init-optimizer "$INIT_OPTIM")
fi
if [[ -n "$OUT_OPTIM" ]]; then
    EXTRA_OPTIM_ARGS+=(--output-optimizer "$OUT_OPTIM")
fi
if [[ -n "${LUFFY_TEACHER_BANK:-}" ]]; then
    EXTRA_OPTIM_ARGS+=(--luffy-teacher-bank "$LUFFY_TEACHER_BANK")
    EXTRA_OPTIM_ARGS+=(--luffy-gamma "${LUFFY_GAMMA:-0.1}")
    EXTRA_OPTIM_ARGS+=(--luffy-anneal-solves "${LUFFY_ANNEAL_SOLVES:-1}")
    EXTRA_OPTIM_ARGS+=(--offpolicy-shaping-mode "${OFFPOLICY_SHAPING_MODE:-luffy}")
    EXTRA_OPTIM_ARGS+=(--offpolicy-think-weight "${OFFPOLICY_THINK_WEIGHT:-1.0}")
    EXTRA_OPTIM_ARGS+=(--offpolicy-stop-floor "${OFFPOLICY_STOP_FLOOR:-0.0}")
    EXTRA_OPTIM_ARGS+=(--offpolicy-done-turn-weight "${OFFPOLICY_DONE_TURN_WEIGHT:-1.0}")
    if [[ "${OFFPOLICY_MASK_TOOL_EOS:-0}" == "1" ]]; then
        EXTRA_OPTIM_ARGS+=(--offpolicy-mask-tool-eos)
    fi
    if [[ "${OFFPOLICY_GRAD_BALANCE:-0}" == "1" ]]; then
        EXTRA_OPTIM_ARGS+=(--offpolicy-grad-balance --max-offpolicy-grad-scale "${MAX_OFFPOLICY_GRAD_SCALE:-4.0}")
    fi
fi
if [[ "${NEG_DELIMITER_GUARD:-0}" == "1" ]]; then
    EXTRA_OPTIM_ARGS+=(--neg-delimiter-guard --neg-think-weight "${NEG_THINK_WEIGHT:-1.0}")
fi
if [[ -n "${LUFFY_IMAGES_DIR:-}" ]]; then
    EXTRA_OPTIM_ARGS+=(--luffy-images-dir "$LUFFY_IMAGES_DIR")
fi
if [[ -n "${MAX_TURNS_PER_EPISODE:-}" ]]; then
    EXTRA_OPTIM_ARGS+=(--max-turns-per-episode "$MAX_TURNS_PER_EPISODE")
fi

podman-hpc run --rm --gpu --net=host --ipc=host \
    -v /pscratch/sd/u/YOUR_NERSC_USER:/pscratch/sd/u/YOUR_NERSC_USER \
    -w "$REPO" \
    -e PYTHONPATH="$REPO" \
    -e HF_HUB_OFFLINE=1 \
    -e TRANSFORMERS_OFFLINE=1 \
    -e TOKENIZERS_PARALLELISM=false \
    -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    -e OMP_NUM_THREADS=4 \
    -e SLURM_JOB_ID="${SLURM_JOB_ID:-0}" \
    "$IMAGE" \
    "$TRAIN_PY" -m torch.distributed.run --standalone --nproc_per_node "$NGPU" \
        -m g1.training.online_rl.learner \
        --model-path "$MODEL" \
        --init-adapter "$INIT_ADAPTER" \
        --ref-adapter "$REF_ADAPTER" \
        --joined-jsonl "$JOINED_JSONL" \
        --images-dir "$IMAGES_DIR" \
        --output-adapter-dir "$OUT_ADAPTER_DIR" \
        --out-summary "$OUT_SUMMARY" \
        --lr "$LR" \
        --adam-beta2 "$ADAM_BETA2" \
        --weight-decay "$WEIGHT_DECAY" \
        --ppo-epochs "$PPO_EPOCHS" \
        --tasks-per-step "$TASKS_PER_STEP" \
        --seed "$SEED" \
        --beta-kl "$BETA_KL" \
        --eps-high "$EPS_HIGH" \
        --tis-cap "$TIS_CAP" \
        --advantage-mode "$ADV_MODE" \
        --loss-norm-mode "$LOSS_NORM_MODE" \
        --terminal-done-neg-weight "$TERM_DONE_W" \
        --max-grad-norm 0.5 \
        --max-engine-logp-drift 0.25 \
        "${EXTRA_OPTIM_ARGS[@]}"

echo "[$(date -u +%H:%M:%SZ)] Stage3 RL Learner Burst COMPLETE -> $OUT_ADAPTER_DIR"
