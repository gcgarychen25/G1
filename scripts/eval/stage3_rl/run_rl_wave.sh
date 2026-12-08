#!/usr/bin/env bash
# Execute a single Stage 3 RL rollout wave (or Step 3.0 diagnostic arm) on GCP VM against the
# live Perlmutter Stage 3 S-LoRA vLLM server with 0-second LoRA hot-swap and exact logprob capture.
#
# Usage:
#   run_rl_wave.sh <run_dir> <wave_tag> <adapter_spec> <remote_parquet> <group_size> <temp> <top_p> [concurrency] [boot_par]
#
# Examples:
#   run_rl_wave.sh output/stage3-rl/step30 wave_00_t07 ep2 splits/waves/wave_00.parquet 4 0.7 0.95 64 8
#   run_rl_wave.sh output/stage3-rl/waves  wave_01_rl0 rl_step_1=/pscratch/.../adapter splits/waves/wave_01.parquet 4 0.7 0.95 64 8
set -euo pipefail
umask 077

run_dir="${1:?run_dir}"
wave_tag="${2:?wave_tag}"
adapter_spec="${3:?adapter_spec}"       # "ep2" or "rl_step_1=/pscratch/.../adapter"
remote_parquet="${4:?remote_parquet}"   # relative to ~/g1-stage3-rl, e.g. splits/waves/wave_00.parquet
group_size="${5:?group_size}"           # e.g. 4
temp="${6:?temp}"                       # e.g. 0.7 or 1.0
top_p="${7:?top_p}"                     # e.g. 0.95 or 1.0
concurrency="${8:-64}"
boot_par="${9:-8}"
seed="${10:-42}"

adapter_name="${adapter_spec%%=*}"
stage="$(cd "$(dirname "$0")" && pwd)"
vm="${G1_GCP_VM:-g1-harbor-cpu}"
gcp_project="${G1_GCP_PROJECT:-your-gcp-project-1}"
cloud=("--project=${gcp_project}" --zone="${G1_GCP_ZONE:-us-central1-a}" --quiet)
nssh=(ssh -o BatchMode=yes -o ForwardAgent=no -o ConnectTimeout=15 -o ServerAliveInterval=30 -o ServerAliveCountMax=3 perlmutter)
gssh=(gcloud compute ssh "$vm" "${cloud[@]}" --tunnel-through-iap --strict-host-key-checking=yes --ssh-flag='-o ConnectTimeout=25' --ssh-flag='-o ServerAliveInterval=30' --ssh-flag='-o ServerAliveCountMax=10' --ssh-flag='-o TCPKeepAlive=yes')

read -r job_id nersc_work gcp_run listen_port < <(python3 - "$run_dir/session.json" << 'PY'
import json, sys
d = json.load(open(sys.argv[1]))
print(d["slurm_job_id"], d["nersc_work"], d["gcp_run"], d["relay_listen_port"])
PY
)

wave_dir="$run_dir/waves/$wave_tag"
mkdir -p "$wave_dir"
printf '%s\n' "$wave_tag" > "$run_dir/current-wave.txt" 2>/dev/null || true

echo "[$(date -u +%H:%M:%SZ)] Hot-swapping Perlmutter S-LoRA -> adapter=${adapter_spec}, wave=${wave_tag} (0s restart)"
"${nssh[@]}" "printf '%s\n' '$adapter_spec' > \"\$SCRATCH/$nersc_work/active-adapter.txt\" && printf '%s\n' '$wave_tag' > \"\$SCRATCH/$nersc_work/active-wave.txt\""

for _ in {1..15}; do
    if curl -fsS --max-time 4 "http://127.0.0.1:${listen_port}/v1/models" > "$wave_dir/model-endpoint.json" 2>/dev/null; then
        if grep -q "\"slora-${adapter_name}\"" "$wave_dir/model-endpoint.json"; then
            break
        fi
    fi
    sleep 1
done
grep -q "\"slora-${adapter_name}\"" "$wave_dir/model-endpoint.json"
echo "[$(date -u +%H:%M:%SZ)] S-LoRA endpoint verified via relay: slora-${adapter_name}"

# Clean any orphan lite-env containers before wave start
"${gssh[@]}" --command="orphans=\$(sudo -n docker ps -aq --filter name=lite-env); if [ -n \"\$orphans\" ]; then sudo -n docker rm -f -v \$orphans >/dev/null; fi; sudo -n docker system prune -f --volumes >/dev/null 2>&1 || true" >/dev/null 2>&1 || true

# Note: pass --group-shared-seed false so G>1 rollouts get independent env/sampling seeds
# (matching CUA-Lite README.md; harmlessly ignored on eval splits).
shared_seed_flag=""
if (( group_size > 1 )); then
    shared_seed_flag="--group-shared-seed false"
fi
sampling_json="{\"temperature\":${temp},\"top_p\":${top_p},\"max_new_tokens\":2048}"
begin_epoch="$(date +%s.%N)"
printf '%s\t%s\t%s\tG=%s\tT=%s\tp=%s\tc=%s\t%s\n' "$wave_tag" "$adapter_name" "$remote_parquet" "$group_size" "$temp" "$top_p" "$concurrency" "$begin_epoch" >> "$wave_dir/attempts.tsv"

remote_cmd=$(cat <<EOF
set -euo pipefail
stage="\$HOME/g1-stage3-rl"
suite="\$HOME/g1-public-five-20261126/cua"
proc="\$HOME/g1-public-five-20261126/processor"
out="\$stage/$gcp_run/$wave_tag"
mkdir -p "\$out"
curl -fsS --max-time 6 http://127.0.0.1:30012/v1/models | grep -q "slora-${adapter_name}"
sudo -n "\$suite/.venv/bin/python" "\$stage/vm-sampler.py" >> "\$out/vm.jsonl" &
sampler=\$!
cleanup_remote() {
    kill "\$sampler" 2>/dev/null || true
    wait "\$sampler" 2>/dev/null || true
}
trap cleanup_remote EXIT
cd "\$suite"
runner="\$stage/run_rollout_hardened.py"
extra_jsonl=""
if [ -f "\$stage/run_rollout_stage4.py" ]; then
    runner="\$stage/run_rollout_stage4.py"
fi
if [ -f "\$stage/g1_extra_tasks.jsonl" ]; then
    extra_jsonl="\$stage/g1_extra_tasks.jsonl"
fi
sudo -n env \
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 \
    G1_BOOT_PARALLELISM=$boot_par G1_CDP_MAX_ATTEMPTS=25 G1_CDP_RETRY_SLEEP_S=2.0 \
    G1_EXTRA_TASKS_JSONL="\$extra_jsonl" \
    timeout --signal=TERM --kill-after=30 ${WAVE_TIMEOUT_S:-4800} \
    "\$suite/.venv/bin/python" "\$runner" \
    --model-id Qwen/Qwen3.5-4B --model-path "\$proc" \
    --env-id lite.osworld --sglang-server-url http://127.0.0.1:30012 \
    --prompt-data "\$stage/$remote_parquet" \
    --group-size $group_size $shared_seed_flag --seed $seed --concurrency $concurrency \
    --config-path "\$stage/desktop.use.highr.i1.reasoning.yaml" \
    --sampling-kwargs '$sampling_json' \
    --log-root "\$out/rollout" --save-video false \
    --min-valid-frac 0.85 --max-attempts 3
EOF
)

echo "[$(date -u +%H:%M:%SZ)] Launching wave=$wave_tag adapter=$adapter_name parquet=$remote_parquet G=$group_size T=$temp top_p=$top_p c=$concurrency"
rc=0
"${gssh[@]}" --ssh-flag='-o ExitOnForwardFailure=yes' --ssh-flag="-R 127.0.0.1:30012:127.0.0.1:${listen_port}" \
    --command="$remote_cmd" > "$wave_dir/rollout-stdout.log" 2>&1 || rc=$?
end_epoch="$(date +%s.%N)"
printf 'END\t%s\t%s\trc=%s\n' "$wave_tag" "$end_epoch" "$rc" >> "$wave_dir/attempts.tsv"
echo "[$(date -u +%H:%M:%SZ)] Finished wave=$wave_tag rc=$rc"

# Pull lightweight text-only trace archive (~1-2 MiB, excludes heavy PNGs since Perlmutter already deduplicated them!)
"${gssh[@]}" --command="cd \$HOME/g1-stage3-rl/$gcp_run/$wave_tag && sudo -n tar --exclude='*.png' --exclude='*.jpg' --exclude='*.mp4' -czf - --ignore-failed-read vm.jsonl rollout" \
    > "$wave_dir/traces-text.tar.gz" 2>"$wave_dir/traces-copy.log" || true

# Run instant behavioral + pass@G + active-group diagnostic locally
python3 "$stage/analyze_wave.py" \
    --traces "$wave_dir/traces-text.tar.gz" \
    --out-summary "$wave_dir/wave-summary.json" || true

exit "$rc"
