#!/usr/bin/env bash
# Run one OSWorld slice on ONE GCP VM (`g1-harbor-cpu` in `$GCP_PROJECT`):
#   - mode="concurrent_3arm": launches 3 concurrent rollout workers (`c=16, boot_par=2` each = 48 VMs)
#     against ports 30011 (`arm1_ep2`), 30012 (`arm2_lo_s12`), and 30013 (`arm3_slora`), then archives
#     ALL evaluation traces (`traces-text.tar.gz` + `wave-summary.json`) for every arm.
#   - mode="baseline_1lora": launches 1 rollout worker (`c=48, boot_par=6`) against port 30014
#     (`baseline_1lora`) for controlled `k=1` homogeneous vs `k=4` multi-LoRA latency comparison.
set -euo pipefail
umask 077

gcp_project="${1:?gcp_project}"
slice_dir="${2:?local slice output dir}"
wave_tag="${3:?wave_tag}"
remote_parquet="${4:?remote_parquet (relative to ~/g1-stage3-rl)}"
seed="${5:?seed}"
relay_base_port="${6:-18891}"
mode="${7:-concurrent_3arm}"
per_arm_conc="${8:-16}"
per_arm_boot="${9:-2}"

stage3_dir="$(cd "$(dirname "$0")/../stage3_rl" && pwd)"
vm="${G1_GCP_VM:-g1-harbor-cpu}"
cloud=("--project=${gcp_project}" --zone="${G1_GCP_ZONE:-us-central1-a}" --quiet)
gssh=(
    gcloud compute ssh "$vm" "${cloud[@]}" --tunnel-through-iap --strict-host-key-checking=yes
    --ssh-flag='-o ConnectTimeout=25'
    --ssh-flag='-o ServerAliveInterval=15'
    --ssh-flag='-o ServerAliveCountMax=20'
    --ssh-flag='-o TCPKeepAlive=yes'
)

mkdir -p "$slice_dir"
p1=$((relay_base_port + 0))
p2=$((relay_base_port + 1))
p3=$((relay_base_port + 2))
p4=$((relay_base_port + 3))

# Pre-clean orphan containers on this VM before slice start
"${gssh[@]}" --command='
orphans=$(sudo -n docker ps -aq --filter name=lite-env || true)
if [ -n "$orphans" ]; then sudo -n docker rm -f -v $orphans >/dev/null 2>&1 || true; fi
sudo -n docker system prune -f --volumes >/dev/null 2>&1 || true
' >/dev/null 2>&1 || true

sampling_json='{"temperature":0.0,"top_p":1.0,"max_new_tokens":2048}'
begin_epoch="$(date +%s.%N)"
printf 'START\t%s\t%s\t%s\tseed=%s\tmode=%s\t%s\n' "$gcp_project" "$wave_tag" "$remote_parquet" "$seed" "$mode" "$begin_epoch" >> "$slice_dir/attempts.tsv"

if [[ "$mode" == "baseline_1lora" ]]; then
    mkdir -p "$slice_dir/baseline_1lora"
    remote_cmd=$(cat <<EOF
set -euo pipefail
stage="\$HOME/g1-stage3-rl"
suite="\$HOME/g1-public-five-20261126/cua"
proc="\$HOME/g1-public-five-20261126/processor"
out="\$stage/stage6-eval328/$wave_tag/baseline_1lora"
sudo -n rm -rf "\$out"
mkdir -p "\$out"
curl -fsS --max-time 8 http://127.0.0.1:30014/v1/models | grep -q "slora-baseline_1lora"
sudo -n "\$suite/.venv/bin/python" "\$stage/vm-sampler.py" >> "\$out/vm.jsonl" &
sampler=\$!
trap 'kill "\$sampler" 2>/dev/null || true; wait "\$sampler" 2>/dev/null || true' EXIT
cd "\$suite"
runner="\$stage/run_rollout_hardened.py"
[ -f "\$stage/run_rollout_stage4.py" ] && runner="\$stage/run_rollout_stage4.py"
sudo -n env \
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 \
    G1_BOOT_PARALLELISM=6 G1_CDP_MAX_ATTEMPTS=25 G1_CDP_RETRY_SLEEP_S=2.0 \
    timeout --signal=TERM --kill-after=30 2700 \
    "\$suite/.venv/bin/python" "\$runner" \
    --model-id Qwen/Qwen3.5-4B --model-path "\$proc" \
    --env-id lite.osworld --sglang-server-url http://127.0.0.1:30014 \
    --prompt-data "\$stage/$remote_parquet" \
    --group-size 1 --seed $seed --concurrency 48 \
    --config-path "\$stage/desktop.use.highr.i1.reasoning.yaml" \
    --sampling-kwargs '$sampling_json' \
    --log-root "\$out/rollout" --save-video false \
    --min-valid-frac 0.85 --max-attempts 3
EOF
)
    rc=0
    "${gssh[@]}" \
        --ssh-flag='-o ExitOnForwardFailure=yes' \
        --ssh-flag="-R 127.0.0.1:30014:127.0.0.1:${p4}" \
        --command="$remote_cmd" > "$slice_dir/baseline_1lora/rollout-stdout.log" 2>&1 || rc=$?

    "${gssh[@]}" --command="cd \$HOME/g1-stage3-rl/stage6-eval328/$wave_tag/baseline_1lora && sudo -n tar --exclude='*.png' --exclude='*.jpg' --exclude='*.mp4' -czf - --ignore-failed-read vm.jsonl rollout" \
        > "$slice_dir/baseline_1lora/traces-text.tar.gz" 2>"$slice_dir/baseline_1lora/traces-copy.log" || true
    python3 "$stage3_dir/analyze_wave.py" \
        --traces "$slice_dir/baseline_1lora/traces-text.tar.gz" \
        --out-summary "$slice_dir/baseline_1lora/wave-summary.json" || true
    end_epoch="$(date +%s.%N)"
    printf 'END\t%s\t%s\trc=%s\t%s\n' "$gcp_project" "$wave_tag" "$rc" "$end_epoch" >> "$slice_dir/attempts.tsv"
    exit "$rc"
fi

mkdir -p "$slice_dir/arm1_ep2" "$slice_dir/arm2_lo_s12" "$slice_dir/arm3_slora"
remote_cmd=$(cat <<EOF
set -euo pipefail
stage="\$HOME/g1-stage3-rl"
suite="\$HOME/g1-public-five-20261126/cua"
proc="\$HOME/g1-public-five-20261126/processor"
base_out="\$stage/stage6-eval328/$wave_tag"
sudo -n rm -rf "\$base_out"
mkdir -p "\$base_out/arm1_ep2" "\$base_out/arm2_lo_s12" "\$base_out/arm3_slora"

curl -fsS --max-time 8 http://127.0.0.1:30011/v1/models | grep -q "slora-arm1_ep2"
curl -fsS --max-time 8 http://127.0.0.1:30012/v1/models | grep -q "slora-arm2_lo_s12"
curl -fsS --max-time 8 http://127.0.0.1:30013/v1/models | grep -q "slora-arm3_slora"

sudo -n "\$suite/.venv/bin/python" "\$stage/vm-sampler.py" >> "\$base_out/vm.jsonl" &
sampler=\$!
cleanup_remote() {
    kill "\$sampler" 2>/dev/null || true
    wait "\$sampler" 2>/dev/null || true
}
trap cleanup_remote EXIT

cd "\$suite"
runner="\$stage/run_rollout_hardened.py"
[ -f "\$stage/run_rollout_stage4.py" ] && runner="\$stage/run_rollout_stage4.py"

run_one_arm() {
    local arm="\$1"
    local port="\$2"
    sudo -n env \
        HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 \
        G1_BOOT_PARALLELISM=$per_arm_boot G1_CDP_MAX_ATTEMPTS=25 G1_CDP_RETRY_SLEEP_S=2.0 \
        timeout --signal=TERM --kill-after=30 5400 \
        "\$suite/.venv/bin/python" "\$runner" \
        --model-id Qwen/Qwen3.5-4B --model-path "\$proc" \
        --env-id lite.osworld --sglang-server-url "http://127.0.0.1:\${port}" \
        --prompt-data "\$stage/$remote_parquet" \
        --group-size 1 --seed $seed --concurrency $per_arm_conc \
        --config-path "\$stage/desktop.use.highr.i1.reasoning.yaml" \
        --sampling-kwargs '$sampling_json' \
        --log-root "\$base_out/\${arm}/rollout" --save-video false \
        --min-valid-frac 0.85 --max-attempts 3 \
        > "\$base_out/\${arm}/rollout.log" 2>&1
}

run_one_arm arm1_ep2 30011 &
pid1=\$!
sleep 3
run_one_arm arm2_lo_s12 30012 &
pid2=\$!
sleep 3
run_one_arm arm3_slora 30013 &
pid3=\$!

rc1=0; wait "\$pid1" || rc1=\$?
rc2=0; wait "\$pid2" || rc2=\$?
rc3=0; wait "\$pid3" || rc3=\$?
echo "ARM_EXIT_CODES arm1_ep2=\$rc1 arm2_lo_s12=\$rc2 arm3_slora=\$rc3"
if (( rc1 != 0 || rc2 != 0 || rc3 != 0 )); then
    exit 1
fi
EOF
)

rc=0
"${gssh[@]}" \
    --ssh-flag='-o ExitOnForwardFailure=yes' \
    --ssh-flag="-R 127.0.0.1:30011:127.0.0.1:${p1}" \
    --ssh-flag="-R 127.0.0.1:30012:127.0.0.1:${p2}" \
    --ssh-flag="-R 127.0.0.1:30013:127.0.0.1:${p3}" \
    --command="$remote_cmd" > "$slice_dir/vm-slice-stdout.log" 2>&1 || rc=$?

# Archive ALL 3 arms' complete evaluation traces + VM telemetry back to local disk!
for arm in arm1_ep2 arm2_lo_s12 arm3_slora; do
    "${gssh[@]}" --command="cd \$HOME/g1-stage3-rl/stage6-eval328/$wave_tag && cp -f vm.jsonl $arm/vm.jsonl 2>/dev/null || true; cd $arm && sudo -n tar --exclude='*.png' --exclude='*.jpg' --exclude='*.mp4' -czf - --ignore-failed-read vm.jsonl rollout.log rollout" \
        > "$slice_dir/$arm/traces-text.tar.gz" 2>"$slice_dir/$arm/traces-copy.log" || true
    python3 "$stage3_dir/analyze_wave.py" \
        --traces "$slice_dir/$arm/traces-text.tar.gz" \
        --out-summary "$slice_dir/$arm/wave-summary.json" || true
done

# Clean remote temporary rollout directory after local trace archive is verified non-empty
if [[ -s "$slice_dir/arm1_ep2/wave-summary.json" && -s "$slice_dir/arm2_lo_s12/wave-summary.json" && -s "$slice_dir/arm3_slora/wave-summary.json" ]]; then
    "${gssh[@]}" --command="sudo -n rm -rf \$HOME/g1-stage3-rl/stage6-eval328/$wave_tag" >/dev/null 2>&1 || true
fi

end_epoch="$(date +%s.%N)"
printf 'END\t%s\t%s\trc=%s\t%s\n' "$gcp_project" "$wave_tag" "$rc" "$end_epoch" >> "$slice_dir/attempts.tsv"
exit "$rc"
