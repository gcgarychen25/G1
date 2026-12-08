#!/usr/bin/env bash
# Switch active S-LoRA adapter on Perlmutter (instant, 0s restart) and run 64-task eval on GCP VM.
# Usage: run_arm.sh <run_dir> <arm_id> <adapter_name> <yaml_name> [concurrency] [boot_parallelism]
set -euo pipefail
umask 077

run_dir="${1:?run_dir}"
arm_id="${2:?arm_id}"
adapter_name="${3:?adapter_name}"  # base | ep1 | ckpt240 | ep2
yaml_name="${4:?yaml_name}"        # desktop.use.highr.i1.reasoning.yaml | desktop.use.highr.i1.yaml
concurrency="${5:-64}"
boot_par="${6:-8}"

vm="${G1_GCP_VM:-g1-harbor-cpu}"
gcp_project="${G1_GCP_PROJECT:-your-gcp-project-1}"
cloud=("--project=${gcp_project}" --zone="${G1_GCP_ZONE:-us-central1-a}" --quiet)
nssh=(ssh -o BatchMode=yes -o ForwardAgent=no -o ConnectTimeout=15 -o ServerAliveInterval=30 -o ServerAliveCountMax=3 perlmutter)
gssh=(gcloud compute ssh "$vm" "${cloud[@]}" --tunnel-through-iap --strict-host-key-checking=yes --ssh-flag='-o ConnectTimeout=15' --ssh-flag='-o ServerAliveInterval=30' --ssh-flag='-o ServerAliveCountMax=3')

read -r job_id nersc_work gcp_run listen_port < <(python3 -c '
import json, sys
d = json.load(open(sys.argv[1]))
print(d["slurm_job_id"], d["nersc_work"], d["gcp_run"], d["relay_listen_port"])
' "$run_dir/session.json")

arm_dir="$run_dir/arms/$arm_id"
mkdir -p "$arm_dir"
rm -f "$run_dir/current-arm.txt"
printf '%s\n' "$arm_id" > "$run_dir/current-arm.txt" 2>/dev/null || true

if [[ "$adapter_name" == "routed" ]]; then
    curl -fsS -X POST --max-time 5 "http://127.0.0.1:${listen_port}/reset_route_cache" >/dev/null 2>&1 || true
fi

echo "[$(date -u +%H:%M:%SZ)] Switching Perlmutter S-LoRA active adapter -> $adapter_name (arm=$arm_id, 0s restart)"
"${nssh[@]}" "printf '%s\n' '$adapter_name' > \"\$SCRATCH/$nersc_work/active-adapter.txt\""

# Verify active adapter via local relay
for _ in {1..15}; do
    if curl -fsS --max-time 4 "http://127.0.0.1:${listen_port}/v1/models" > "$arm_dir/model-endpoint.json" 2>/dev/null; then
        if grep -q "\"slora-${adapter_name}\"" "$arm_dir/model-endpoint.json"; then
            break
        fi
    fi
    sleep 1
done
grep -q "\"slora-${adapter_name}\"" "$arm_dir/model-endpoint.json"
echo "[$(date -u +%H:%M:%SZ)] S-LoRA endpoint verified via relay: slora-${adapter_name}"

# Clean any orphan lite-env containers before starting
"${gssh[@]}" --command="orphans=\$(sudo -n docker ps -aq --filter name=lite-env); if [ -n \"\$orphans\" ]; then sudo -n docker rm -f \$orphans >/dev/null; fi" >/dev/null 2>&1 || true

begin_epoch="$(date +%s.%N)"
printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$arm_id" "$adapter_name" "$concurrency" "$boot_par" "$yaml_name" "$begin_epoch" >> "$arm_dir/attempts.tsv"

remote_cmd=$(cat <<EOF
set -euo pipefail
stage="\$HOME/g1-stage1-eval64"
suite="\$HOME/g1-public-five-20261126/cua"
proc="\$HOME/g1-public-five-20261126/processor"
out="\$stage/$gcp_run/$arm_id"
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
sudo -n env \
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 \
    G1_BOOT_PARALLELISM=$boot_par G1_CDP_MAX_ATTEMPTS=25 G1_CDP_RETRY_SLEEP_S=2.0 \
    timeout --signal=TERM --kill-after=30 3300 \
    "\$suite/.venv/bin/python" "\$stage/run_rollout_hardened.py" \
    --model-id Qwen/Qwen3.5-4B --model-path "\$proc" \
    --env-id lite.osworld --sglang-server-url http://127.0.0.1:30012 \
    --prompt-data "\$stage/tasks64.parquet" \
    --group-size 1 --seed 42 --concurrency $concurrency \
    --config-path "\$stage/$yaml_name" \
    --sampling-kwargs '{"temperature":0.0,"top_p":1.0,"max_new_tokens":2048}' \
    --log-root "\$out/rollout" --save-video false \
    --min-valid-frac 0.95 --max-attempts 3
EOF
)

echo "[$(date -u +%H:%M:%SZ)] Launching arm=$arm_id adapter=$adapter_name concurrency=$concurrency boot_par=$boot_par yaml=$yaml_name"
rc=0
"${gssh[@]}" --ssh-flag='-o ExitOnForwardFailure=yes' --ssh-flag="-R 127.0.0.1:30012:127.0.0.1:${listen_port}" \
    --command="$remote_cmd" > "$arm_dir/rollout-stdout.log" 2>&1 || rc=$?
end_epoch="$(date +%s.%N)"
printf 'END\t%s\t%s\trc=%s\n' "$arm_id" "$end_epoch" "$rc" >> "$arm_dir/attempts.tsv"
echo "[$(date -u +%H:%M:%SZ)] Finished arm=$arm_id rc=$rc"

# Pull lightweight summary/vm telemetry immediately after arm completes
"${gssh[@]}" --command="cd \$HOME/g1-stage1-eval64/$gcp_run/$arm_id && sudo -n tar -czf - --ignore-failed-read vm.jsonl rollout/summary.json rollout/results.json \$(find rollout -name 'summary.json' -o -name 'error.txt' 2>/dev/null)" \
    > "$arm_dir/summaries.tar.gz" 2>"$arm_dir/summaries-copy.log" || true

# Print instant arm summary locally
python3 - << PY
import json, tarfile
try:
    with tarfile.open("$arm_dir/summaries.tar.gz", "r:gz") as tf:
        for m in tf.getmembers():
            if m.name.endswith("rollout/summary.json"):
                d = json.loads(tf.extractfile(m).read().decode())
                print(f"=== ARM SUMMARY ($arm_id) ===")
                print(json.dumps(d, indent=2))
                break
except Exception as e:
    print(f"Could not parse summary for $arm_id: {e}")
PY

exit "$rc"
