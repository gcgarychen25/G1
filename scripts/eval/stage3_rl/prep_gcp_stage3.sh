#!/usr/bin/env bash
# Prepare g1-harbor-cpu for Stage 3 RL waves:
#   1. Resize & start VM (default n2-standard-32: measured 43/126 GiB RAM at concurrency=64)
#   2. Stage prepare_stage3_splits.py, hardened rollout runner, highr.i1 reasoning YAML
#   3. Freeze exact zero-leakage 3-way splits (eval64 / rl_train164 / test100 + waves 00..09)
#      and verify exact eval64 match against archived selection64.json
#   4. Pull stage3-splits.json back locally into configs/eval/osworld-stage3-splits.json
set -euo pipefail
umask 077

run_dir="${1:?run_dir}"
machine_type="${2:-n2-standard-32}"
stage="$(cd "$(dirname "$0")" && pwd)"
repo_root="$(cd "$stage/../../.." && pwd)"
ref_scripts="$repo_root/output/cua-lite-step1-eval64/scripts"
stage1_dir="$repo_root/scripts/eval/stage1_slora"
archived_sel64="$repo_root/output/stage2-specialists/eval64-multiapp-scout-20261128/selection64.json"
local_splits_out="$repo_root/configs/eval/osworld-stage3-splits.json"

vm=g1-harbor-cpu
cloud=(--project=your-gcp-project-1 --zone=us-central1-a --quiet)
gssh=(gcloud compute ssh "$vm" "${cloud[@]}" --tunnel-through-iap --strict-host-key-checking=yes --ssh-flag='-o ConnectTimeout=15')

mkdir -p "$run_dir"
status="$(gcloud compute instances describe "$vm" "${cloud[@]}" --format='value(status)')"
if [[ "$status" == "TERMINATED" ]]; then
    echo "Resizing $vm to $machine_type..."
    gcloud compute instances set-machine-type "$vm" "${cloud[@]}" --machine-type="$machine_type" > "$run_dir/gcp-resize.log" 2>&1
    echo "Starting $vm..."
    gcloud compute instances start "$vm" "${cloud[@]}" > "$run_dir/gcp-start.log" 2>&1
elif [[ "$status" == "RUNNING" ]]; then
    echo "$vm is already RUNNING"
else
    echo "Unexpected VM status: $status" >&2
    exit 1
fi

for _ in {1..20}; do
    if "${gssh[@]}" --command='sudo -n docker info >/dev/null && test -x ~/g1-public-five-20261126/cua/.venv/bin/python' > "$run_dir/gcp-ready.log" 2>&1; then
        break
    fi
    sleep 4
done
"${gssh[@]}" --command='sudo -n docker info >/dev/null && test -x ~/g1-public-five-20261126/cua/.venv/bin/python' >> "$run_dir/gcp-ready.log" 2>&1

echo "Raising kernel limits and staging Stage 3 RL scripts on $vm..."
"${gssh[@]}" --command='
set -euo pipefail
sudo -n sysctl -w fs.inotify.max_user_instances=8192 fs.inotify.max_user_watches=1048576 vm.max_map_count=262144
nproc
free -h
df -h / /var/lib/docker
mkdir -p ~/g1-stage3-rl
' > "$run_dir/gcp-host-info.txt" 2>&1

tar -czf - -C "$ref_scripts" run_rollout_hardened.py vm-sampler.py \
    | "${gssh[@]}" --command='tar -xzf - -C ~/g1-stage3-rl'
tar -czf - -C "$stage1_dir" desktop.use.highr.i1.reasoning.yaml \
    | "${gssh[@]}" --command='tar -xzf - -C ~/g1-stage3-rl'
tar -czf - -C "$stage" prepare_stage3_splits.py \
    | "${gssh[@]}" --command='tar -xzf - -C ~/g1-stage3-rl'
tar -czf - -C "$(dirname "$archived_sel64")" "$(basename "$archived_sel64")" \
    | "${gssh[@]}" --command='tar -xzf - -C ~/g1-stage3-rl'

echo "Generating & verifying zero-leakage Stage 3 splits (eval64 / rl_train164 / test100 + waves 00..09)..."
"${gssh[@]}" --command='
set -euo pipefail
cd ~/g1-stage3-rl
~/g1-public-five-20261126/cua/.venv/bin/python prepare_stage3_splits.py \
    --cua-root ~/g1-public-five-20261126/cua \
    --out-dir ~/g1-stage3-rl/splits \
    --verify-selection64 ~/g1-stage3-rl/selection64.json
~/g1-public-five-20261126/cua/.venv/bin/python -c "import run_rollout_hardened; print(\"HARDENED_IMPORT_OK\")"
' > "$run_dir/stage3-splits-prep.log" 2>&1

grep -q "HARDENED_IMPORT_OK" "$run_dir/stage3-splits-prep.log"
"${gssh[@]}" --command='cat ~/g1-stage3-rl/splits/stage3-splits.json' > "$run_dir/stage3-splits.json"
cp "$run_dir/stage3-splits.json" "$local_splits_out"

python3 - "$run_dir/stage3-splits.json" << 'PY'
import json, sys
d = json.load(open(sys.argv[1]))
s = d["split_sizes"]
print(f"GCP STAGE 3 READY: total={d['eligible_total']}, eval64={s['eval64']}, rl_train164={s['rl_train164']}, test100={s['test100']}, waves={s['num_full_waves']}x{s['wave_size']}")
print("wave_00 domains:", d["waves"][0]["domain_counts"])
PY
