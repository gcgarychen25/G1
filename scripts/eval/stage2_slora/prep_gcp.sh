#!/usr/bin/env bash
# Resize g1-harbor-cpu to n2-standard-64 (64 vCPU, 256 GiB RAM), start it,
# raise kernel limits for 64 concurrent OSWorld containers, stage highr.i1 YAMLs & hardened runner.
set -euo pipefail
umask 077

run_dir="${1:?run_dir}"
machine_type="${2:-n2-standard-64}"
stage="$(cd "$(dirname "$0")" && pwd)"
repo_root="$(cd "$stage/../../.." && pwd)"
ref_scripts="$repo_root/output/cua-lite-step1-eval64/scripts"
vm="${G1_GCP_VM:-g1-harbor-cpu}"
gcp_project="${G1_GCP_PROJECT:-your-gcp-project-1}"
cloud=("--project=${gcp_project}" --zone="${G1_GCP_ZONE:-us-central1-a}" --quiet)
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

echo "Raising kernel limits and staging Stage 1 eval64 scripts on $vm..."
"${gssh[@]}" --command='
set -euo pipefail
sudo -n sysctl -w fs.inotify.max_user_instances=8192 fs.inotify.max_user_watches=1048576 vm.max_map_count=262144
nproc
free -h
df -h / /var/lib/docker
mkdir -p ~/g1-stage1-eval64
' > "$run_dir/gcp-host-info.txt" 2>&1

tar -czf - -C "$ref_scripts" prepare_tasks_64.py run_rollout_hardened.py vm-sampler.py \
    | "${gssh[@]}" --command='tar -xzf - -C ~/g1-stage1-eval64'
tar -czf - -C "$stage" desktop.use.highr.i1.reasoning.yaml desktop.use.highr.i1.yaml \
    | "${gssh[@]}" --command='tar -xzf - -C ~/g1-stage1-eval64'

echo "Generating exact 64-task stratified official eval manifest on $vm..."
"${gssh[@]}" --command='
set -euo pipefail
cd ~/g1-stage1-eval64
~/g1-public-five-20261126/cua/.venv/bin/python prepare_tasks_64.py ~/g1-public-five-20261126/cua
~/g1-public-five-20261126/cua/.venv/bin/python -c "import run_rollout_hardened; print(\"HARDENED_IMPORT_OK\")"
' > "$run_dir/selection64.raw.txt" 2>&1

"${gssh[@]}" --command='cat ~/g1-stage1-eval64/selection64.json' > "$run_dir/selection64.json"
grep -q "HARDENED_IMPORT_OK" "$run_dir/selection64.raw.txt"
cat "$run_dir/gcp-host-info.txt"
python3 -c '
import json, sys
d = json.load(open(sys.argv[1]))
print(f"GCP READY: {d[\"size\"]} tasks selected (chrome_open_tabs={d[\"chrome_open_tabs_tasks\"]}), quota={d[\"quota\"]}")
' "$run_dir/selection64.json"
