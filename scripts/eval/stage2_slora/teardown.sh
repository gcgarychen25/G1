#!/usr/bin/env bash
# Guaranteed teardown: stop Perlmutter S-LoRA job, pull telemetry & traces,
# stop GCP VM, restore n2-standard-4, verify TERMINATED + empty Slurm queue.
set -euo pipefail

run_dir="${1:?run_dir}"
vm="${G1_GCP_VM:-g1-harbor-cpu}"
gcp_project="${G1_GCP_PROJECT:-your-gcp-project-1}"
cloud=("--project=${gcp_project}" --zone="${G1_GCP_ZONE:-us-central1-a}" --quiet)
nssh=(ssh -o BatchMode=yes -o ConnectTimeout=15 perlmutter)
gssh=(gcloud compute ssh "$vm" "${cloud[@]}" --tunnel-through-iap --strict-host-key-checking=yes --ssh-flag='-o ConnectTimeout=15')

if [[ -f "$run_dir/session.json" ]]; then
    read -r job_id nersc_work gcp_run < <(python3 -c '
import json, sys
d = json.load(open(sys.argv[1]))
print(d.get("slurm_job_id", ""), d.get("nersc_work", ""), d.get("gcp_run", ""))
' "$run_dir/session.json")
else
    job_id="" nersc_work="" gcp_run=""
fi

set +e
if [[ -n "$nersc_work" ]]; then
    echo "Signaling Perlmutter S-LoRA server to STOP..."
    "${nssh[@]}" "touch \"\$SCRATCH/$nersc_work/STOP\"" 2>/dev/null
    sleep 5
fi
if [[ -n "$job_id" ]]; then
    "${nssh[@]}" "scancel $job_id 2>/dev/null || true"
    sleep 3
    "${nssh[@]}" "sacct -X -n -P -j $job_id -o JobID,State,Elapsed,AllocTRES,ExitCode" > "$run_dir/nersc-accounting.txt" 2>&1
    "${nssh[@]}" "cd \"\$SCRATCH/$nersc_work\" && tar -czf - --ignore-failed-read gpu-*.csv router-*.tsv router-*.log replica-*.log smoke-*.json gpu-device-*.csv node-* ready-*" \
        > "$run_dir/nersc-telemetry.tar.gz" 2>"$run_dir/nersc-telemetry-copy.log"
    "${nssh[@]}" "rm -f \"\$SCRATCH/$nersc_work/endpoint-token\"" 2>/dev/null
fi
"${nssh[@]}" "squeue -u \$USER" > "$run_dir/nersc-final-queue.txt" 2>&1

vm_status="$(gcloud compute instances describe "$vm" "${cloud[@]}" --format='value(status)' 2>/dev/null)"
if [[ "$vm_status" == "RUNNING" && -n "$gcp_run" ]]; then
    echo "Cleaning orphan containers and pulling final GCP run text traces..."
    "${gssh[@]}" --command="orphans=\$(sudo -n docker ps -aq --filter name=lite-env); if [ -n \"\$orphans\" ]; then sudo -n docker rm -f \$orphans >/dev/null; fi" 2>/dev/null
    "${gssh[@]}" --command="cd \$HOME/g1-stage1-eval64/$gcp_run && sudo -n tar -czf - --exclude='*.png' --exclude='*.mp4' --exclude='*.gif' ." \
        > "$run_dir/gcp-traces-text.tar.gz" 2>"$run_dir/gcp-traces-copy.log"
fi

echo "Stopping GCP VM $vm..."
gcloud compute instances stop "$vm" "${cloud[@]}" > "$run_dir/gcp-stop.log" 2>&1
echo "Restoring GCP VM $vm to n2-standard-4..."
gcloud compute instances set-machine-type "$vm" "${cloud[@]}" --machine-type=n2-standard-4 > "$run_dir/gcp-restore.log" 2>&1
gcloud compute instances describe "$vm" "${cloud[@]}" --format='json(name,status,machineType,lastStartTimestamp,lastStopTimestamp)' > "$run_dir/gcp-final.json" 2>&1

echo "=== FINAL TEARDOWN RECEIPTS ==="
cat "$run_dir/gcp-final.json"
echo "--- Perlmutter accounting ---"
cat "$run_dir/nersc-accounting.txt" 2>/dev/null || true
echo "--- Perlmutter queue ---"
cat "$run_dir/nersc-final-queue.txt" 2>/dev/null || true
