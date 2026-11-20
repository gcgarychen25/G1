#!/usr/bin/env bash
# Provider maxRunDuration=3600s/DELETE is the independent billing backstop.
set -euo pipefail
mkdir -p /opt/g1/results/cloud
exec > >(tee -a /opt/g1/results/cloud/startup.log /dev/ttyS0) 2>&1
metadata() { curl --fail --silent --show-error -H 'Metadata-Flavor: Google' "http://metadata.google.internal/computeMetadata/v1/instance/attributes/$1"; }
BUCKET=$(metadata g1-bucket)
BUNDLE_SHA=$(metadata g1-bundle-sha256)
export CLOUDSDK_CORE_DISABLE_PROMPTS=1 HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false
export HF_HOME=/opt/hf-cache
cd /opt/g1
export_results() {
  # Results only: never export the model cache, service account tokens or credentials.
  gcloud storage rsync --recursive results "gs://$BUCKET/results" --quiet
}
finish() {
  code=$?
  trap - EXIT
  printf '{"worker_exit_code":%d,"finished_at":"%s"}\n' "$code" "$(date -u +%FT%TZ)" > results/cloud/completion.json
  export_results || true
  [[ -z "${EXPORTER_PID:-}" ]] || kill "$EXPORTER_PID" 2>/dev/null || true
  # Stop GPU billing early; provider deletes this stopped VM at its one-hour deadline.
  shutdown -h now
}
trap finish EXIT
gcloud storage cp "gs://$BUCKET/input/g1-bundle.tar.gz" /tmp/g1-bundle.tar.gz --quiet
printf '%s  %s\n' "$BUNDLE_SHA" /tmp/g1-bundle.tar.gz | sha256sum --check
tar -xzf /tmp/g1-bundle.tar.gz -C /opt/g1
printf '%s\n' "$BUNDLE_SHA" > results/cloud/bundle-sha256.txt
(while sleep 60; do export_results || true; done) &
EXPORTER_PID=$!
timeout --signal=TERM --kill-after=30s 2700s bash scripts/cloud/gcp-worker.sh
