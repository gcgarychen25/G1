#!/usr/bin/env bash
# Preserve cloud results locally in Cloud Shell for browser download.
set -euo pipefail
BUCKET="${G1_GCP_BUCKET:?Set G1_GCP_BUCKET}"
mkdir -p g1-export/results g1-export/control
gcloud storage rsync --recursive "gs://${BUCKET}/results" g1-export/results --quiet
gcloud storage rsync --recursive "gs://${BUCKET}/control" g1-export/control --quiet
find g1-export -type f -print0 | sort -z | xargs -0 sha256sum > g1-export-sha256.txt
tar -czf g1-results-20261102.tar.gz g1-export g1-export-sha256.txt
sha256sum g1-results-20261102.tar.gz
