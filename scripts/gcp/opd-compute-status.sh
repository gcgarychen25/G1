#!/usr/bin/env bash
# Read-only status for the OPD VM and the authenticated Perlmutter user's jobs.
set -uo pipefail

usage() {
    printf '%s\n' 'Usage: opd-compute-status.sh [--watch [SECONDS] | --require-idle]'
}

mode=status
interval=30
case "${1:-}" in
    '') ;;
    --watch)
        mode=watch
        interval="${2:-30}"
        if (( $# > 2 )) || [[ ! "$interval" =~ ^[1-9][0-9]*$ ]]; then usage >&2; exit 2; fi
        ;;
    --require-idle)
        if (( $# != 1 )); then usage >&2; exit 2; fi
        mode=idle
        ;;
    -h|--help) usage; exit 0 ;;
    *) usage >&2; exit 2 ;;
esac

show_status() {
    local vm_info vm_state vm_deadline vm_limit vm_action jobs errors=0
    date -u '+%Y-%m-%d %H:%M:%S UTC'

    if vm_info="$(gcloud compute instances describe "${G1_GCP_POOL_INSTANCE:-g1-opd-harbor-pool}" \
        --project="${G1_GCP_PROJECT:-your-gcp-project-1}" --zone="${G1_GCP_ZONE:-us-central1-a}" --quiet \
        --format='csv[no-heading](status,resourceStatus.scheduling.terminationTimestamp,scheduling.maxRunDuration.seconds,scheduling.instanceTerminationAction)')" \
        && [[ -n "$vm_info" ]]; then
        IFS=, read -r vm_state vm_deadline vm_limit vm_action <<< "$vm_info"
        printf 'GCP g1-opd-harbor-pool  %s\n' "$vm_state"
        if [[ -n "$vm_limit" ]]; then printf '  Configured runtime limit  %s seconds (%s)\n' "$vm_limit" "$vm_action"; fi
        if [[ -n "$vm_deadline" ]]; then printf '  Scheduled shutdown  %s\n' "$vm_deadline"; fi
    else
        printf '%s\n' 'GCP g1-opd-harbor-pool  UNKNOWN'
        errors=1
    fi

    if jobs="$(ssh -o BatchMode=yes -o StrictHostKeyChecking=yes -o ForwardAgent=no \
        -o ConnectTimeout=10 -o ServerAliveInterval=5 -o ServerAliveCountMax=2 \
        -o LogLevel=ERROR "${G1_NERSC_SSH:-YOUR_NERSC_USER@perlmutter.nersc.gov}" \
        'squeue -u "$USER" --noheader --format="%i|%T|%M|%L|%b|%j"')"; then
        if [[ -z "$jobs" ]]; then
            printf '%s\n' 'Perlmutter  no active or queued jobs'
        else
            printf '%s\n' 'Perlmutter  JOB|STATE|ELAPSED|TIME LEFT|GRES|NAME' "$jobs"
        fi
    else
        printf '%s\n' 'Perlmutter  UNKNOWN (check SSH access)'
        errors=1
    fi

    if (( errors )); then return 2; fi
    if [[ "$mode" == idle && ( "$vm_state" != TERMINATED || -n "$jobs" ) ]]; then return 1; fi
}

if [[ "$mode" == watch ]]; then
    while true; do
        show_status
        sleep "$interval"
    done
else
    show_status
fi
