#!/usr/bin/env bash
# Bootstrap the 8-worker pre-warmed Harbor OSWorld pool on GCP g1-opd-harbor-pool.
set -euo pipefail

STATIC_IP="${1:?Usage: setup_harbor_pool.sh STATIC_IP}"
HARBOR_ROOT=/opt/g1-harbor
HARBOR_REV=39c2219a41b3caa7a689cef1882263b5a93ae93f
IMAGE_TAG="g1-harbor-osworld:39c2219a"

echo "[1/7] Verify nested KVM and grow root filesystem if disk was enlarged"
test -c /dev/kvm
if command -v growpart >/dev/null 2>&1; then
    ROOT_PART=$(findmnt -n -o SOURCE /)
    ROOT_DISK=$(lsblk -no pkname "$ROOT_PART" | head -n1)
    PART_NUM=$(cat "/sys/class/block/$(basename "$ROOT_PART")/partition" 2>/dev/null || true)
    if [[ -n "$ROOT_DISK" && -n "$PART_NUM" ]]; then
        sudo growpart "/dev/$ROOT_DISK" "$PART_NUM" || true
        sudo resize2fs "$ROOT_PART" || true
    fi
fi
df -h /

echo "[2/7] Ensure pinned Harbor checkout and uv"
sudo mkdir -p "$HARBOR_ROOT/tasks" "$HARBOR_ROOT/download-cache" "$HARBOR_ROOT/pool" /etc/g1-harbor
sudo chown -R "$(id -u):$(id -g)" "$HARBOR_ROOT"
if [[ ! -d "$HARBOR_ROOT/harbor/.git" ]]; then
    git init -q "$HARBOR_ROOT/harbor"
    git -C "$HARBOR_ROOT/harbor" fetch --depth=1 https://github.com/harbor-framework/harbor.git "$HARBOR_REV"
    git -C "$HARBOR_ROOT/harbor" checkout --detach FETCH_HEAD
fi
test "$(git -C "$HARBOR_ROOT/harbor" rev-parse HEAD)" = "$HARBOR_REV"
UV="$HARBOR_ROOT/bin/uv"
if [[ ! -x "$UV" ]]; then
    curl -fsSL https://astral.sh/uv/install.sh | env UV_UNMANAGED_INSTALL="$HARBOR_ROOT/bin" sh
fi

echo "[3/7] Build shared Harbor OSWorld worker image once"
if ! sudo docker image inspect "$IMAGE_TAG" >/dev/null 2>&1; then
    ENV_DIR="$HARBOR_ROOT/harbor/adapters/osworld/src/osworld/task-template/environment"
    # Support legacy docker build (no buildx) by rewriting COPY --chmod=755 into COPY + RUN chmod.
    sed 's|^COPY --chmod=755 \(.*\) \(.*\)$|COPY \1 \2\nRUN chmod 755 \2|' "$ENV_DIR/Dockerfile" > /tmp/g1-osworld.Dockerfile
    sudo docker build -t "$IMAGE_TAG" -f /tmp/g1-osworld.Dockerfile "$ENV_DIR"
fi
sudo docker volume create harbor-osworld-cache >/dev/null

echo "[4/7] Stage all Chrome + LibreOffice OSWorld-Verified task definitions"
python3 - "$HARBOR_ROOT/pool/osworld-opd-splits.json" > "$HARBOR_ROOT/pool/task_ids.txt" <<'PY'
import json, sys
data = json.loads(open(sys.argv[1]).read())
ids = []
for app, buckets in data["splits_by_application"].items():
    for split in ("train", "dev", "heldout"):
        for tid in buckets[split]:
            ids.append(f"{app}/{tid}")
print("\n".join(sorted(set(ids))))
PY
missing=()
while IFS= read -r spec; do
    app="${spec%%/*}"
    tid="${spec#*/}"
    if [[ ! -f "$HARBOR_ROOT/tasks/${app}__${tid}/tests/osworld_task.json" ]]; then
        missing+=("$spec")
    fi
done < "$HARBOR_ROOT/pool/task_ids.txt"
if (( ${#missing[@]} > 0 )); then
    echo "Generating ${#missing[@]} OSWorld task dirs via Harbor adapter..."
    (cd "$HARBOR_ROOT/harbor/adapters/osworld" && "$UV" run --locked osworld --output-dir "$HARBOR_ROOT/tasks" --task-ids "${missing[@]}")
fi
echo "Staged task count: $(ls -d "$HARBOR_ROOT/tasks"/*__* | wc -l)"

echo "[5/7] Install FastAPI/uvicorn pool runtime venv"
if [[ ! -x "$HARBOR_ROOT/pool-venv/bin/uvicorn" ]]; then
    "$UV" venv "$HARBOR_ROOT/pool-venv" --python 3.12
    "$UV" pip install --python "$HARBOR_ROOT/pool-venv/bin/python" fastapi==0.119.1 uvicorn==0.34.0 pydantic==2.12.3
fi

echo "[6/7] Generate pinned self-signed TLS certificate for $STATIC_IP"
if [[ ! -f /etc/g1-harbor/tls.crt || ! -f /etc/g1-harbor/tls.key ]]; then
    sudo openssl req -x509 -newkey rsa:2048 -nodes \
        -keyout /etc/g1-harbor/tls.key \
        -out /etc/g1-harbor/tls.crt \
        -days 90 \
        -subj "/CN=$STATIC_IP" \
        -addext "subjectAltName=IP:$STATIC_IP,IP:127.0.0.1"
    sudo chmod 600 /etc/g1-harbor/tls.key
    sudo chmod 644 /etc/g1-harbor/tls.crt
fi

echo "[7/7] Install and start g1-harbor-pool systemd service on TCP 443"
if [[ ! -s /etc/g1-harbor/pool.token ]]; then
    sudo sh -c 'umask 077 && openssl rand -hex 32 > /etc/g1-harbor/pool.token'
fi
AUTH_TOKEN="$(sudo cat /etc/g1-harbor/pool.token)"
sudo tee /etc/g1-harbor/pool.env >/dev/null <<EOF
G1_HARBOR_ROOT=$HARBOR_ROOT
G1_HARBOR_TASKS_DIR=$HARBOR_ROOT/tasks
G1_HARBOR_SRC_DIR=$HARBOR_ROOT/harbor/adapters/osworld/src
G1_HARBOR_DOWNLOAD_CACHE=$HARBOR_ROOT/download-cache
G1_HARBOR_IMAGE=$IMAGE_TAG
G1_HARBOR_CACHE_VOLUME=harbor-osworld-cache
G1_POOL_MAX_ACTIVE=8
G1_POOL_STANDBY=4
G1_VM_CPU_CORES=4
G1_VM_RAM_SIZE=4G
G1_POOL_AUTH_TOKEN=$AUTH_TOKEN
EOF
sudo chmod 600 /etc/g1-harbor/pool.env

sudo tee /etc/systemd/system/g1-harbor-pool.service >/dev/null <<EOF
[Unit]
Description=G1 Harbor OSWorld 8-Worker Pre-Warmed Pool
After=docker.service network-online.target
Requires=docker.service

[Service]
Type=simple
WorkingDirectory=$HARBOR_ROOT/pool
EnvironmentFile=/etc/g1-harbor/pool.env
Environment=PYTHONPATH=$HARBOR_ROOT/pool/g1/runtime/rollouts
ExecStart=$HARBOR_ROOT/pool-venv/bin/uvicorn harbor_pool:app --host 0.0.0.0 --port 443 --timeout-keep-alive 75 --ssl-certfile /etc/g1-harbor/tls.crt --ssl-keyfile /etc/g1-harbor/tls.key
Restart=on-failure
RestartSec=5

[Install]
WantedBy=multi-user.target
EOF

sudo systemctl daemon-reload
sudo systemctl enable g1-harbor-pool.service
sudo systemctl restart g1-harbor-pool.service
sleep 3
sudo systemctl is-active g1-harbor-pool.service
echo "SETUP_HARBOR_POOL_DONE"
