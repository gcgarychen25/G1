"""Idempotently provision and manage the GCP Harbor OSWorld 8-worker pool VM.

Uses Compute Engine REST API on the approved research project:
  - Project: your-gcp-project-1 (billingAccounts/YOUR-GCP-BILLING-ACCOUNT-1)
  - Region/Zone: us-central1 / us-central1-a
  - Machine: n2-standard-32 (STANDARD On-Demand; PREEMPTIBLE_CPUS quota is 0)
  - Disk: 200 GB pd-balanced cloned from g1-harbor-cpu (preserves 11.4 GiB OSWorld image)
  - Static IP: g1-opd-harbor-ip
  - Firewall: allow-g1-opd-https (TCP 443 restricted to explicit source CIDRs + network tag g1-opd-pool)
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
import urllib.error
import urllib.request
import uuid

PROJECT = os.environ.get("G1_GCP_PROJECT", "your-gcp-project-1")
BILLING_ACCOUNT = os.environ.get("G1_GCP_BILLING_ACCOUNT", "billingAccounts/YOUR-GCP-BILLING-ACCOUNT-1")
REGION = os.environ.get("G1_GCP_REGION", "us-central1")
ZONE = os.environ.get("G1_GCP_ZONE", "us-central1-a")
INSTANCE = os.environ.get("G1_GCP_POOL_INSTANCE", "g1-opd-harbor-pool")
SOURCE_DISK = os.environ.get("G1_GCP_SOURCE_DISK", "g1-harbor-cpu")
DISK_NAME = INSTANCE
DISK_SIZE_GB = 200
DISK_TYPE = "pd-balanced"
ADDRESS_NAME = "g1-opd-harbor-ip"
FIREWALL_NAME = "allow-g1-opd-https"
NETWORK = os.environ.get("G1_GCP_NETWORK", "default")
SUBNETWORK = os.environ.get("G1_GCP_SUBNETWORK", "default")
NETWORK_TAG = "g1-opd-pool"
MACHINE_TYPE = "n2-standard-32"

BASE_COMPUTE = f"https://compute.googleapis.com/compute/v1/projects/{PROJECT}"
ZONE_URI = f"{BASE_COMPUTE}/zones/{ZONE}"
REGION_URI = f"{BASE_COMPUTE}/regions/{REGION}"


def _token() -> str:
    return subprocess.check_output(
        ["gcloud", "auth", "print-access-token", "--quiet"], text=True, timeout=45
    ).strip()


class ComputeAPI:
    def __init__(self) -> None:
        self.tok = _token()

    def request(self, url: str, method: str = "GET", body: dict | None = None, allow_404: bool = False) -> dict | None:
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(
            url,
            data=data,
            method=method,
            headers={"Authorization": "Bearer " + self.tok, "Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                raw = r.read().decode()
                return json.loads(raw) if raw else {}
        except urllib.error.HTTPError as exc:
            if allow_404 and exc.code == 404:
                return None
            detail = exc.read().decode(errors="replace")
            raise RuntimeError(f"{method} {url} -> HTTP {exc.code}: {detail}") from None

    def get_optional(self, url: str) -> dict | None:
        return self.request(url, allow_404=True)

    def wait_op(self, op: dict, timeout: float = 300.0) -> dict:
        op_url = op["selfLink"]
        deadline = time.monotonic() + timeout
        cur = op
        while cur.get("status") != "DONE" and time.monotonic() < deadline:
            time.sleep(3.0)
            cur = self.request(op_url)
        if cur.get("status") != "DONE" or cur.get("error"):
            raise RuntimeError(f"Compute operation failed: {cur.get('error') or cur}")
        return cur


def verify_billing(api: ComputeAPI) -> None:
    billing = api.request(f"https://cloudbilling.googleapis.com/v1/projects/{PROJECT}/billingInfo")
    if not billing.get("billingEnabled") or billing.get("billingAccountName") != BILLING_ACCOUNT:
        raise SystemExit(f"Project {PROJECT} is not linked to approved billing account {BILLING_ACCOUNT}")


def ensure_static_ip(api: ComputeAPI) -> str:
    existing = api.get_optional(f"{REGION_URI}/addresses/{ADDRESS_NAME}")
    if existing is None:
        op = api.request(
            f"{REGION_URI}/addresses?requestId={uuid.uuid4()}",
            method="POST",
            body={"name": ADDRESS_NAME, "networkTier": "PREMIUM"},
        )
        api.wait_op(op)
        existing = api.request(f"{REGION_URI}/addresses/{ADDRESS_NAME}")
    return existing["address"]


def ensure_cloned_disk(api: ComputeAPI) -> str:
    existing = api.get_optional(f"{ZONE_URI}/disks/{DISK_NAME}")
    if existing is not None:
        return existing["selfLink"]
    src = api.get_optional(f"{ZONE_URI}/disks/{SOURCE_DISK}")
    if src is None:
        raise SystemExit(f"Source cached OSWorld disk {SOURCE_DISK} not found in {ZONE}")
    snap_name = "g1-osworld-cache-snap"
    snap = api.get_optional(f"{BASE_COMPUTE}/global/snapshots/{snap_name}")
    if snap is None:
        op = api.request(
            f"{ZONE_URI}/disks/{SOURCE_DISK}/createSnapshot?requestId={uuid.uuid4()}",
            method="POST",
            body={"name": snap_name, "storageLocations": [REGION]},
        )
        api.wait_op(op, timeout=600.0)
        snap = api.request(f"{BASE_COMPUTE}/global/snapshots/{snap_name}")
    deadline = time.monotonic() + 600.0
    while snap.get("status") != "READY" and time.monotonic() < deadline:
        time.sleep(5.0)
        snap = api.request(f"{BASE_COMPUTE}/global/snapshots/{snap_name}")
    if snap.get("status") != "READY":
        raise RuntimeError(f"Snapshot {snap_name} not READY: {snap.get('status')}")
    op = api.request(
        f"{ZONE_URI}/disks?requestId={uuid.uuid4()}",
        method="POST",
        body={
            "name": DISK_NAME,
            "sizeGb": str(DISK_SIZE_GB),
            "type": f"{ZONE_URI}/diskTypes/{DISK_TYPE}",
            "sourceSnapshot": snap["selfLink"],
            "labels": {"workload": "g1-harbor-opd", "project": "g1"},
        },
    )
    api.wait_op(op, timeout=300.0)
    existing = api.request(f"{ZONE_URI}/disks/{DISK_NAME}")
    return existing["selfLink"]


def ensure_instance(api: ComputeAPI, machine_type: str = MACHINE_TYPE) -> dict:
    verify_billing(api)
    ip = ensure_static_ip(api)
    disk_link = ensure_cloned_disk(api)
    existing = api.get_optional(f"{ZONE_URI}/instances/{INSTANCE}")
    if existing is not None:
        return {"instance": INSTANCE, "status": existing["status"], "static_ip": ip, "existed": True}

    body = {
        "name": INSTANCE,
        "machineType": f"{ZONE_URI}/machineTypes/{machine_type}",
        "labels": {"workload": "g1-harbor-opd", "project": "g1"},
        "tags": {"items": [NETWORK_TAG]},
        "disks": [
            {
                "boot": True,
                "autoDelete": False,
                "source": disk_link,
                "deviceName": DISK_NAME,
            }
        ],
        "advancedMachineFeatures": {"enableNestedVirtualization": True},
        "networkInterfaces": [
            {
                "subnetwork": f"{REGION_URI}/subnetworks/{SUBNETWORK}",
                "accessConfigs": [
                    {
                        "name": "External NAT",
                        "type": "ONE_TO_ONE_NAT",
                        "natIP": ip,
                        "networkTier": "PREMIUM",
                    }
                ],
            }
        ],
        "metadata": {
            "items": [
                {"key": "block-project-ssh-keys", "value": "FALSE"},
            ]
        },
        "scheduling": {
            "provisioningModel": "STANDARD",
            "onHostMaintenance": "TERMINATE",
            "automaticRestart": False,
            "maxRunDuration": {"seconds": "21600"},
            "instanceTerminationAction": "STOP",
        },
    }
    op = api.request(f"{ZONE_URI}/instances?requestId={uuid.uuid4()}", method="POST", body=body)
    api.wait_op(op, timeout=180.0)
    inst = api.request(f"{ZONE_URI}/instances/{INSTANCE}")
    return {"instance": INSTANCE, "status": inst["status"], "static_ip": ip, "existed": False}


def set_firewall(api: ComputeAPI, cidrs: list[str]) -> dict:
    if not cidrs:
        raise SystemExit("Provide at least one --cidr (never open 0.0.0.0/0)")
    for c in cidrs:
        if c.strip() == "0.0.0.0/0":
            raise SystemExit("Refusing to open TCP 443 to 0.0.0.0/0; pass explicit NERSC/client CIDRs")
    url = f"{BASE_COMPUTE}/global/firewalls/{FIREWALL_NAME}"
    existing = api.get_optional(url)
    body = {
        "name": FIREWALL_NAME,
        "network": f"{BASE_COMPUTE}/global/networks/{NETWORK}",
        "direction": "INGRESS",
        "priority": 1000,
        "sourceRanges": sorted(set(cidrs)),
        "targetTags": [NETWORK_TAG],
        "allowed": [{"IPProtocol": "tcp", "ports": ["443"]}],
        "description": "G1 OPD Harbor pool HTTPS allowlist",
    }
    if existing is None:
        op = api.request(f"{BASE_COMPUTE}/global/firewalls", method="POST", body=body)
    else:
        op = api.request(url, method="PATCH", body={"sourceRanges": sorted(set(cidrs))})
    api.wait_op(op)
    return {"firewall": FIREWALL_NAME, "sourceRanges": sorted(set(cidrs))}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("create", "start", "stop", "status", "firewall-set", "set-machine"))
    parser.add_argument("--machine-type", default=MACHINE_TYPE)
    parser.add_argument("--cidr", action="append", default=[])
    args = parser.parse_args()

    api = ComputeAPI()
    if args.action == "create":
        print(json.dumps(ensure_instance(api, args.machine_type), indent=2))
    elif args.action == "status":
        inst = api.get_optional(f"{ZONE_URI}/instances/{INSTANCE}")
        addr = api.get_optional(f"{REGION_URI}/addresses/{ADDRESS_NAME}")
        fw = api.get_optional(f"{BASE_COMPUTE}/global/firewalls/{FIREWALL_NAME}")
        print(json.dumps({
            "instance": inst["name"] if inst else None,
            "status": inst["status"] if inst else "MISSING",
            "machine_type": inst["machineType"].rsplit("/", 1)[-1] if inst else None,
            "static_ip": addr["address"] if addr else None,
            "firewall_ranges": fw.get("sourceRanges") if fw else None,
        }, indent=2))
    elif args.action == "start":
        inst = api.request(f"{ZONE_URI}/instances/{INSTANCE}")
        if inst["status"] != "RUNNING":
            api.wait_op(api.request(f"{ZONE_URI}/instances/{INSTANCE}/start", method="POST", body={}))
        print(json.dumps({"instance": INSTANCE, "status": "RUNNING"}))
    elif args.action == "stop":
        inst = api.request(f"{ZONE_URI}/instances/{INSTANCE}")
        if inst["status"] != "TERMINATED":
            api.wait_op(api.request(f"{ZONE_URI}/instances/{INSTANCE}/stop", method="POST", body={}))
        print(json.dumps({"instance": INSTANCE, "status": "TERMINATED"}))
    elif args.action == "set-machine":
        inst = api.request(f"{ZONE_URI}/instances/{INSTANCE}")
        if inst["status"] != "TERMINATED":
            raise SystemExit("Stop instance before changing machine type")
        api.wait_op(api.request(
            f"{ZONE_URI}/instances/{INSTANCE}/setMachineType",
            method="POST",
            body={"machineType": f"{ZONE_URI}/machineTypes/{args.machine_type}"},
        ))
        print(json.dumps({"instance": INSTANCE, "machine_type": args.machine_type}))
    elif args.action == "firewall-set":
        print(json.dumps(set_firewall(api, args.cidr), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
