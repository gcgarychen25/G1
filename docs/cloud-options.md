# G0 rental proposal

Prepared 2026-10-26. Status: **proposal, not authorized or launch-ready**. No resources were created and no charges were incurred. This document distinguishes verified public facts, spending ceilings, and account-specific inputs still needed.

## Preferred topology

Use one RunPod on-demand A100 80GB for the Qwen server and the two-step training compatibility probe, plus one AWS EC2 `m8i.2xlarge` in `us-east-1` for the official OSWorld Docker/KVM environment. The two services connect through an authenticated SSH tunnel. Keep the GPU allocated for at most six hours, including setup, and the CPU host for at most six hours. Choose a nearby RunPod US data center after inspecting availability; no specific data-center stock has been verified.

This recommendation preserves the existing project Docker runtime. It does **not** assume that a RunPod GPU container exposes KVM or supports privileged nested Docker. RunPod documents container-based templates and says Docker Compose is unsupported in Pods. The CPU host is separate for this reason. [RunPod templates](https://docs.runpod.io/pods/templates/overview), [Pod management](https://docs.runpod.io/pods/manage-pods)

AWS now officially supports KVM nested virtualization on M8i and other listed families. Launch with `--cpu-options NestedVirtualization=enabled`; verify the specific region/type using `describe-instance-types` before launch and verify `/dev/kvm` after boot. The `m8i.2xlarge` shape supplies 8 vCPUs and 32 GiB RAM. This is documented platform support, **not** an observed successful G1 VM run. [AWS nested virtualization](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/amazon-ec2-nested-virtualization.html), [M8i specifications](https://aws.amazon.com/ec2/instance-types/m8i/)

Use Ubuntu x86-64 with Docker Engine, 200 GB gp3 storage at baseline IOPS/throughput, KVM and TUN device access, and one OSWorld VM at a time. The official OSWorld Docker backend defaults to a 4-vCPU/4-GiB guest; extra host memory accommodates controller/evaluator dependencies. The VM disk and exact image bytes remain part of runtime preflight. [Pinned official OSWorld Docker guidance](https://github.com/xlang-ai/OSWorld/blob/044bc33901cb893808e3f91ebc9a17ed8e54b44c/README.md#docker-server-with-kvm-support-for-better-performance)

## Public prices and spending envelope

RunPod's public pricing page, retrieved 2026-10-26 and labeled updated October 8, listed A100 PCIe 80GB and A100 SXM 80GB at **$1.79/hour**. This is an advertised rate, not an account-specific offer or availability guarantee; deployment-console pricing controls. A40/A6000 48GB were listed at $0.59/hour, but their capacity/performance for this exact visual-history and LoRA workload is unmeasured, so A100 is the initial feasibility choice. [RunPod pricing](https://www.runpod.io/pricing)

RunPod bills on-demand compute/storage by the second, documents no ingress/egress fee, and lists running container/volume storage at $0.10/GB-month. Stopped volume storage still costs $0.20/GB-month. Do not create a separate persistent network volume for this small batch. [RunPod Pod pricing](https://docs.runpod.io/pods/pricing)

The exact current AWS Linux on-demand `m8i.2xlarge` price was **not retrieved**, so $0.75/hour below is a go/no-go ceiling, not a quoted rate. EBS is billed for provisioned capacity until deletion; AWS's pricing example uses $0.08/GB-month but explicitly makes that rate region-dependent. Obtain the regional quote before authorization. [AWS pricing lookup API](https://docs.aws.amazon.com/cli/latest/reference/pricing/get-products.html), [EBS pricing](https://aws.amazon.com/ebs/pricing/)

| Item | Bounded batch assumption | Maximum allocation |
|---|---|---:|
| A100 80GB GPU | At most 6 hours at a console quote no greater than $2/hour | $12.00 |
| EC2 CPU host | At most 6 hours at an exact quote no greater than $0.75/hour | $4.50 |
| All storage and public IPv4 | 100 GB RunPod disk + 200 GB EBS; delete after export | $1.00 |
| AWS network/artifact transfer | Explicit allowance; avoid NAT gateway and paid managed endpoints | $2.00 |
| Tax/payment uncertainty | Must be reconciled with the actual account quote | $3.00 |
| Setup failure/teardown contingency | Within the same batch cap, not extra rental authorization | $6.00 |
| **Proposed maximum** | **Never exceed the feasibility envelope** | **$28.50** |

At the advertised GPU rate its six-hour component would be $10.74. The table deliberately uses the higher $12 ceiling. This is a bounded planning envelope, not a measured throughput/cost forecast. Stop useful work before hour 5.5; retain the remaining time for artifact export and confirmed deletion. Spending still counts if compatibility fails. Final-evaluation money remains protected by `budget/policy.json`.

## Read-only quote and capability checks

These commands read account-visible metadata; they do not create instances. They require an already configured AWS CLI, and must not print credentials. Preserve their JSON output with the eventual batch plan.

```sh
aws ec2 describe-instance-types --region us-east-1 \
  --instance-types m8i.2xlarge \
  --query 'InstanceTypes[].{Type:InstanceType,Features:ProcessorInfo.SupportedFeatures}'

aws pricing get-products --region us-east-1 --service-code AmazonEC2 \
  --filters \
  Type=TERM_MATCH,Field=instanceType,Value=m8i.2xlarge \
  Type=TERM_MATCH,Field=location,Value='US East (N. Virginia)' \
  Type=TERM_MATCH,Field=operatingSystem,Value=Linux \
  Type=TERM_MATCH,Field=tenancy,Value=Shared \
  Type=TERM_MATCH,Field=preInstalledSw,Value=NA \
  Type=TERM_MATCH,Field=capacitystatus,Value=Used \
  --output json > artifacts/cloud/aws-m8i-quote.json
```

Select the OnDemand hourly USD dimension from that response, not a reserved-instance term. Separately inspect RunPod's account-visible A100 offer, region, CUDA driver, storage allocation, total hourly charge, and tax. Exact offer IDs, AWS AMI ID, availability zone, subnet/security group, current quota, and invoice treatment are not known yet.

## Images, bootstrap, and commands

The OSWorld container pin is already recorded in `configs/runtime/g0.json`:

```text
happysixd/osworld-docker@sha256:0e6497a9295647cf05bf2b2af522fdd79bdeba2737595259cab310a3bcf6baa9
```

This digest was inspected in pinned CUA source; registry pullability has not been tested. The official Ubuntu QCOW2 still needs staging and its SHA256 recorded. The GPU container image and EC2 Ubuntu AMI must be resolved to immutable digest/ID and tested before launch. **No GPU image digest or runnable provider launch command is invented here.** Use the pinned CUA dependency lock for SGLang and the project lock for the separate SFT environment; their Linux/CUDA compatibility is the experiment to measure.

After bounded authorization and provisioning, exact project-side bootstrap/check commands are:

```sh
# In a staged project checkout on each relevant host:
uv sync --frozen --extra test --extra data --extra sft --extra native-check

# On the CPU host, after Docker, QCOW2 and official evaluator dependencies exist:
test -r /dev/kvm && test -w /dev/kvm && test -c /dev/net/tun
docker pull happysixd/osworld-docker@sha256:0e6497a9295647cf05bf2b2af522fdd79bdeba2737595259cab310a3bcf6baa9
docker tag happysixd/osworld-docker@sha256:0e6497a9295647cf05bf2b2af522fdd79bdeba2737595259cab310a3bcf6baa9 happysixd/osworld-docker:latest

# In the pinned CUA/SGLang environment on the GPU host:
python -m sglang.launch_server --model-path /artifacts/Qwen3.5-4B \
  --host 127.0.0.1 --port 30000

# On the CPU host, with the SSH tunnel and finalized config in place:
.venv/bin/python scripts/doctor.py --config configs/runtime/g0.cloud.json --verify-weights
timeout --signal=TERM --kill-after=60s 1800s .venv/bin/python scripts/smoke.py \
  --config configs/runtime/g0.cloud.json --tasks data/manifests/tasks.jsonl \
  --task-id g1-dev-note-20261026 --run-id g0-real-smoke-001 --seed 20261025
```

`g0.cloud.json` must be created from `g0.json` with observed checkpoint/disk hashes, staged paths, exact `/get_model_info` identity, and the bounded authorization reference. It does not currently exist. The original checkpoint must be byte-identical on the controller and GPU host. The smoke task is independently authored development material; do not profile final tasks. Additional realistic-history measurements and the two-step compatibility probe use the existing preparation/training CLIs after their preflights pass. Do not represent native rendering alone as a gradient update.

## Teardown and resume

Before paid launch, install an **external** six-hour watchdog that survives failure of the experiment process and performs provider deletion. A shell timeout stops Python, not billing. Verify watchdog credentials and exact owned resource IDs before starting. Do not rely on a local laptop staying awake. At timeout/failure, capture partial results first when possible and delete the owned rental resources even if artifact capture fails.

The provider teardown commands, once the actual owned IDs are recorded, are:

```sh
runpodctl pod delete "$G1_RUNPOD_POD_ID"
aws ec2 terminate-instances --region us-east-1 --instance-ids "$G1_EC2_INSTANCE_ID"
aws ec2 wait instance-terminated --region us-east-1 --instance-ids "$G1_EC2_INSTANCE_ID"
```

Configure the batch EBS volumes with `DeleteOnTermination=true`; verify no owned volume, snapshot, public address, or RunPod persistent volume remains billable afterward. Pod stopping alone retains charged storage. Preserve only the job's own resources for cleanup, never broad `docker rm` or account-wide deletion. [RunPod delete/stop behavior](https://docs.runpod.io/pods/manage-pods), [EC2 termination](https://docs.aws.amazon.com/cli/latest/reference/ec2/terminate-instances.html)

Copy `results/g0-real-smoke-001/`, compatibility checkpoints/training evidence, exact config/quote/image pins, and receipts back to the local project artifact area before deletion; save their hashes. A failed attempt remains evidence and is never overwritten. Retry uses a new run/attempt/job ID. Training resume requires optimizer/scheduler/Trainer state; an exported final adapter alone is insufficient.

## Alternatives and remaining blockers

RunPod-only OSWorld was not selected because privileged Docker/KVM support is not verified. AWS bare metal can host KVM but has no price advantage established for this small batch. Official OSWorld also has an AWS AMI provider; using it would require a separately validated runtime adapter/configuration. The Daytona path changes the desktop distribution/application image and is unsuitable as an automatic substitute for the frozen official-image protocol.

The remaining pre-authorization work is concrete: account-visible CPU/GPU quotes and capacity; immutable GPU image and Ubuntu AMI; registry pullability; QCOW2 bytes/hash; installed official evaluator dependencies; staged data; exact six-hour watchdog/deletion implementation; final artifact destination; and one complete priced command bundle. No paid launch is authorized by selecting this proposal.

The attempted read-only shell retrieval of AWS's public pricing JSON was not executed because automatic approval review could not complete due to a usage limit. This was a review-service failure, not an unsafe-action determination. Consequently the exact CPU price is left unknown rather than substituted from an unverified third-party price table.
