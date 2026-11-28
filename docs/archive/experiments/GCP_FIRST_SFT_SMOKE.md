# Proposed first GCP experiment — one real trajectory, one LoRA update

Status update: user authorized one $3/one-hour run and requested two trajectories. Implementation is `configs/sft/gcp_smoke_two.json` with two optimizer updates, five assistant steps and416supervisedtokens; one trajectory per update, seed42. Pinned official image and startup/launch/export scripts are in `scripts/cloud/`. $3 reserved in the separate course ledger. Local validation:88tests passed; real processor preflight passes all five steps (17,093inputtokens), CUDA untested locally. No GPU VM has launched; Cloud Shell bundle transfer awaits Chrome file-upload access. The original one-trajectory proposal below is retained as history.

Use the CS 5672 education billing account, confirmed November2 to have $50.00 unused credit. Keep the private full billing ID in ignored `artifacts/gcp-account-check-20261102/summary.json`, not published configuration. Create a dedicated G1 course project and verify its exact billing account ID before enabling resources. The three course account display names are identical, so positional selection is unacceptable.

## Experiment

Input: the existing verified `artifacts/real-cua-smoke-v2` export: one verifier-successful GPT-5.5 Lite.ScaleCUA trajectory, two assistant steps,147 supervised tokens. Both native source screenshots are1920×1080 and are processed to1920×1088. Teacher reasoning is retained. This is a partial-source-pool diagnostic, not the final5K dataset or an evaluation result.

Run `scripts/train_sft.py --config configs/sft/real_cua_smoke.json --execute` on the staged project after its preflight and reservation pass. The actual config must point to the v2 export and record the cloud code/model/dependency identity. One optimizer update processes the complete trajectory. Use BF16, r32/alpha64, frozen vision/base, full hybrid-attention and MLP LoRA coverage. Smoke has zero warmup to avoid a zero-learning-rate first update. Its LR is a diagnostic proposal, not a main-run pilot selection.

Success requires finite loss, nonzero LoRA gradients, changed adapter weights, unchanged frozen-base digest, saved/reloaded adapter equality, and a valid native action generated after reload. Retain failed checks, logs and adapter artifacts; no GUI task-success claim follows from parsing an action.

## Proposed hardware and spending boundary

Quota-driven first choice: **one L4 24GB, g2-standard-8**, in us-central1, one process/device. The observed regional quota already permits one L4; A100 GPU and A2 CPU limits are zero. The official public Iowa on-demand table retrieved November2 lists **$0.853624312 per VM-hour** for g2-standard-8 (GPU+8vCPU+32GiB host RAM). Final Console quote controls; do not launch above $1/hour. [Official accelerator pricing](https://cloud.google.com/products/compute/pricing/accelerator-optimized)

The real smoke has short, already validated inputs (6,723 input tokens across two turns). BF16/r32 LoRA on24GB is plausible but **GPU memory fit has not been measured**. Keep reasoning,1920×1080 source images and exact native tokenization. If this run OOMs, preserve peak-memory/failure evidence and stop; decide separately whether an A100 quota request is needed. Do not silently shrink images or switch to QLoRA. T4 is not the initial BF16 target.

Proposed batch limit: **one hour total billed lifetime, $3 total maximum** including setup, boot disk, IP and artifact transfer; protect at least $47 of course credit. This remains a proposal, not a ledger reservation or paid-launch authorization. Do not run the full5K,20-example overfit or additional GPUs under this smoke allocation.

Stage only sanitized project code, pinned source/model/processor and the tiny v2 export. Do not upload credential files or the private account-mapping artifact. The64.2GB source pool and an OSWorld/KVM host are unnecessary for this dataset-only smoke. Resolve an immutable vendor image and CUDA-compatible driver/Python3.12 dependency bundle before requesting paid launch.

Enforce provider-side `maxRunDuration=3600s` and `instanceTerminationAction=DELETE`, with boot-disk auto-delete, plus a process timeout shorter than the VM lifetime. Export adapter/logs/hashes before deletion and verify resources are gone. A budget alert alone does not terminate billing. [Supported runtime/deletion controls](https://cloud.google.com/compute/docs/instances/limit-vm-runtime)

## Verified project and quota

Project: `your-gcp-project-2`, display name G1 Research, academic organization. Exact-ID CloudShell billing link returned billingEnabled=true for the verified research account; the Console account-management table independently shows this project. ComputeEngine API enabled. User approved standard SDK/CloudShell authorization. No guessed billing option was selected.

Observed limits/usage (2026-11-02):

| Scope/metric | Limit | Used |
|---|---:|---:|
| Global GPUS_ALL_REGIONS (refreshed after approval) | 1 | 0 |
| us-central1 NVIDIA_L4_GPUS | 1 | 0 |
| us-central1 NVIDIA_T4_GPUS | 1 | 0 |
| us-central1 NVIDIA_A100_GPUS | 0 | 0 |
| us-central1 NVIDIA_A100_80GB_GPUS | 0 | 0 |
| us-central1 A2_CPUS | 0 | 0 |
| us-central1 CPUS | 200 | 0 |
| us-central1 INSTANCES | 24 | 0 |

**Global quota cleared:** the requested increase to1 was approved and the refreshed Console now shows1, usage0. Quota approval is not a zone-capacity guarantee; check capacity/quote when preparing the actual batch. No chargeable VM was created merely to test capacity. Remaining launch preparation: immutable VM image and startup/result-export bundle, cloud config bound to the separate course budget policy/ledger, and paid-launch authorization. The existing local smoke config still points to the historical budget files and is not itself a ready GCP launch bundle.

This proposal supersedes the earlier A100/$5 preliminary suggestion based on the observed account quotas. It does not imply that a5K run fits the remaining credit or this hardware; measure smoke and20-example stages first.
