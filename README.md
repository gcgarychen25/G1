# G1 — computer-use post-training

G1 post-trains desktop computer-use models. The current Chrome experiment uses LoRA on-policy distillation (OPD) with **Qwen3.5-4B** as the student and **Qwen3.8-27B** as the candidate teacher.

## Chrome OPD system

The wave-synchronous runner uses two A100 80 GB GPUs on NERSC Perlmutter for model serving and training. A GCP Harbor pool hosts the OSWorld-Verified desktops and verifier. [OPD entry point](scripts/train_opd.py)

```mermaid
flowchart LR
    desktop["GCP Harbor<br/>OSWorld desktop and verifier"]
    agent["CUA-Lite<br/>Student rollout loop"]
    serve["Perlmutter GPU 0<br/>SGLang serves Qwen3.5-4B"]
    train["Perlmutter GPU 1<br/>Frozen 27B scorer and 4B LoRA learner"]
    desktop <-->|screenshots and actions| agent
    agent <-->|prompts and generated tokens| serve
    agent -->|recorded turns| train
    train -->|hot-load updated weights| serve
```

Each wave collects Chrome rollouts from one student policy version. CUA-Lite handles screenshot history and GUI actions. G1 records the rendered prompts, screenshots, exact generated token IDs, and serving log probabilities. The frozen teacher scores those student turns for the JSD loss over its top 64 tokens, the sampled token if outside the top 64, and the remaining probability mass. The 27B setup offloads the teacher to CPU before the 4B LoRA update. The runner saves a checkpoint and hot-loads the merged weight changes into SGLang before the next wave.

### Validation status

- **End-to-end pilot passed.** Two one-episode waves scored 6,624 student tokens, saved two LoRA checkpoints, and hot-loaded both updates. The second episode ran on the first updated policy. The local receipts are under `artifacts/harbor-opd/gate-c/opd-pilot-38-27b/`.
- **Chrome teacher qualification is pending.** The first 27B run on the mixed dev set used the 4B prompt and stopped after two malformed-action failures. The planned Chrome comparison uses native CUA-Lite adapters and matched Harbor settings on dev and calibration tasks. The frozen split has 31 train, 4 dev, and 10 held-out Chrome tasks reserved for final evaluation. [Task manifest](configs/eval/osworld-opd-splits.json)
- **Full-run checks are pending.** Measure probability on nonshared token IDs before applying shared-vocabulary masking, investigate the post-reload log-probability outliers, and verify an eight-episode wave followed by checkpoint resume using 27B. The checked-in Chrome config selects 9B and disables teacher offload. The 27B pilot used a separate config with offload enabled. [Chrome training config](configs/opd/chrome.json)

[Original OPD design](docs/plans/2026-11-24-g1-opd-system-design.md) · [27B model and runtime handoff](docs/plans/2026-11-25-codex-handoff-qwen38-opd.md)

## Earlier reasoning SFT work

The completed reasoning SFT pilot trained one Chrome adapter and one visual adapter on 25 verified demonstrations each. [Training and live evaluation results](docs/G1_RUN_LOG.md#2026-11-22--chrome-first-25-trace-lora-and-five-task-evaluation)

![The dataset and native CUA-Lite renderer feed SFT on NERSC. Modal serves each model and runs Lite.OSWorld desktop tasks in a separate sandbox.](docs/figures/sft-system.svg)

### The five-domain SFT recipe

| Component | Recipe setting |
|---|---|
| Dataset | **Lite.ScaleCUA**, 50 verified GPT-5.5 desktop trajectories and 348 turns |
| Base model | **Qwen3.5-4B**, pinned revision |
| Harness | **CUA-Lite** with the Qwen3.5 adapter, native tool calls, reasoning, and the latest screenshot plus text history |
| Training | One BF16 A100 on **NERSC Perlmutter**, using Slurm and Podman-HPC |
| LoRA recipe | Rank 32, alpha 64, one epoch, seven optimizer steps |
| Evaluation | **Modal**, ten frozen Lite.OSWorld tasks, base versus step 7, thinking enabled in both arms |
| Task sandbox | **Lite.OSWorld Docker desktop** and verifier in a Modal CPU VM. SGLang runs in a separate GPU sandbox. |

The five-domain inputs passed the local audit. The [pilot recipe](docs/plans/2026-11-21-scalecua50-reasoning-pilot-handoff.md#1-freeze-the-experiment-recipe) records the exact revisions and warmup options.

Copy the launch settings once and fill in your [Perlmutter paths, allocation, and warmup choice](docs/runbooks/scalecua50-pilot.md#launch-from-your-workstation). Then run the launcher from the repository root.

```bash
cp -n configs/cloud/nersc-pilot.example.json artifacts/nersc-launch.json
# Fill in artifacts/nersc-launch.json before launching.
.venv/bin/python scripts/nersc/launch_pilot.py artifacts/nersc-launch.json
```

The launcher verifies the local bundle, transfers it to Perlmutter, and prints the Slurm job ID for step 2. Use the [pilot runbook](docs/runbooks/scalecua50-pilot.md) to inspect the result and resume.

## Repository structure

```text
G1/
├── g1/
│   ├── contracts/                # Records, hashes, and budgets
│   ├── data/                     # Trace validation, rendering, and export
│   │   └── sources/              # Planned dataset adapters
│   ├── runtime/                  # Model serving and desktop integration
│   │   └── rollouts/             # CUA-Lite rollout records and Harbor pool
│   ├── training/
│   │   ├── runner.py             # LoRA SFT trainer
│   │   ├── opd/                 # Wave-synchronous LoRA distillation
│   │   ├── sft/                  # Future home of SFT
│   │   ├── async_grpo/           # Planned RL learner
│   │   └── mopd/                 # Planned distillation learner
│   └── evaluation/               # Task protocols, scoring, and comparisons
├── configs/                      # Data, training, runtime, and cloud settings
├── scripts/
│   ├── train_opd.py              # OPD training and evaluation entry point
│   └── nersc/                    # Pilot packaging, launch, and resume
├── docs/                         # Runbooks, figures, and experiment history
├── tests/                        # Unit and integration tests
└── artifacts/                    # Local bundles, checkpoints, and logs
```

See the [full directory tree](docs/repository-layout.md) for individual files and the target layout.

## Runbooks

- [50-trace pilot](docs/runbooks/scalecua50-pilot.md) · Launch, resume, and evaluate
- [Other SFT recipes](docs/runbooks/sft.md) · Smoke, overfit, LR pilot, and General SFT
- [Local setup](docs/runbooks/local-setup.md) · Dependencies, pinned checkouts, and tests
- [Run log](docs/G1_RUN_LOG.md) · Completed experiments and evidence
