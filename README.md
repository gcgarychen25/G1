# G1 — computer-use post-training

G1 post-trains desktop computer-use models. The completed reasoning SFT pilot trained one Chrome adapter and one visual adapter on 25 verified demonstrations each.

## Launch the five-domain SFT recipe

Copy the launch settings once and fill in your [Perlmutter paths, allocation, and warmup choice](docs/runbooks/scalecua50-pilot.md#launch-from-your-workstation). Then run the launcher from the repository root.

```bash
cp -n configs/cloud/nersc-pilot.example.json artifacts/nersc-launch.json
# Fill in artifacts/nersc-launch.json before launching.
.venv/bin/python scripts/nersc/launch_pilot.py artifacts/nersc-launch.json
```

The launcher verifies the local bundle, transfers it to Perlmutter, and prints the Slurm job ID for step 2. Use the [pilot runbook](docs/runbooks/scalecua50-pilot.md) to inspect the result and resume.

## 1. Training stages

![Base model feeds SFT. RL and MOPD are planned stages.](docs/figures/post-training-stages.svg)

[RL placeholder](g1/training/async_grpo/README.md) · [MOPD placeholder](g1/training/mopd/README.md)

## 2. SFT system

![The dataset and native CUA-Lite renderer feed SFT on NERSC. Modal serves each model and runs Lite.OSWorld desktop tasks in a separate sandbox.](docs/figures/sft-system.svg)

## 3. The 50-trace recipe

| Component | Current setting |
|---|---|
| Dataset | **Lite.ScaleCUA**, 50 verified GPT-5.5 desktop trajectories and 348 turns |
| Base model | **Qwen3.5-4B**, pinned revision |
| Harness | **CUA-Lite** with the Qwen3.5 adapter, native tool calls, reasoning, and the latest screenshot plus text history |
| Training | One BF16 A100 on **NERSC Perlmutter**, using Slurm and Podman-HPC |
| LoRA recipe | Rank 32, alpha 64, one epoch, seven optimizer steps |
| Evaluation | **Modal**, ten frozen Lite.OSWorld tasks, base versus step 7, thinking enabled in both arms |
| Task sandbox | **Lite.OSWorld Docker desktop** and verifier in a Modal CPU VM. SGLang runs in a separate GPU sandbox. |

The five-domain inputs passed the local audit. The [pilot recipe](docs/plans/2026-11-21-scalecua50-reasoning-pilot-handoff.md#1-freeze-the-experiment-recipe) records the exact revisions and warmup options. The completed two-adapter run and its live evaluation scores are in the [run log](docs/G1_RUN_LOG.md#2026-11-22--chrome-first-25-trace-lora-and-five-task-evaluation).

## Repository structure

```text
G1/
├── g1/
│   ├── contracts/                # Records, hashes, and budgets
│   ├── data/                     # Trace validation, rendering, and export
│   │   └── sources/              # Planned dataset adapters
│   ├── runtime/                  # Model serving and desktop integration
│   │   └── rollouts/             # Planned shared episode collection
│   ├── training/
│   │   ├── runner.py             # Active LoRA SFT trainer
│   │   ├── sft/                  # Future home of SFT
│   │   ├── async_grpo/           # Planned RL learner
│   │   └── mopd/                 # Planned distillation learner
│   └── evaluation/               # Task protocols, scoring, and comparisons
├── configs/                      # Data, training, runtime, and cloud settings
├── scripts/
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
