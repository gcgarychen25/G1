# G1 repository layout

Start with the [README overview](../README.md#repository-structure) or [runbooks](../README.md#runbooks). This map shows the project files, local run inputs, and the intended placement of future methods.

## Current repository tree

The tree expands repository source, configs, docs, tests, and checked-in evidence to the file level. The five planned directories under `g1/` each contain a README describing their ownership. Local weights, upstream checkouts, and worker bundles are shown separately below.

```text
G1/
├── budget/
│   ├── gcp-course-ledger.jsonl
│   ├── gcp-course-policy.json
│   ├── ledger.jsonl
│   └── policy.json
├── configs/
│   ├── cloud/
│   │   ├── gcp-smoke.proposed.json
│   │   └── nersc-pilot.example.json
│   ├── data/
│   │   ├── recipe.json
│   │   ├── renderer.paper-action-only.json
│   │   ├── renderer.paper-reasoning.json
│   │   ├── scalecua-source.json
│   │   ├── scalecua.action-only.json
│   │   ├── scalecua.reasoning.json
│   │   ├── scalecua.smoke-two.json
│   │   └── sources.json
│   ├── eval/
│   │   ├── lite-osworld.paper-target.json
│   │   ├── lite-scalecua-overfit-five.json
│   │   ├── osworld-heldout-20.json
│   │   ├── osworld-heldout-20.manifest.json
│   │   ├── osworld-test-all.json
│   │   ├── profile.template.json
│   │   └── protocol.draft.json
│   ├── runtime/
│   │   ├── g0.json
│   │   └── reasoning-eval.json
│   └── sft/
│       ├── g0.json
│       ├── gcp_smoke_two.json
│       ├── real_cua_general.json
│       ├── real_cua_overfit.json
│       ├── real_cua_overfit_reasoning.json
│       ├── real_cua_pilot.json
│       ├── real_cua_pilot_reasoning.json
│       ├── real_cua_reasoning_general.json
│       └── real_cua_smoke.json
├── data/
│   ├── dev_tasks/
│   │   └── g0_note.json
│   └── manifests/
│       ├── tasks.jsonl
│       └── train.jsonl
├── docs/
│   ├── decisions/
│   │   └── 2026-11-20-scalecua-family-policy.md
│   ├── experiments/
│   │   ├── GCP_FIRST_SFT_SMOKE.md
│   │   └── NERSC_SCALECUA_RESUME.md
│   ├── figures/
│   │   ├── post-training-stages.svg
│   │   └── sft-system.svg
│   ├── plans/
│   │   ├── 2026-10-25-g0-implementation.md
│   │   ├── 2026-11-02-gcp-smoke-design.md
│   │   ├── 2026-11-20-reasoning-lora-paper-parity.md
│   │   ├── 2026-11-21-repo-modularization.md
│   │   └── 2026-11-21-scalecua50-reasoning-pilot-handoff.md
│   ├── runbooks/
│   │   ├── local-setup.md
│   │   ├── scalecua50-pilot.md
│   │   └── sft.md
│   ├── specs/
│   │   └── G1_Codex_Project_Spec_2026-11-01.md
│   ├── workstreams/
│   │   ├── W1-handoff.md
│   │   ├── W1.md
│   │   ├── W2-handoff.md
│   │   ├── W2.md
│   │   ├── W3-handoff.md
│   │   ├── W3.md
│   │   ├── W4-handoff.md
│   │   ├── W4.md
│   │   ├── W5.md
│   │   ├── W6.md
│   │   ├── W7-contracts-handoff.md
│   │   ├── W7-handoff.md
│   │   ├── W7-sourceaudit-handoff.md
│   │   └── W7.md
│   ├── cloud-options.md
│   ├── data-audit.md
│   ├── decisions.md
│   ├── DELEGATION.md
│   ├── G1_EVAL_PROTOCOL.md
│   ├── G1_GAP_ANALYSIS.md
│   ├── G1_RUN_LOG.md
│   ├── G1_SFT_PROTOCOL.md
│   ├── G1_SOURCE_AUDIT.md
│   ├── lineage-review.md
│   ├── protocol.md
│   ├── repository-layout.md
│   ├── stack-runtime.md
│   ├── stack.md
│   ├── status.md
│   └── training.md
├── g1/
│   ├── contracts/
│   │   ├── __init__.py
│   │   ├── budget.py
│   │   └── core.py
│   ├── data/
│   │   ├── sources/
│   │   │   └── README.md
│   │   ├── __init__.py
│   │   ├── audit.py
│   │   ├── export.py
│   │   ├── native.py
│   │   └── scalecua.py
│   ├── evaluation/
│   │   ├── __init__.py
│   │   ├── metrics.py
│   │   ├── muse.py
│   │   ├── protocol.py
│   │   ├── runner.py
│   │   └── splits.py
│   ├── runtime/
│   │   ├── rollouts/
│   │   │   └── README.md
│   │   ├── __init__.py
│   │   ├── bridge.py
│   │   ├── preflight.py
│   │   ├── runner.py
│   │   └── serving.py
│   ├── training/
│   │   ├── async_grpo/
│   │   │   └── README.md
│   │   ├── mopd/
│   │   │   └── README.md
│   │   ├── sft/
│   │   │   └── README.md
│   │   ├── __init__.py
│   │   ├── acceptance.py
│   │   ├── config.py
│   │   ├── data.py
│   │   ├── pilot.py
│   │   ├── runner.py
│   │   └── trajectory.py
│   ├── __init__.py
│   └── milestone.py
├── release/
│   ├── g0.json
│   └── manifest.json
├── reports/
│   └── implementation.md
├── results/
│   ├── g0-smoke-local-prerequisite-check-20261026/
│   │   ├── attempt-0/
│   │   │   ├── config.json
│   │   │   ├── preflight.json
│   │   │   └── task.json
│   │   ├── config.json
│   │   └── run.json
│   ├── local-verification-20261026/
│   │   ├── pytest.txt
│   │   └── verification.json
│   ├── local-verification-20261026-final/
│   │   ├── pytest.txt
│   │   └── verification.json
│   ├── runtime-preflight-20261026/
│   │   └── preflight.json
│   ├── runtime-preflight-20261026-final/
│   │   └── preflight.json
│   ├── runtime-preflight-20261026-v2/
│   │   └── preflight.json
│   ├── runtime-preflight-20261026-v3/
│   │   └── preflight.json
│   ├── g1-validation-20261102.json
│   ├── gcp-readiness-preflight-20261102.json
│   ├── gcp-two-preflight-local.json
│   ├── local-cli-checks-20261026.json
│   ├── real-cua-training-preflight-20261102-v2.json
│   ├── real-cua-training-preflight-20261102.json
│   └── training-preflight-20261026.json
├── scripts/
│   ├── cloud/
│   │   ├── compare_muse_eval.py
│   │   ├── gcp-export.sh
│   │   ├── gcp-launch.sh
│   │   ├── gcp-startup.sh
│   │   ├── gcp-worker.sh
│   │   ├── modal_scalecua211.py
│   │   ├── modal_smoke.py
│   │   ├── muse_desktop_eval.py
│   │   ├── muse_modal_eval.py
│   │   └── package_gcp_smoke.py
│   ├── nersc/
│   │   ├── Containerfile
│   │   ├── finish-continuation.sh
│   │   ├── finish-epoch.sh
│   │   ├── launch_pilot.py
│   │   ├── manifest_pilot.py
│   │   ├── prepare-pilot-config.py
│   │   ├── submit-continuation.sh
│   │   ├── train-manifest-pilot.slurm
│   │   └── train-pilot.slurm
│   ├── audit_data.py
│   ├── audit_scalecua_returns.py
│   ├── audit_sft_chain.py
│   ├── budget.py
│   ├── check_g0.py
│   ├── compare.py
│   ├── compare_export_survivors.py
│   ├── doctor.py
│   ├── eval.py
│   ├── export_fireworks_muse.py
│   ├── export_sft.py
│   ├── freeze_matched_selection.py
│   ├── prepare_compatibility.py
│   ├── prepare_scalecua.py
│   ├── score_heldout.py
│   ├── smoke.py
│   └── train_sft.py
├── tests/
│   ├── contracts/
│   │   ├── test_budget.py
│   │   └── test_contracts.py
│   ├── data/
│   │   ├── conftest.py
│   │   ├── test_audit.py
│   │   ├── test_export.py
│   │   ├── test_native_contract.py
│   │   ├── test_native_integration.py
│   │   ├── test_parquet.py
│   │   └── test_scalecua.py
│   ├── evaluation/
│   │   ├── conftest.py
│   │   ├── test_compare.py
│   │   ├── test_metrics.py
│   │   ├── test_protocol.py
│   │   ├── test_runner.py
│   │   └── test_splits.py
│   ├── integration/
│   │   ├── test_development_task.py
│   │   ├── test_g0.py
│   │   └── test_manifest_pilot.py
│   ├── runtime/
│   │   ├── test_native_agent.py
│   │   └── test_runtime.py
│   └── training/
│       ├── test_acceptance.py
│       ├── test_data.py
│       ├── test_pilot.py
│       └── test_trajectory.py
├── .gitignore
├── G1_SPEC.md
├── pyproject.toml
├── README.md
└── uv.lock
```

## Local inputs and run artifacts

The paths below are present in this workspace and ignored by Git. The tree expands the paths used by the current pilot. The bundle contains a packaged copy of the worker source and its own input and evaluation snapshots.

```text
G1/
├── .upstream/
│   ├── cua-lite/                          # Pinned native renderer and harness
│   └── OSWorld/                           # Pinned official environment for G0
├── .venv/                                 # Local Python environment
├── Qwen3.5-4B/                             # Pinned model weights and processor
└── artifacts/
    ├── source-audit-20261101/              # Verified source shards and catalog evidence
    ├── real-cua-smoke-v2/                  # Existing single-trajectory SFT export
    ├── scalecua50-five-domain-reasoning/
    │   ├── images/
    │   ├── train.jsonl
    │   ├── train.jsonl.manifest.json
    │   ├── selected-trajectories.json
    │   ├── task-breakdown.csv
    │   ├── training-config.json
    │   └── audit.json
    ├── scalecua50-perlmutter-pilot-post-cleanup/
    │   ├── bundle.json
    │   ├── recipe.json
    │   ├── batch-plan.json
    │   ├── export/                        # Frozen data, sidecars, and screenshots
    │   ├── evaluation/
    │   │   ├── configs/                   # Frozen task catalog, subset, and protocol
    │   │   ├── baseline.py
    │   │   ├── merge-reference.py
    │   │   ├── proxy.py
    │   │   └── setup.sh
    │   ├── g1/                            # Packaged worker source
    │   ├── scripts/                       # Packaged trainer and Slurm launcher
    │   ├── pyproject.toml
    │   └── uv.lock
    ├── scalecua50-perlmutter-pilot-post-cleanup.receipt.json
    ├── osworld-baseline-modal/heldout10/    # Archived ten-task runner and baseline
    └── chrome-single-trace-overfit/        # Prior diagnostic and merge reference
```

Each submitted pilot segment adds a config and ledger, worker logs, and checkpoint proofs under `segments/<segment-id>/` in the transferred bundle. See the [pilot handoff](plans/2026-11-21-scalecua50-reasoning-pilot-handoff.md#5-train-and-resume-within-six-gpu-hours) for the exact paths.

## Target post-training layout

This shows where future code belongs. The current SFT modules stay directly under `g1/training/` until their imports and the pilot bundle can be checked together. Each new method gets a script and recipe directory with its first runnable implementation.

```text
G1/
├── g1/
│   ├── contracts/                         # Shared records, hashes, budgets
│   ├── data/
│   │   ├── sources/                       # One adapter and admission policy per source
│   │   ├── audit.py                       # Shared trace and split checks
│   │   ├── native.py                      # Native rendering
│   │   └── export.py                      # Export construction
│   ├── runtime/
│   │   ├── bridge.py                      # Environment integration
│   │   ├── serving.py                     # Model endpoint and responses
│   │   └── rollouts/                      # Policy-versioned episode collection
│   ├── training/
│   │   ├── sft/                           # Collation, supervised loss, and SFT resume
│   │   ├── async_grpo/                    # Group admission, policy updates, and learner state
│   │   └── mopd/                          # Teacher targets, distillation loss, and resume
│   └── evaluation/                       # Shared protocols, task splits, and paired scores
├── configs/
│   ├── data/
│   ├── runtime/
│   ├── eval/
│   ├── cloud/
│   ├── sft/
│   ├── async_grpo/                        # Planned with the first runnable recipe
│   └── mopd/                              # Planned with the first runnable recipe
├── scripts/
│   ├── prepare_scalecua.py
│   ├── train_sft.py
│   ├── train_async_grpo.py                # Planned
│   ├── train_mopd.py                      # Planned
│   ├── eval.py
│   ├── nersc/
│   └── cloud/
├── tests/                                 # Unit coverage and end-to-end fixtures
└── artifacts/                             # Immutable run inputs and evidence
```

| Change | Start here |
|---|---|
| Add a dataset adapter or source admission policy | [Dataset sources](../g1/data/sources/README.md) |
| Collect episodes from a served policy | [Policy rollouts](../g1/runtime/rollouts/README.md) |
| Change the supervised objective or collator | [SFT](../g1/training/sft/README.md) |
| Add verifier-backed grouped policy updates | [Async GRPO](../g1/training/async_grpo/README.md) |
| Add teacher targets and a distillation objective | [MOPD](../g1/training/mopd/README.md) |

[Migration plan](plans/2026-11-21-repo-modularization.md#after-the-pilot) · [Source and lineage review](lineage-review.md) · [Data audit](data-audit.md) · [Training and resume](training.md) · [Runtime prerequisites](stack-runtime.md)
