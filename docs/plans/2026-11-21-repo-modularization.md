# G1 repository modularization plan

**Status** — Revised proposal, 2026-11-21. Repository changes and GPU submission are pending.

**Goal** — Make the active SFT workflow easy to find, package, and reproduce before running the [50-trace reasoning pilot](2026-11-21-scalecua50-reasoning-pilot-handoff.md). Use that workflow to identify which interfaces are worth sharing with future methods.

## Decision

| Approach | Trade-off |
|---|---|
| Make the existing SFT path reproducible first **(selected)** | One small cleanup and a fresh/resume launch wrapper make the next run reproducible. Existing commands and historical runs remain usable. |
| Add one CLI before any moves | Improves discovery but adds a second entry point before the existing stage and platform boundaries have been validated. Revisit when there is a concrete second workflow to route. |
| Build the full stage × method layout first | Provides a consistent tree, but couples the pilot to config, packaging, checkpoint, and import migrations. Async GRPO and MOPD requirements are still open. |

Use the current packages as the starting architecture. `g1/contracts/` already owns shared config loading, canonical hashing, and budget checks. `g1/data/`, `g1/training/`, `g1/evaluation/`, and `g1/runtime/` own distinct parts of the workflow. `scripts/` provides local entry points and hosts provider-specific launch code. Keep these interfaces for the pilot and make the handoff between them reproducible.

## Before the 50-trace pilot

### 1. Freeze the working baseline

- [ ] Capture the working source, including the unpublished reasoning, batching, and audit changes in `g1/training/`, `scripts/`, `tests/training/`, and `configs/`. Record the Git revision and the identity of the exact reviewed source snapshot shipped to NERSC. A tag of the current HEAD would omit the working-tree changes.
- [ ] Run `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python -m pytest -q`. Record the result and skips. Use the native tests in the README when the pinned CUA checkout and Qwen processor are available.
- [ ] Run the full frozen export audit from the [pilot handoff](2026-11-21-scalecua50-reasoning-pilot-handoff.md). Record the export, selected-manifest, and sidecar hashes and the exact seed-42 batch order. Keep the export and its referenced images together.
- [ ] Save a training preflight report for the original recipe. On a CPU host, expect accepted data, dependency, and processor checks to pass, with the CUDA check blocked. Keep an evaluation fixture result from the existing test suite for comparison.

**Done when** the exact lines of code, inputs, and tests used as the baseline can be recovered. Record the proposed warmup change separately from the checkout and workspace cleanup.

**Planning checks on the current working tree** — 226 tests passed with four opt-in tests skipped. The native test run passed five with one skipped for lack of a supplied source shard. The export audit passed all 348 samples with matching processor files and zero over-length rows. A temporary copy of the export preserved the recipe and export hashes and the order of all 50 trajectories. Repeat these checks against the reviewed source snapshot and the final worker package.

### 2. Make the active workflow discoverable

- [ ] Make the README start with the [SFT protocol](../G1_SFT_PROTOCOL.md), the [pilot handoff](2026-11-21-scalecua50-reasoning-pilot-handoff.md), and the [run log](../G1_RUN_LOG.md). Include the CPU preflight, and link to the full provider-specific run instructions from there. Group the existing G0 commands under a compatibility heading.
- [ ] Document the current owners and paths. Data export and audit use `scripts/prepare_scalecua.py`, `scripts/audit_sft_chain.py`, and `g1/data/`. Training uses `scripts/train_sft.py` and `g1/training/`. NERSC submission lives under `scripts/nersc/`. The ten-task Lite.OSWorld harness is the pinned Modal runner referenced by the handoff. Canonical OSWorld and G0 stay discoverable through their own runtime docs.
- [ ] Use a unique directory under the existing ignored `artifacts/` for each new run. Store its resolved config, package/input hashes, logs, and checkpoint manifests alongside the outputs. Link the retained evidence from `docs/G1_RUN_LOG.md`. Keep existing `results/` and `artifacts/` paths, including the historical reproducibility links. `Qwen3.5-4B/` and `.upstream/` are already Git-ignored and used by existing commands.

**Done when** a reader can find preparation, training, and evaluation from the README, and historical commands still resolve with the original paths.

### 3. Package and preflight the pilot through the existing runner

- [ ] Reuse `scripts/nersc/Containerfile`, `scripts/nersc/prepare-pilot-config.py`, and the checks in `scripts/nersc/train-pilot.slurm`. Add a pilot wrapper with explicit fresh and resume modes and an explicit config, account, walltime, and image. Retain the existing resume-only invocation for the historical run. Accept a caller-supplied target and checkpoint path. Keep the old 211-trace job names, step counts, and output paths out of the new entry point.
- [ ] Build an explicit package manifest for the code actually run, resolved JSON config, immutable export and image paths, and pinned model/processor and native CUA inputs. Include the baseline checkpoint hash manifest explicitly, since the current Slurm wrapper reads it from a Git-ignored archive. Record the container image identity and package versions. Keep credentials, unrelated artifacts, caches, and previous logs out of the bundle. Verify the staged bytes on the destination before training.
- [ ] Validate from a relocated staging root using the worker's intended working directory. Run the existing `train_sft.py --check-processor` and accepted-input checks against the staged config. Keep the original and staged `resume_identity` equal when only paths, IDs, execution limits, and segment targets change. Record the fully resolved config hash independently. Fail before executing on missing or mismatched inputs, a stale checkpoint, an existing output directory, or missing reservation.
- [ ] Exercise both shell paths with stubbed provider subprocesses. Run `bash -n` for the old and new wrappers. Verify the fresh path omits `--resume-from`, the resume path verifies full checkpoint state and checksum, and both modes invoke the same staged trainer. An intentional warmup or batch-policy change gets a new recipe hash and a fresh adapter.

**Done when** the exact worker bundle is locally verifiable, the existing entry points still work, and the new wrapper needs only a confirmed experiment configuration and an authorized allocation to submit.

### 4. Verify parity and hand off

- [ ] Repeat the baseline test suite and export audit. Compare data, processor, renderer, and recipe identities and the seed-42 trajectory order. Confirm 50 distinct trajectories and update sizes `8, 8, 8, 8, 8, 8, 2`. Reuse the existing sequential/batched gradient and sampler tests. The existing sampler test checks skipping batches, so verify actual checkpoint restoration in the segment run. A small CPU Trainer canary is appropriate if changes touch the actual training or restore path.
- [ ] Check the old and staged paths against the same evaluation fixture. Compare task IDs, per-attempt status and scores, and aggregate results. Expect a config snapshot hash to change on relocation. Require byte-identical frozen inputs, exact CPU comparisons where deterministic, and numeric tolerances for cross-device runs. Use checkpoint hashes for identity and integrity.
- [ ] Before training submission, confirm that the matching ten-task evaluation can be staged. Freeze its task and protocol configs, verify that the runner and merge inputs are available, and record the evaluation budget separately.
- [ ] Apply the [pilot handoff](2026-11-21-scalecua50-reasoning-pilot-handoff.md) for launch, resume, evaluation, and closeout. Treat actual GPU memory, timing, and continuation as pilot results. A local wrapper check cannot establish them.

**Stop point for the cleanup** — README/workflow cleanup, a verified bundle and launch path, and baseline parity. Changes to the learning objective, data selection, batching, or evaluation protocol belong in the experiment recipe or a separately reviewed change.

## After the pilot

1. **Consolidate the entry points.** If the pilot reveals duplicated setup, add a thin `python -m g1` dispatcher over the verified data, train, and eval commands. Let the subcommand choose the stage and validate the existing stage config. Keep historical commands as wrappers. Keep cluster submission in provider-specific launchers until a second workflow needs the same operations.
2. **Extract concrete boundaries.** Split out model loading/serving once a second supported model requires it. Separate harness action semantics from evaluator orchestration where the two OSWorld paths already differ. Share evaluation protocols and aggregators by benchmark contract so the same evaluator can compare base, SFT, and RL checkpoints. Keep trainer logic independent of cloud SDKs.
3. **Make later methods drive their interfaces.** For async GRPO, first specify rollout identity, policy version and staleness, verifier outcomes, and resume semantics. For MOPD, first specify the objective and the required training records. Start each with a vertical slice, then extract shared code with two real callers. Avoid replicating the stage tree for every method.
4. **Migrate physical paths only when a caller benefits.** Inventory local commands, Modal copy lists, Slurm paths, GCP packaging, and historical evidence links. Move one slice at a time with compatibility and parity checks. Give any artifact migration a verified source/destination inventory and a recoverable cutover.

Package renaming, config inheritance, a general artifact store, G0 archival, moving local weights and upstream checkouts, and expanding provider support can be decided independently after the pilot. Their requirements do not determine how this SFT run is packaged.
