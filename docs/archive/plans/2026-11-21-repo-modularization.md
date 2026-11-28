# G1 repository modularization plan

**Status** — Pre-pilot cleanup implemented and locally verified, 2026-11-21. Perlmutter execution and paid evaluation are pending.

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

- [x] Commit the working SFT source, configs, and tests as `e84e381824f66832a30b494019f2e2ddbe7c6278`.
- [x] Run the baseline suite with native tests enabled. It passed 229 tests with one source-shard test skipped. The supplied shard was included in the post-cleanup rerun.
- [x] Recheck the frozen export, including its selection and sidecar hashes. The staged `batch-plan.json` records the full seed-42 order.
- [x] Confirm baseline training preflight accepts the data, dependencies, and processor on a CPU host. The CUDA check remains blocked there.

**Done when** the exact lines of code, inputs, and tests used as the baseline can be recovered. Record the proposed warmup change separately from the checkout and workspace cleanup.

**Post-cleanup checks** — 236 tests passed, including native source-shard coverage and the Slurm and worker dispatch tests. A relocated bundle passed the input, model-weight, and source checks and the 348-sample audit. Its evaluation snapshot reproduced the archived fixture's per-task scores and aggregate.

### 2. Make the active workflow discoverable

- [x] Lead the README with the [SFT protocol](../G1_SFT_PROTOCOL.md), the [pilot handoff](2026-11-21-scalecua50-reasoning-pilot-handoff.md), and the [run log](../G1_RUN_LOG.md). Show the CPU preflight and group G0 commands under compatibility.
- [x] Document the entry points for data, training, the Slurm wrapper, and the ten-task Lite.OSWorld comparison.
- [x] Use a unique ignored `artifacts/` directory for the local staging bundle. The worker records each run's configs, hashes, logs, and checkpoint proof in its own segment directory.

**Done when** a reader can find preparation, training, and evaluation from the README, and historical commands still resolve with the original paths.

### 3. Package and preflight the pilot through the existing runner

- [x] Add `scripts/nersc/manifest_pilot.py` and `scripts/nersc/train-manifest-pilot.slurm` for explicit fresh and resume modes. Reuse the image recipe, per-segment config preparer, and existing trainer.
- [x] Build a hash manifest for the source, config, export and screenshots, batch order, and evaluation snapshot. The worker verifies the model-file hashes and native CUA pin, and logs the container image ID and package versions.
- [x] Validate from a relocated staging root using the worker's intended working directory. The original and staged `resume_identity` match for relocation. The resolved config has its own hash.
- [x] Exercise both shell and trainer paths with stubs and run `bash -n` for the old and new wrappers. Verify that a resume requires the complete checkpoint and its digest.

**Done when** the exact worker bundle is locally verifiable, the existing entry points still work, and the new wrapper needs only a confirmed experiment configuration and an authorized allocation to submit.

### 4. Verify parity and hand off

- [x] Repeat the baseline test suite and export audit. Confirm 50 distinct trajectories and update sizes `8, 8, 8, 8, 8, 8, 2`.
- [x] Compare the old and staged evaluation runner against the same archived ten-task fixture. Per-task results and aggregate match.
- [ ] Before training submission, confirm that the matching ten-task evaluation can be staged. Freeze its task and protocol configs, verify that the runner and merge inputs are available, and record the evaluation budget separately.
- [ ] Apply the [pilot handoff](2026-11-21-scalecua50-reasoning-pilot-handoff.md) for launch, resume, evaluation, and closeout. Treat actual GPU memory, timing, and continuation as pilot results. A local wrapper check cannot establish them.

**Stop point for the cleanup** — README/workflow cleanup, a verified bundle and launch path, and baseline parity. Changes to the learning objective, data selection, batching, or evaluation protocol belong in the experiment recipe or a separately reviewed change.

## After the pilot

The [target layout](../repository-layout.md#target-post-training-layout) is visible in the repo through directory READMEs. They assign ownership for new dataset sources, rollout collection, and each training method. Move the active SFT modules when import and bundle parity can be checked together.

1. **Consolidate the entry points.** If the pilot reveals duplicated setup, add a thin `python -m g1` dispatcher over the verified data, train, and eval commands. Let the subcommand choose the stage and validate the existing stage config. Keep historical commands as wrappers. Keep cluster submission in provider-specific launchers until a second workflow needs the same operations.
2. **Extract concrete boundaries.** Split out model loading/serving once a second supported model requires it. Separate harness action semantics from evaluator orchestration where the two OSWorld paths already differ. Share evaluation protocols and aggregators by benchmark contract so the same evaluator can compare base, SFT, and RL checkpoints. Keep trainer logic independent of cloud SDKs.
3. **Make later methods drive their interfaces.** For async GRPO, first specify rollout identity, policy version and staleness, verifier outcomes, and resume semantics. For MOPD, first specify the objective and the required training records. Start each with a vertical slice, then extract shared code with two real callers. Avoid replicating the stage tree for every method.
4. **Migrate physical paths only when a caller benefits.** Inventory local commands, Modal copy lists, Slurm paths, GCP packaging, and historical evidence links. Move one slice at a time with compatibility and parity checks. Give any artifact migration a verified source/destination inventory and a recoverable cutover.

Package renaming, config inheritance, a general artifact store, G0 archival, moving local weights and upstream checkouts, and expanding provider support can be decided independently after the pilot. Their requirements do not determine how this SFT run is packaged.
