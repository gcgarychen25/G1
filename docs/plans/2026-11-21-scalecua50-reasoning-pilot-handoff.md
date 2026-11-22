# G1 50-trace reasoning LoRA pilot handoff

**Status** — Inputs frozen and CPU-audited. The [repository cleanup](2026-11-21-repo-modularization.md) added the staging and fresh/resume paths below. Confirm the warmup choice and allocation before launch. GPU submission is pending.

**Goal** — Estimate the change in held-out Lite.OSWorld performance from the pinned base to the step-7 adapter after one pass over 50 reasoning-inclusive GPT-5.5 demonstrations. This comparison measures the effect of the full SFT recipe. Isolating reasoning supervision would require a matched action-only run on the same selection. The separate Chrome experiment measured same-task learnability.

**Workspace** — `/path/to/G1`. Paths below are relative to this root. Include the current reasoning and batching changes in the staged source snapshot. Large files under `artifacts/` are local and Git-ignored.

## 1. Freeze the experiment recipe

| Setting | Pilot |
|---|---|
| Training data | `artifacts/scalecua50-five-domain-reasoning/`. 12 Calc, 10 Chrome, 10 GIMP, 10 Ubuntu desktop, 8 VLC. 50 trajectories from 36 source families, 348 turns, 298 reasoning turns. |
| Immutable inputs | Use `train.jsonl`, `train.jsonl.manifest.json`, `selected-trajectories.json`, and their referenced screenshots. Export SHA-256 `04b219c7a3e21ea286de4ad768fbf255db2b649dd97bd82c099c09ccc21f0469`. `audit.json` passed all 348 turns. |
| Student and renderer | Fresh adapter on Qwen/Qwen3.5-4B revision `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`. CUA-Lite revision `2af69268c0573f4c12aac391cc03125e6d5c7974`. |
| Compute | One shared Perlmutter A100, BF16. Request `--constraint=gpu` so either memory size is eligible. Check `YOUR_NERSC_ALT_GPU_ACCOUNT` first and use `YOUR_NERSC_GPU_ACCOUNT` if the preferred allocation remains unavailable. |
| Batching | Seed 42, length-aware grouping, two trajectories per microbatch, four accumulation rounds, eight trajectories per full update. One epoch gives seven updates, with two trajectories in update 7. |
| Objective | Mean over trajectories of the mean CE over each trajectory's supervised assistant tokens. Keep native screenshot/history inputs, reasoning, tool calls, and Qwen EOS supervision. |
| Optimizer and adapter | AdamW β₁ 0.9, β₂ 0.95, weight decay 0.1. LoRA rank 32, alpha 64, dropout 0, existing text projection targets, frozen base and vision weights. |
| LR schedule | Cosine from `1e-4` toward `2e-5` across the full seven-update schedule. On the pinned Transformers 5.3.0 scheduler, the saved `warmup_ratio: 0.1` rounds to one warmup step and applies LR zero on update 1. Recommend `warmup_ratio: 0.0` so update 1 uses the initial `1e-4`. Record the confirmed choice, the seven applied learning rates, and the recipe hash before launching. Use that recipe in every segment. |

The starting recipe is `artifacts/scalecua50-five-domain-reasoning/training-config.json`. The `scalecua50-curated-reasoning` directory is the previous nine-domain selection. Preserve the source recipe and write separate resolved configs for the actual jobs. The verified sidecar SHA-256 is `a7fbb7f9497d409c26b5f3c6e98c6f2f30797a0a1b8ed6bee8e8d0a25d226a22` and the selection SHA-256 is `bb4be32bee70c6d157dd09ab75ecf7414b2fb6dfa7ae39f499819966f097098d`.

## 2. Reuse the existing execution paths

| Path | What it does and what to preserve |
|---|---|
| `scripts/prepare_scalecua.py`, `g1/data/scalecua.py`, `g1/data/native.py` | Fixed-selection export and native Qwen rendering. Preserve role boundaries, source IDs and hashes, original tool schemas, screenshot ordering, separate prompt/response tokenization, and whole-trajectory rejection on overflow. |
| `scripts/audit_sft_chain.py`, `g1/training/data.py` | Check the frozen dataset and build batches. Preserve prompt/pad labels of `-100`, response token IDs, the supervised stop token, and image tensor/grid alignment through padding. |
| `g1/training/trajectory.py` | Groups complete trajectories, sorts microbatches by turn count then longest turn, shuffles groups from the epoch seed, and computes the weighted loss. Preserve actual trajectory normalization for the short final group. |
| `scripts/train_sft.py`, `g1/training/config.py`, `g1/training/runner.py` | Preflight and execution entry point, input and resume identities, checkpoint save/reload, budget reservation, and progress logging. Keep existing invocations working during the migration. |
| `g1/training/acceptance.py` | Adapter/reload and native action diagnostics. If running offline generation, explicitly pass the tokenizer EOS `<|im_end|>` (ID `248046`). An action message can end at EOS and still request a tool execution. |
| `scripts/nersc/manifest_pilot.py`, `scripts/nersc/train-manifest-pilot.slurm` | Stages and verifies the pilot bundle and runs fresh or resumed segments. Reuses the existing `Containerfile`, per-segment config preparer, and trainer. The historical resume-only `train-pilot.slurm` still supports the 211-trace run. |
| `scripts/nersc/{submit-continuation,finish-epoch}.sh` | Historical orchestration references. Some paths and counts are specific to the old 211-trace run. Use the new manifest and seven-update targets in the pilot launcher. |

## 3. Smoke-test evidence

| Run | How it ran | Outcome and evidence |
|---|---|---|
| NERSC `61758435`, microbatch 4 | `artifacts/scalecua-microbatch4-smoke/{run.slurm,setup.py,training-config.json}`. One A100 40 GB, five accumulation rounds over a requested 20-trajectory update. | Backward OOM before optimizer update 1. Peak sampled device memory 40,369 MiB. See `gpu-metrics.csv` and `slurm-61758435.log` in that directory. |
| NERSC `61759695`, microbatch 2 | `artifacts/scalecua-microbatch2-memory/{run.slurm,setup.py,training-config.json}`. One A100 40 GB, two 19-turn traces, one accumulation round, zero warmup. | Completed forward, backward, the first AdamW update, and checkpoint reload in 34m 31s. Measured 87.3 input tokens/sec and 38.94 GiB peak sampled device use. Local `gpu-metrics.csv`, `gpu-utilization.png`, and `runs/reasoning-microbatch2-memory/microbatches.jsonl` retain the measurements. The remote run is under `$PSCRATCH/g1-scalecua211/reasoning-microbatch2-memory/`. |
| NERSC `61711418`, reasoning resume | Remote `$PSCRATCH/g1-scalecua211/reasoning-smoke-20261120/`. Fresh step 1, then restore its full checkpoint for step 2. | Both steps passed. Generation rerun `61715686` confirmed explicit Qwen EOS on all four prompts. That smoke used the earlier single-trajectory microbatch path. |
| NERSC `61750853`, Chrome overfit | `artifacts/chrome-single-trace-overfit/{train-chrome.slurm,stage.py,training-config.json}`. One A100 40 GB, 12 replays of a single trace. | The live adapter scored 1.0 where the base scored 0.0. See `artifacts/chrome-single-trace-overfit/live-eval/{run.json,adapter-provenance.json,results/per-task.csv,results.tar.gz}` for training and rollout evidence. |

The two-trajectory smoke verified the first update on one long pair. The pilot still needs a second backward pass with AdamW state resident and timing from its own length-grouped data.

## 4. Stage and verify the worker package

1. **Recheck the data contract.** Run the existing audit on the frozen dataset. Expect `PASS` on 348 samples and zero truncation.

   ```bash
   pilot=artifacts/scalecua50-five-domain-reasoning
   audit_dir=$(mktemp -d)
   .venv/bin/python scripts/audit_sft_chain.py \
     --export "$pilot/train.jsonl" --export-metadata "$pilot/train.jsonl.manifest.json" \
     --expect-one-image --samples 348 --output "$audit_dir/audit.json"
   ```

2. **Recheck batching, identity, and CLI compatibility.** Run the pinned local tests before and after cleanup.

   ```bash
   .venv/bin/python -m pytest -q tests/training/test_data.py tests/training/test_trajectory.py \
     tests/training/test_acceptance.py tests/training/test_pilot.py
   bash -n scripts/nersc/train-pilot.slurm
   bash -n scripts/nersc/train-manifest-pilot.slurm
   ```

   Verify exact coverage of 50 trajectories per epoch, the short final group, sequential/batched gradient equivalence, and deterministic sampler order after skipping completed batches.

3. **Stage from the repository root.** Choose a new destination. Supply `--warmup-ratio 0.0` only after choosing zero warmup. Omitting the flag snapshots the source recipe's warmup.

   ```bash
   pilot=artifacts/scalecua50-five-domain-reasoning
   bundle=artifacts/scalecua50-perlmutter-pilot
   .venv/bin/python scripts/nersc/manifest_pilot.py stage "$pilot/training-config.json" "$bundle" \
     --eval-archive artifacts/osworld-baseline-modal/heldout10 \
     --merge-reference artifacts/chrome-single-trace-overfit/live-eval/merge.py
   ```

   Retain the printed `bundle_sha256` independently of the transferred bundle. The bundle records the source commit, the digest of the actual shipped source, the frozen export and relative screenshots, `batch-plan.json`, and the ten-task evaluation snapshot with thinking enabled. Transfer the bundle to a new Perlmutter directory. The model and pinned CUA checkout stay in their existing scratch directories and are mounted read-only by Slurm.

4. **Prepare a segment from the transferred bundle.** Set `bundle_sha` to the source digest, `authorization_ref` to the approved allocation record, and `stage_dir` to the absolute path of the transferred bundle. Use the Python 3.12 environment on Perlmutter or the compatible container. The prep command reserves the segment in its local ledger and prints the relative config path and its SHA-256.

   ```bash
   cd "$stage_dir"
   python scripts/nersc/manifest_pilot.py prepare "$bundle_sha" step2 \
     --target 2 --seconds 6600 --reservation-note "$authorization_ref"
   ```

   A local staging check can use links to the pinned model and CUA checkout at `Qwen3.5-4B` and `.upstream/cua-lite` inside a staging copy. Run `python scripts/nersc/manifest_pilot.py check "$bundle_sha" segments/step2/config.json "$config_sha" fresh` with the printed `config_sha256`. Then run the staged `scripts/train_sft.py --check-processor` on the same config. The wrapper repeats the bundle and config hashes, base-model hashes, native checkout revision, reservation, and processor checks in the allocated job before training.

## 5. Train and resume within six GPU-hours

1. Start fresh and request a stop at cumulative update **2**. Keep `max_steps: -1`, one epoch, and the approved recipe for the full seven-update scheduler horizon. Schedule separate wall time for staging, startup, and checkpoint writes. The callback checks its time limit during training. Set its deadline with enough margin to finish and export a checkpoint before the Slurm limit.
2. Check step 2 before submitting the next segment. Require successful run status, finite loss and gradients, a changed adapter that reloads exactly, and matching frozen-base hashes. Compare the eight completed microbatches and their turn/token counts with the expected prefix of 16 trajectories. Check device headroom after AdamW state is first allocated. Save at every update and verify the checkpoint directory digest, `optimizer.pt`, `scheduler.pt`, `trainer_state.json`, RNG state, adapter weights, and `g1-resume.json`. If interrupted, validate the latest complete checkpoint and reconcile elapsed time before retrying. A partial adapter is insufficient for resume.
3. Use **2 → 4 → 7** as the initial segment targets, with up to two hours per segment. Refit the remaining estimates using actual segment throughput and the expected work by update. At the measured smoke rate of 87.3 input tokens/sec, the exact frozen sampler order projects about **72, 88, and 97 minutes** of token work in the three segments, before startup and checkpoint overhead. The last segment has the least wall-time margin. Adjust the segment boundaries if needed while keeping seven total updates, the confirmed scheduler, and the cumulative six GPU-hour ceiling including failed attempts and restarts. If 40 GB runs out of memory, use a verified checkpoint or restart the same recipe on 80 GB only if the remaining allowance fits. A changed batch policy, warmup, or export requires a new lineage.
4. Record the resolved configs, parent checkpoint hashes, actual GPU model and memory, five-second utilization, `training.jsonl`, `microbatches.jsonl`, Slurm logs, and allocation usage. Reconcile cumulative counts **16 → 32 → 50** at the planned boundaries and 348 turns across the completed epoch. Verify the applied learning rates continue across each restart. Export and rehash the complete step-7 checkpoint and its accepted adapter before evaluation.

From the transferred bundle, set `account` to the confirmed allocation, `image_id` to the local Podman image ID from `podman-hpc image inspect --format '{{.Id}}'`, and `model_dir` and `cua_dir` to the existing host directories. Start the first segment with:

```bash
sbatch --parsable --account "$account" --time 02:00:00 \
  --output "$stage_dir/segments/step2/slurm-%j.log" \
  scripts/nersc/train-manifest-pilot.slurm "$stage_dir" "$bundle_sha" \
  segments/step2/config.json "$config_sha" "$image_id" "$model_dir" "$cua_dir" fresh
```

Prepare each subsequent segment with a new ID, target, and adjusted time limit. Pass its own config path and SHA-256 to the same wrapper and use `resume "$checkpoint" "$checkpoint_sha"` in place of `fresh`. Use the bundle-relative parent checkpoint path (for example `segments/step2/results/step2/checkpoints/checkpoint-2`) and the digest from `segments/step2/results/step2/checkpoint-2.sha256`. Worker preflight, image identity, package versions, and GPU metrics are retained under each segment's `worker/` directory.

## 6. Compare the preselected step 7 with the base

- **Primary benchmark** — Use the ten exact tasks in `artifacts/osworld-baseline-modal/heldout10/configs/osworld-heldout-10.json`. Exact training task IDs and recorded source parent IDs each have zero intersection with these benchmark IDs. Freeze the task manifest and the evaluation settings before seeing either model's results. Rerun the base with thinking enabled because the archived ten-task base used thinking off. Use the same task resets, seeds/repeats, serving stack and dtype, reasoning parser, decoding limits, history, and action caps for both arms. Record the base, adapter, and merged checkpoint identities.
- **Execution and evidence** — Use the staged `evaluation/` snapshot of the pinned Lite.OSWorld harness and the thinking-enabled protocol. The Chrome run's merge reference needs the actual step-7 adapter and its merged-file hashes for the adapter arm. Verify the task catalog and a matched reset/inference fixture before launching the full comparison. Record per-task paired verifier scores, task-macro reward, valid/attempted counts, and traces. Log infrastructure failures separately from agent failures. Keep Tetris in the frozen aggregate, check its verifier on an untouched reset, and report the sensitivity with that task removed. Verify worker teardown, reconcile evaluation costs separately from NERSC, and link the evidence in `docs/G1_RUN_LOG.md`.
- **Secondary diagnostic** — `configs/eval/lite-scalecua-overfit-five.json` has zero exact task-ID overlap, but Calc, Chrome, GIMP, and VLC each share a recorded parent family with the pilot. Report it separately as near-transfer evidence if run. The ten-task result is a pilot estimate, and `manifest_pilot` does not satisfy the current General SFT LR gate in `g1/training/pilot.py`.
