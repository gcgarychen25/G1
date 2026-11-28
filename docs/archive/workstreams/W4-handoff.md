# W4 handoff — G0 training code

Status: PARTIAL. Portable SFT implementation is present; real 4B CUDA optimization/reload and held-out evaluation have not run.

Owned paths: `g1/training/`, `scripts/train_sft.py`, `configs/sft/`, `tests/training/`, `docs/training.md`.

Upstream versions and backend rationale: see `docs/training.md`. The shared dependency extras and `uv.lock` were integrated by W7/root.

Commands actually run:

- `.venv/bin/python -m pytest -q`: 103 tests passed at the initial integrated checkpoint; the final aggregate is recorded in `reports/implementation.md`.
- `.venv/bin/python -c 'from transformers import AutoProcessor; p=AutoProcessor.from_pretrained("Qwen3.5-4B",local_files_only=True,trust_remote_code=False); print(type(p).__name__)'`: exit 0, `Qwen3VLProcessor`.
- Actual imports of `AutoModelForImageTextToText`, `Trainer`, `TrainingArguments`, PEFT save/load helpers: exit 0. `TrainerCallback.on_pre_optimizer_step` exists in the pinned version.

Checks cover supervised-label boundaries, truncation rejection, empty/duplicate data, altered image hashes, config validation, absent paid reservation, and portable resume identity. The native W3 integration test also connects real rendering to W4's collator when enabled; see the final verification report for execution status.

Costs: no paid compute/API calls. Public package downloads and local checks only. No training run IDs or checkpoints exist.

Acceptance still outstanding: real optimizer update on the pinned 4B model, finite nonzero gradients, changed adapter weights, reload equality, accepted audited demonstrations, CUDA host, runtime adapter serving check, G0 acceptance and bounded authorization. PASS is deliberately not asserted from fixtures.

Next executable step: `python scripts/train_sft.py --config configs/sft/g0.json` for a fail-closed prerequisite report; then prepare accepted W3 data and the bounded cloud compatibility batch.

## Revised-spec handoff — November 2, 2026

The November1 specification supersedes the historical G0 prerequisite above. `mode=real_cua_sft` consumes W2's hash-bound, native GPT5.5 Lite.ScaleCUA export directly. Legacy compatibility/S0 modes remain available. No 4B CUDA update, adapter checkpoint or task success is claimed.

Implemented in `g1/training/trajectory.py`, `acceptance.py`, `pilot.py`, existing config/data/runner, and `configs/sft/real_cua_{smoke,overfit,pilot,general}.json`:

- One dataset item is a complete trajectory. Each turn is processed and backpropagated separately; graphs are not retained across turns. Gradients implement a mean over trajectories of each trajectory's assistant-token mean. Accelerator's fixed accumulation divisor is compensated explicitly; final partial groups normalize by their actual trajectory count. Paper loss weighting is unresolved and recorded as `NOT_VERIFIED`.
- General configuration uses5000 trajectories,2epochs, global32. Keeping every trajectory yields157 updates per epoch,314 total; this deliberately records the difference from the public checkpoint's312 updates. Smoke uses1trajectory/1update and zero warmup, since a single warmup step would leave the adapter unchanged. Overfit20/10epochs and pilot100/1epoch are proposed diagnostics, not measured choices.
- r32/alpha64 covers every text full-attention q/k/v/o projection, DeltaNet in_proj_qkv/z/a/b/out_proj and MLP gate/up/down projection. The runtime asserts per-layer coverage, records exact module names and parameter counts, requires only LoRA parameters trainable, and compares exact SHA256 digests of all frozen base tensors before/after optimization. Vision remains frozen.
- Revised exports use native `prompt_tokens + response_tokens`, matching CUA-Lite's segmenter. The collator independently re-encodes/decodes the stored response token IDs, extends input/attention/multimodal type tensors, and masks the prompt. This preserves the actual released trajectory's terminal empty-reasoning turn, where joined-string retokenization merges newlines and fails prefix alignment. Legacy strict prefix behavior remains unchanged.
- Smoke acceptance requires finite loss/nonzero finite gradients, changed adapter weights, frozen-base equality, exact saved/reloaded adapter tensor equality, and greedy generation from the reloaded adapter that passes the native XML/action-schema parser. Generated text and parse result are retained; parsing is not environment execution or task success.
- Actual consumed input/assistant tokens, images, turns and trajectories are counted after successful backward calls. `run.json` additionally records whole-invocation wall time and optimizer steps; compatibility evidence records training wall time, GPU hours and peak allocated VRAM. Provider billing remains explicitly unknown until reconciled. Single visible CUDA device/single process is the implemented scope.
- General SFT requires a real LR decision before launch and in preflight. The proposed1e-4 value is not selected. `lr_decision_path` points to JSON with `accepted`, `selected_learning_rate`, `selected_run_path/hash`, and `heldout_report_path/hash`. The selected run must be a successful real pilot/overfit with matching base, LoRA recipe and render protocol. Its config/export/compatibility snapshots are checked. Held-out evidence must contain `status=PASS`, `execution_mode=real`, finite `loss`, distinct `trajectory_ids`, matching `renderer_config_hash`, `model_revision`, and selected `checkpoint_hash`. This gate consumes actual diagnostic evidence; no held-out losses have been produced locally.

Verified commands and evidence:

- `.venv/bin/python -m pytest tests/training -q` —50passed in10.69seconds. This includes real Accelerate GA1/3 and partial-group2 gradients against a direct reference, actual HFTrainer twoepochs/5trajectories GA3 producing4updates and consuming10trajectories, frozen-weight/coverage failure tests, LR-decision failures, actual native XML parse tests, and actual local Qwen processor terminal-boundary tests.
- W7 independently ran all3steps of a real released trajectory through this collator, including its7-token terminal target; every label matched the native prompt-mask/response boundary. W7 owns the source evidence and data test report.
- `.venv/bin/python scripts/train_sft.py --help` and compile checks passed. CUDA/4B forward-backward, adapter save/reload/generation and real General/pilot training remain `NOT_VERIFIED`.

Next command after W2's accepted export exists is `.venv/bin/python scripts/train_sft.py --config configs/sft/real_cua_smoke.json --check-processor --report results/real-cua-training-preflight-20261102.json`. Execution additionally requires an available BF16 CUDA host, a bounded W4 budget reservation, local pinned model assets/native CUA checkout and an immutable new output run ID. No paid jobs were launched.

Final local preflight: the smoke config now binds `artifacts/real-cua-smoke-v2`, preserving the earlier rejected export diagnostics. `results/real-cua-training-preflight-20261102-v2.json` records accepted real export and dependencies PASS; both selected trajectory steps passed the actual processor/collator (6723 total input tokens,147 supervised tokens,2 images). CUDA alone failed; training_executed=false. The final focused suite rerun passed50tests in30.17seconds. No subsequent trainer code changes occurred before moving to the separate cloud-CLI investigation.
