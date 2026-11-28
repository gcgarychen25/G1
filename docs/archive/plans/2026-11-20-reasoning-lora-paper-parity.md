# Reasoning-inclusive LoRA SFT repair plan

**Status:** proposed; revised 2026-11-20 after code review; gate/scorer/audit code implemented; no data, training, or evaluation jobs executed<br>
**Date:** 2026-11-20<br>
**Scope:** repair the action-only SFT export, then run a reasoning-supervision LoRA repair against the CUA-Lite Qwen3.5-4B full-SFT recipe. The first run keeps the existing trajectory-balanced loss; strict output-token-loss parity is a separate ablation.

**Pinned inputs**

- Student: `Qwen/Qwen3.5-4B` at `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`
- Data: `cua-lite/Lite.ScaleCUA` at `40c2acc496df283f175929313686255b2baa6869`,
  `desktop/use/train/desktop.use.train.gpt5_5/*`
- Native renderer: CUA-Lite at `2af69268c0573f4c12aac391cc03125e6d5c7974`
- Paper: CUA-Lite, arXiv `2610.26071v1`, §4.1 and Appendix G

---

## 1. Executive summary

The current 211-trajectory SFT export trains the model to produce **no reasoning**. This is not a bug in the loss masking code. It is caused by a hard-coded renderer override in the pilot packaging script:

```python
# artifacts/scalecua211-modal/prepare.py:13
source_config['renderer_config'] = 'configs/data/renderer.paper-action-only.json'
```

The source data contains teacher reasoning. The manifest records
`source_reasoning_turns: 1208`; the export records
`rendered_reasoning_turns: 0`, `protocol.reasoning_supervision: "omit"`, and
`protocol.student_thinking_mode: false`.

The repair is therefore:

1. Export with `configs/data/renderer.paper-reasoning.json`
   (`teacher_reasoning: include`, `student_thinking: true`,
   `enable_thinking: true`).
2. Train with the paper's Qwen3.5-4B settings as far as the current trainer
   supports them: 5,000 successful GPT-5.5 trajectories, 2 epochs, global
   batch 32 trajectories, Adam β1=0.9/β2=0.95/weight decay=0.1, LR 5e-6,
   10% linear warmup, cosine decay to 1e-6, one latest screenshot, and full
   text history within the native 100-turn boundary. The current trainer keeps
   its trajectory-balanced loss; the paper's output-token averaging is a
   separately recorded mismatch and a later ablation, not part of this first
   repair run.
3. Replace full-parameter SFT with the existing LoRA recipe (r=32, α=64,
   dropout 0, all text-backbone projections; vision frozen).
4. Merge each adapter into a full checkpoint, serve it, and evaluate with
   reasoning **enabled**, three temperature-0 runs, on the paper's 332-task
   Lite.OSWorld inventory or an explicitly qualified 328-task alternative.

The 211-trajectory run is useful only as a format/plumbing diagnostic. It is
not a paper-parity training run and cannot establish a capability gain. The
first 5K run is a reasoning-supervision repair with a known loss-weighting
mismatch; "paper parity" is reserved for the separate token-level loss
ablation.

---

## 2. Current state and root cause

### 2.1 What is exported today

From `artifacts/scalecua211-modal/nersc-stage/native/train.jsonl.manifest.json`. Reasoning, thinking, and renderer fields are nested under `protocol`; the counts are top-level:

| Field | Current value |
|---|---|
| `protocol.reasoning_supervision` | `omit` |
| `protocol.student_thinking_mode` | `false` |
| `protocol.renderer_config` | action-only config object |
| `protocol.renderer_config_hash` | canonical-JSON hash, not file SHA256 |
| `source_reasoning_turns` | `1208` |
| `rendered_reasoning_turns` | `0` |
| `trajectory_count` | `211` |
| `sample_count` | `1419` |
| `supervised_tokens` | `88814` |

Every one of the 211 trajectories has at least one source reasoning turn
(min 1, max 21 per trajectory). The data is not the limiting factor.

### 2.2 Why the model never sees reasoning

- `artifacts/scalecua211-modal/prepare.py` loads
  `configs/data/scalecua.smoke-two.json`, which already points at the reasoning
  renderer, then overwrites `renderer_config` with the action-only renderer.
- `g1/data/native.py` honors `student_thinking: false` and
  `teacher_reasoning: "omit"`. The upstream Qwen SFT tokenizer explicitly
  strips `reasoning_content` from every message when thinking is disabled
  (`.upstream/cua-lite/lite/train/export/sft_tokenize.py`), so the teacher text
  never reaches the supervised response.
- `g1/training/data.py` masks only the prompt and supervises **all** response
  tokens. It would train reasoning tokens if they were present in `response`.
  The collator is not the bug.

### 2.3 Why this matters

The CUA-Lite paper reports desktop SFT results of **44.8% with reasoning** vs
**37.2% without reasoning** for Qwen3.5-4B, a 7.6-point gap. The paper's
reasoning-inclusive recipe is the primary reference; the public
`...-gpt5_5-epoch2-public` checkpoint card describes an action-only variant and
is not the paper's reasoning-inclusive result.

---

## 3. Target recipe: paper vs current vs planned

| Knob | Paper, Qwen3.5-4B full FT | Current 211 pilot | Planned LoRA run |
|---|---|---|---|
| Training data | 5,000 successful GPT-5.5 Lite.Samples from Lite.ScaleCUA | 211 | 5,000 |
| Selection | Reward > 0.5 (exact source-exclusion policy unverified) | Fixed 211 manifest from 62 shards | `--stage general` over all 745 shards, seed 42; code rejects `exclude_reason` rows |
| Teacher reasoning | Included | Omitted | Included |
| Student thinking | Enabled | Disabled | Enabled |
| Epochs | 2 | 1 | 2 |
| Global batch | 32 rollouts | 8 trajectories | 32 trajectories |
| Microbatch | Not stated | 1 | 1 |
| Gradient accumulation | Not stated | 8 | 32 |
| Optimizer | Adam, β1=0.9, β2=0.95, weight decay=0.1 | AdamW (`adamw_torch`), same betas/weight decay | AdamW (`adamw_torch`); paper says Adam, upstream implementation unverified |
| Learning rate | 5e-6 | 1e-4 | 5e-6 primary; LR-pilot override only if recorded |
| Schedule | Linear warmup 10%, cosine decay to 1e-6 | Warmup 10%, cosine floor 2e-5 | Warmup 10%, cosine floor 1e-6 (`min_lr_ratio: 0.2`) |
| Loss | Mean over model output tokens | Mean of per-trajectory assistant-token means | Keep current for the first repair; **not strict paper parity**; optional token-level parity run |
| Screenshots | One latest, source 1920×1080 | Same; native processed 1920×1088 | Same; native processed 1920×1088 |
| Text history | Full | Full, capped at native `history_n=100` | Full, capped at native `history_n=100`; >100 turns rejected |
| Max sequence | Not stated | 32,768 | 32,768 (G1 resource constraint; reject, never truncate) |
| Precision | BF16 | BF16 | BF16 |
| Hardware | 8×A100 (verify paper citation; public checkpoint card is 8×H200) | 1 GPU | 1 GPU, effective batch matched by accumulation |
| Adapter | Full-parameter | LoRA r=32, α=64, dropout 0 | LoRA r=32, α=64, dropout 0 |
| Evaluation | 332 tasks, 3× temperature 0, reasoning on | 10 tasks, 1 run, reasoning off | 332 or qualified 328, 3× temperature 0, reasoning on; merged checkpoints |

### 3.1 The intended LoRA deviation and the known loss mismatch

The intended deviation from the paper is the parameterization:

- Base weights frozen.
- Vision tower frozen.
- LoRA on all text-backbone attention and MLP projections:
  `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`,
  `down_proj`, `in_proj_a`, `in_proj_b`, `in_proj_qkv`, `in_proj_z`,
  `out_proj`.
- `r=32`, `lora_alpha=64`, `lora_dropout=0.0`, `bias="none"`.
- Effective batch, epochs, optimizer, schedule, data, renderer, and evaluation
  follow the paper as closely as the current trainer allows.

The first run is **not** loss-weighting parity: it keeps the current
trajectory-balanced objective. The paper's output-token averaging is a separate
ablation (see §6.2), so do not describe the first 5K run as strict paper parity.

### 3.2 Known mismatches that config alone cannot remove

| Mismatch | Handling |
|---|---|
| Full FT vs LoRA | Intended deviation. Keep r=32 for the first run; r=64 is a later capacity ablation, not part of parity. |
| Control design | The 211 action-only run is not a 5K capability control. Train a matched 5K action-only LoRA run, or report only an external comparison to the paper's 37.2% / 44.8% references. |
| LR 5e-6 is a full-FT LR; LoRA often needs a higher LR | Run the existing LR-pilot gate. Primary target is 5e-6. If the pilot selects a higher LR, record it as an explicit LoRA deviation. Do not silently use 1e-4. |
| Loss averaged over output tokens vs trajectory-balanced loss | The current trainer uses `mean_trajectories(mean_assistant_tokens_within_trajectory)` and marks paper loss weighting `NOT_VERIFIED`. Keep it for the first repair to isolate reasoning; add a token-level loss variant as a separate run if strict parity is required. The first run is therefore not strict loss parity. |
| Optimizer naming | G1 uses `adamw_torch`; the paper says Adam. Keep AdamW and record it as an implementation mismatch; do not claim the upstream optimizer is verified. |
| Source exclusion | `metadata_filter` rejects rows with a nonempty `others.exclude_reason`. Confirm the paper's selection policy; if it did not exclude these rows, record a selection mismatch. |
| History cap | `renderer.paper-reasoning.json` sets `history_n=100`; `NativeRenderer` rejects trajectories with more than 100 assistant turns (`trajectory_exceeds_native_full_history_window`). The paper may not cap. Record rejects; never silently truncate history. |
| Image geometry | Source screenshots are 1920×1080; native processing yields 1920×1088 after patch alignment. Record both; 1920×1088 is expected, not a source-resolution mismatch. |
| Adapter serving | `g1/runtime/preflight.py` rejects a bare PEFT adapter. Merge each adapter into a full checkpoint before SGLang evaluation; this is an operational step, not a modeling deviation. |
| 32,768 token cap | Paper does not specify a cap. Reasoning increases supervised tokens. Measure rejected trajectories; do not truncate. |
| Paper hardware vs one GPU | Confirm the paper's hardware (the public action-only card reports 8×H200, not necessarily the paper's SFT run). Effective batch is matched with gradient accumulation; hardware/throughput and distributed optimizer dynamics differ. |
| 332 vs 328 vs 10 tasks | Paper used 332. Current Lite.OSWorld catalog has 369 total / 328 scored. A non-332 inventory requires a frozen manifest plus a reviewed `comparison_mismatch_reason` and `protocol_decision_ref`. The 10-task set is diagnostic only. |

---

## 4. Prerequisites and blockers

### 4.1 Five-thousand-trajectory export requires a frozen evaluation inventory

`prepare_scalecua(..., stage="general")` refuses to run unless it receives a
frozen Lite.OSWorld inventory with:

- `benchmark: "Lite.OSWorld"`
- `status: "FROZEN"`
- `task_revision` (40- or 64-hex)
- `task_count` equal to `len(task_ids)`
- explicit `task_ids` and optional `parent_ids`
- either 332 tasks with `comparison_strict: true`, or a non-332 inventory with
  `comparison_strict: false`, `comparison_mismatch_reason`, and
  `protocol_decision_ref`

It also requires a task-family overlap policy of `reject` or
`documented_external_reference_mismatch` plus a written
`family_policy_decision`. `diagnostic_only` is rejected for General SFT.

`configs/eval/lite-osworld.paper-target.json` is a **blocked reference
template**, not a valid inventory: its `status` is
`BLOCKED_PROTOCOL_IDENTITY`, and `paper_task_ids` / `paper_task_revision` are
`null`. The runnable inventory must be a separate file, e.g.
`configs/eval/lite-osworld-332.json` or `configs/eval/lite-osworld-328.json`,
with the full `task_ids` list. Do not point `--heldout-manifest` at
`lite-osworld.paper-target.json`. The historical 332 task IDs are not in this
repository, and the current 369-task catalog does not record which 41 rows were
excluded. Both paths therefore require an explicit inventory reconstruction;
do not fabricate either from the 10-task or 20-task diagnostic sets.

`configs/eval/osworld-heldout-20.manifest.json` is a different schema: it is
`OSWorld-Verified`, has no `status`/`task_revision`/flat `task_ids`, and is
**not** a valid General-SFT inventory. The existing
`artifacts/scalecua-return-audit-5000/selection.json` is a metadata-only
5,000-candidate audit, not a converted training export; its `selected` field is
a count, not a row list, so it cannot be used as a `manifest_pilot` selection.
Use it for overlap and pool verification only.

**Decision required before the 5K export:** create/validate the 332-task
inventory, or create a 328-task inventory with the required mismatch record.
Do not relabel the 10-task or 20-task diagnostic as the paper protocol.

### 4.2 Full source pool

General selection needs all 745 GPT-5.5 training shards, a 64,189,206,240-byte
download footprint before images/export overhead. Stage them under a new root
and verify every byte against `configs/data/scalecua-source.json`.

### 4.3 Data license

Lite.ScaleCUA is labelled `other`. The source audit's provenance claim is that
GPT-5.5 was prompted to produce visible `Thought:` explanations and that these
were moved into `reasoning_content`; that claim still needs a recorded
source-terms/provenance review before the 5K run. Do not treat the `other`
label or the "visible explanation" characterization as sufficient approval.
This is a data-governance check, not a modeling question.

### 4.4 Evaluation prerequisites

Reasoning-on evaluation is a separate serving pipeline, not just a config flag:

- Create a runtime config with `agent.enable_thinking: true`,
  `agent.history_n: 100`, `agent.image_max: 1`, `agent.fold_size: 1`,
  `server.temperature: 0.0`, and `environment.screen_width/height` matching
  the 1920×1080 source.
- Merge each LoRA adapter into a full checkpoint. `g1/runtime/preflight.py`
  rejects a bare PEFT adapter (`adapter_config.json`) at serve time. Reuse the
  merge phase in `scripts/cloud/modal_scalecua211.py` or add a generic merge
  script.
- Build a runnable task manifest for the 332/328 task set. The inventory file
  is the overlap contract; it is not necessarily a task list that
  `g1.evaluation.run_evaluation` can consume.
- Record `protocol.repeat_count: 3` for three temperature-0 attempts per task.

### 4.5 SFT pipeline gates

A falling training loss is not sufficient. The reasoning run must pass the
trace → template → tokens → labels → generation chain:

| Stage | Gate |
|---|---|
| Trace | Teacher reasoning is present and source-attributed, or the run is explicitly action-only. Never synthesize CoT. |
| Template | The pinned Qwen3.5 processor/template hashes match the training manifest; prompts use the student chat template; responses end with the expected stop token; no API/teacher role leakage. |
| Tokens | `response_tokens` decode exactly to `response`; `prompt_tokens + supervised_tokens <= max_length`; report p50/p95/p99/max lengths and rejection rate. |
| Labels | Prompt tokens are `-100`; reasoning, action, and the terminal/stop token are supervised; user/tool observations are not; the attention mask still covers the full sequence; `sum(labels != -100) == supervised_tokens`. |
| Generation | A 20-trajectory reasoning overfit gate learns the samples; 8-16 prompts recover the reference action/arguments, with malformed, max-token, EOS, and reasoning rates reported separately. |

---

## 5. Implementation phases

### Phase 0 — freeze the current baseline

- [ ] Record hashes of `artifacts/scalecua211-modal/nersc-stage/native`,
      `.../nersc-stage/step9-export`, and `.../nersc-stage/step24-export`.
- [ ] Do not overwrite `artifacts/scalecua211-modal/nersc-stage/native` or any
      existing checkpoint.
- [ ] Keep the current 211 action-only run as the plumbing baseline; it is
      not a 5K capability control.
- [ ] Run the CPU-only 211 reasoning re-export and `scripts/audit_sft_chain.py`
      before any GPU run; check prompt/response boundary, labels, image
      selection, and the rejection report.
- [ ] Start the first GPU reasoning run from a fresh adapter on the pinned base;
      do not resume from the action-only adapter.
- [ ] Use the 20-trajectory gate to measure throughput and peak memory before
      budgeting the four LR candidates or the 5K run.

**Exit:** immutable baseline manifest and hashes recorded.

### Phase 1 — repair the 211-trajectory export (format diagnostic)

- [ ] Create a new driver, e.g.
      `artifacts/scalecua211-modal/prepare_reasoning.py`, copied from
      `prepare.py`, with:
      - `source_config['renderer_config'] = 'configs/data/renderer.paper-reasoning.json'`
      - output `artifacts/scalecua211-modal/native-reasoning`
      - new `run_id` / `job_id`, e.g. `scalecua211-reasoning`
      - write the new training config to `training-config-reasoning.json`, not
        the existing `training-config.json`
- [ ] Attempt the same 211 selection manifest and source rows so the only
      intended change is reasoning supervision. If reasoning pushes a
      trajectory over `max_sequence_length`, record the rejection and use the
      surviving set; do not substitute different rows.
- [ ] Run the export.
- [ ] Assert all of the following:

```text
protocol.reasoning_supervision == "include"
protocol.student_thinking_mode == true
protocol.renderer_config.teacher_reasoning == "include"
protocol.renderer_config.student_thinking == true
protocol.renderer_config_hash == hash_config(load_config("configs/data/renderer.paper-reasoning.json"))
rendered_reasoning_turns > 0
rendered_reasoning_turns is close to source_reasoning_turns (1208); report the ratio
supervised_tokens > 88814 if all 211 trajectories are accepted; otherwise report the delta and rejection list
```

`hash_config` is the canonical-JSON hash used by the export. It is **not**
`hash_file`; the file SHA256 of the same JSON is different.

- [ ] Inspect at least one non-terminal record:
      - current `response` contains the teacher reasoning inside the think block;
      - a prior assistant `reasoning_content` appears in the next `prompt`;
      - `reasoning_characters > 0`;
      - `response_tokens` decode exactly to `response`;
      - `prompt_tokens + supervised_tokens <= 32768`.
- [ ] Verify `protocol.processor_files` hashes match the pinned local
      Qwen3.5 processor files (`chat_template.jinja`, `tokenizer.json`,
      `tokenizer_config.json`, `preprocessor_config.json`).
- [ ] Verify the prompt uses the student chat template (expected
      `<|im_start|>`/`<|im_end|>` markers and `<think>` block when thinking is
      enabled) and that the response ends with the expected stop token.
- [ ] Build collator labels for a sampled record and assert:
      `labels[:prompt_tokens] == [-100] * prompt_tokens`,
      `labels[prompt_tokens:] == response_tokens`, the supervised span includes
      reasoning, action, and the terminal token, the attention mask covers the
      full sequence, and
      `sum(label != -100 for label in labels) == supervised_tokens`.
- [ ] Report the token-length distribution across the surviving trajectories
      (p50/p95/p99/max of `prompt_tokens + supervised_tokens`), the exact
      rejected IDs/reasons from `conversion-decisions.jsonl`, and the count
      rejected for length. Do not rely on one sampled record.
- [ ] Compare token counts on the rows that survive both the action-only and
      reasoning renders with `scripts/compare_export_survivors.py`; record the
      shared-survivor set and the per-trajectory token delta.
- [ ] Confirm no trajectory was rejected for `sequence_exceeds_limit_no_truncation`
      or `teacher_reasoning_requested_but_unavailable`. If a length rejection
      occurs, stop and choose one of: accept a smaller diagnostic set with the
      rejects recorded, or raise the cap only with a recorded resource decision.
      Never truncate a trajectory.
- [ ] Record `selected_trajectories`, `filtered_counts`, the per-trajectory
      reasoning/token delta, and the final export/manifest hashes.
- [ ] Run `pytest tests/data tests/training`.

**Exit:** reasoning is demonstrably present in the supervised continuation of
the surviving trajectories. This run is one epoch and is not a capability
result.

### Phase 1.5 — reasoning tiny-set overfit gate

- [ ] Export 20 reasoning-rendered trajectories with
      `scripts/prepare_scalecua.py --stage overfit` (the existing overfit stage
      is 20; if 8-16 is required, add a `tiny` stage or use `manifest_pilot`).
- [ ] Create `configs/sft/real_cua_overfit_reasoning.json` from
      `configs/sft/real_cua_overfit.json` with reasoning-specific
      `run_id`/`job_id`, the reasoning export paths, `stage: "overfit"`,
      `expected_trajectories: 20`, and enough epochs to overfit (the existing
      overfit recipe uses 10).
- [ ] Run the overfit training and require:
      - pre/post loss on the same 20 samples; record both and require a clear
        decrease to a recorded threshold, not just "toward zero";
      - on 8-16 preselected training prompts, the adapter recovers the
        **reference action and arguments**, not merely a schema-valid action;
      - report malformed output, `max_new_tokens` hits, and normal EOS
        separately;
      - reasoning tokens are present when thinking is enabled;
      - the stop token is inside the supervised suffix at the expected
        boundary (allow the template's trailing newline);
      - no NaN, no label/token mismatch, no length rejection.
- [ ] If the tiny set does not overfit, stop and inspect trace, template,
      token boundary, labels, and gradients before the 5K run.

**Exit:** the pipeline can memorize a small reasoning set; this is a
learnability gate, not a capability result.

### Phase 2 — build the 5,000-trajectory reasoning export

- [ ] Resolve the frozen evaluation inventory and family-policy decision
      described in §4.1. The inventory and decision file are **deliverables**;
      the paths below do not exist yet.
- [ ] Stage all 745 shards; verify size and SHA256.
- [ ] Create `configs/eval/lite-osworld-332.json` (preferred) or
      `configs/eval/lite-osworld-328.json` with the required frozen fields and
      explicit `task_ids`.
- [ ] Write `docs/decisions/2026-11-20-scalecua-family-policy.md` with the
      reviewed policy decision. `configs/data/scalecua.reasoning.json` as
      committed has `heldout_manifest: null` and
      `family_overlap_policy: diagnostic_only`; the CLI overrides below are
      mandatory for General SFT.
- [ ] Export:

```bash
.venv/bin/python scripts/prepare_scalecua.py \
  --config configs/data/scalecua.reasoning.json \
  --shard-root artifacts/scalecua5000/shards \
  --stage general \
  --output artifacts/scalecua5000/native-reasoning \
  --heldout-manifest configs/eval/lite-osworld-332.json \
  --family-overlap-policy documented_external_reference_mismatch \
  --family-policy-decision docs/decisions/2026-11-20-scalecua-family-policy.md
```

If using the 328-task path, substitute `lite-osworld-328.json` in both the
manifest and the export command.

- [ ] Assert:
      - `trajectory_count == 5000`;
      - `complete_source_pool == true`;
      - `protocol.reasoning_supervision == "include"`;
      - `protocol.student_thinking_mode == true`;
      - `rendered_reasoning_turns > 0`;
      - `selection_seed == 42`;
      - no silent shortfall or partial trajectory;
      - recorded conversion rejections and top-ups;
      - recorded `source_exclude_reason` and the conversion-prefixed
        `conversion:trajectory_exceeds_native_full_history_window` /
        `conversion:sequence_exceeds_limit_no_truncation` counts, even if zero;
      - `protocol.processed_image_sizes` contains `1920x1088` (source is
        `1920x1080`).
- [ ] Compare against `artifacts/scalecua-return-audit-5000/selection.json`
      for pool/overlap sanity; do not treat the metadata audit as the export.

**Exit:** a complete 5K reasoning export with a hash-bound manifest.

### Phase 3 — LoRA recipe and LR pilot

Create `configs/sft/real_cua_reasoning_general.json` from
`configs/sft/real_cua_general.json` with these deltas:

```json
{
  "export_path": "artifacts/scalecua5000/native-reasoning/train.jsonl",
  "export_metadata_path": "artifacts/scalecua5000/native-reasoning/train.jsonl.manifest.json",
  "run_id": "scalecua5000-reasoning-lora",
  "job_id": "scalecua5000-reasoning-lora",
  "stage": "general",
  "expected_trajectories": 5000,
  "num_train_epochs": 2,
  "max_steps": -1,
  "max_length": 32768,
  "microbatch_size": 1,
  "gradient_accumulation_steps": 32,
  "learning_rate": 5e-6,
  "min_lr_ratio": 0.2,
  "warmup_ratio": 0.1,
  "adam_beta1": 0.9,
  "adam_beta2": 0.95,
  "weight_decay": 0.1,
  "lora_rank": 32,
  "lora_alpha": 64,
  "lora_dropout": 0.0,
  "lr_decision_path": "results/lr-pilot-reasoning/decision.json"
}
```

Keep the existing `lora_target_modules` list and
`loss_objective: "mean_trajectories(mean_assistant_tokens_within_trajectory)"`.
Carry over the existing `max_seconds`, `save_steps`, `budget_policy`, and
`ledger_path` fields, and leave `learning_rate_status` as
`PROPOSAL_REQUIRES_LR_PILOT` until the decision file is accepted.

**Pilot data and manifest.** `prepare_scalecua` has no 100-trajectory stage.
Build the pilot through `stage="manifest_pilot"` with a new immutable 100-row
selection manifest:

- [ ] Create `artifacts/scalecua-pilot100-reasoning/selection.json` with
      `source_revision`, `selection_seed: 42`, `trajectories: 100`, and exactly
      100 unique `{shard, row, task_id}` entries. Use a seed and task-family
      policy that keep the pilot's held-out loss set disjoint.
- [ ] Create the pilot held-out diagnostic report from different task
      families; confirm its trajectory IDs are disjoint from the 100 pilot
      training IDs.
- [ ] Export with `stage="manifest_pilot"` and
      `selection_manifest="artifacts/scalecua-pilot100-reasoning/selection.json"`.
      `scripts/prepare_scalecua.py` now supports `--stage manifest_pilot` and
      `--selection-manifest`.
- [ ] Create `configs/sft/real_cua_pilot_reasoning.json` from
      `configs/sft/real_cua_pilot.json` with a pilot-specific `run_id` /
      `job_id`, `stage: "pilot"`, `expected_trajectories: 100`,
      `num_train_epochs: 1`, `max_steps: -1`, the reasoning export paths, and
      the candidate `learning_rate`.

- [ ] Run the required LoRA LR pilot on the reasoning-rendered 100-trajectory
      subset. Candidates: `5e-6`, `2e-5`, `5e-5`, `1e-4`.
- [ ] The pilot must use the same renderer hash, model revision, LoRA rank,
      alpha, dropout, target modules, and `max_length` as the General recipe.
- [ ] Use one frozen validation export for every LR candidate. The held-out
      report must bind its `export_hash`, `loss_objective`, `max_length`,
      renderer hash, model revision, and checkpoint hash.
- [ ] Use held-out trajectories from different task families, not only
      different trajectory IDs. The gate compares parent/family IDs; a
      same-task sibling is not a held-out family.
- [ ] Run `scripts/score_heldout.py` to produce the report; do not hand-write
      the loss report.
- [ ] If `5e-6` wins, the run matches the paper's LR knob (not full recipe
      parity). If another LR wins, record it as an explicit LoRA deviation.
- [ ] Write the accepted decision to
      `results/lr-pilot-reasoning/decision.json` with `accepted`,
      `selected_learning_rate`, `selected_run_path` / `selected_run_hash`,
      `heldout_report_path` / `heldout_report_hash`, and
      `validation_export_path` / `validation_export_hash`.
- [ ] The decision file must pass `g1.training.pilot.require_lr_decision`:
      real `pilot`/`overfit` run, matching recipe fields (including
      `max_length`, dropout, and loss objective), shared renderer hash, frozen
      validation export hash, task/family-disjoint held-out IDs, and a finite
      held-out loss.
- [ ] The pilot must produce the same compatibility evidence as the General
      run: finite loss, nonzero gradients, changed adapter, reload equality,
      frozen base/vision unchanged, and a valid post-reload native action.
- [ ] Do not launch the 5K run until that gate passes.

**Note:** the existing `general` gate enforces
`(5000, 2, 32, -1)`. These are already the paper's data/epoch/batch values.
The LR value is the only recipe number that should be allowed to move, and only
with a recorded decision. The loss objective is a known mismatch, not a free
knob; do not change it in this run.

### Phase 4 — train the reasoning LoRA run

- [ ] Preflight (no optimizer step):

```bash
.venv/bin/python scripts/train_sft.py \
  --config configs/sft/real_cua_reasoning_general.json
```

- [ ] After the LR decision is accepted, require `status: PASS`. The preflight
      includes the `learning_rate_pilot` check, so before the decision it
      should report `BLOCKED`; that is the intended gate, not a bug.
- [ ] Execute on a BF16-capable A100/H100 with an authorized budget
      reservation:

```bash
.venv/bin/python scripts/train_sft.py \
  --config configs/sft/real_cua_reasoning_general.json \
  --execute
```

- [ ] Expected optimizer updates: `2 * ceil(5000 / 32) = 314` (two partial
      groups; no trajectory is dropped).
- [ ] Monitor: finite loss, nonzero LoRA gradients, LR, supervised tokens,
      peak GPU memory, wall time.
- [ ] Require the acceptance evidence:
      - adapter weights changed;
      - adapter reload equality;
      - frozen base/vision digest unchanged;
      - a labels audit: prompt `-100`, every response token supervised,
        `sum(labels != -100) == supervised_tokens`;
      - post-reload generation on 8-16 prompts parses as valid native actions,
        with valid-action, malformed-action, stop/terminate, and
        reasoning-present rates reported;
      - no max-length truncation;
      - all 5,000 trajectories consumed.

**Exit:** a reasoning-trained LoRA adapter with a hash-bound manifest and
training evidence.

### Phase 5 — reasoning-on evaluation

Evaluation is a separate serving pipeline, not just a flag in the training
config.

- [ ] Create runtime configs (one per checkpoint), starting from
      `configs/runtime/reasoning-eval.json`, with identical settings except
      `model.checkpoint_path` / `server.served_checkpoint_path`:
      - `agent.enable_thinking: true`;
      - `agent.history_n: 100`;
      - `agent.image_max: 1` and `agent.fold_size: 1` (one latest screenshot);
      - `server.temperature: 0.0`;
      - `environment.screen_width: 1920`, `environment.screen_height: 1080`;
      - the same `cua_lite_revision`, model revision, and task surface as
        training.
- [ ] Merge each adapter into a full checkpoint before serving. A bare PEFT
      adapter is rejected by `g1/runtime/preflight.py`
      (`checkpoint_fingerprint`). Reuse the merge phase in
      `scripts/cloud/modal_scalecua211.py` or add a small generic merge script:
      `PeftModel.from_pretrained(base, adapter, is_trainable=False).merge_and_unload(safe_merge=True)`.
- [ ] Create a runnable task manifest for the frozen 332/328 task set in the
      format consumed by `g1/evaluation.run_evaluation` (see
      `g1/evaluation/protocol.py`). The inventory file (`task_ids`/overlap
      contract) is not itself a runnable task list.
- [ ] Set `protocol.repeat_count: 3` for three temperature-0 runs per task.
- [ ] Use the paper's 332-task inventory if available. Otherwise use the
      frozen 328-task inventory with the recorded mismatch decision. If using
      328, run its own frozen baseline; do not compare it directly to the 332
      paper reference without qualification.
- [ ] For a causal reasoning-under-LoRA claim, train a matched 5K action-only
      LoRA control with the same selection, seed, LoRA settings, and schedule,
      changing only the renderer. Freeze the selection with
      `scripts/freeze_matched_selection.py` so both renderers use the same rows.
      Without it, report only an external-paper comparison. The control has a
      different renderer hash, so the General LR-decision gate needs its own
      action-only pilot decision or an explicit control waiver; do not reuse
      the reasoning decision silently.
- [ ] Freeze training and inference settings. For the matched reasoning claim,
      evaluate action-only and reasoning LoRA under a common inference protocol;
      report native-setting results separately. Do not attribute a difference to
      training when inference settings differ.
- [ ] Evaluate base and reasoning LoRA on the same tasks, identical runtime
      settings (one config per checkpoint), and task manifest. If a matched 5K
      action-only LoRA control was trained, evaluate it on the same schedule;
      otherwise label the paper comparison as external and do not present the
      211 action-only run as a control.
- [ ] Record checkpoint hashes, renderer/protocol hash, task-manifest hash, and
      the SGLang server identity for every run.
- [ ] Report per-task results, mean over three runs, paired discordance, and a
      paired bootstrap over tasks via `g1.evaluation.metrics.compare_runs`; do
      not treat repeats as independent McNemar pairs.
- [ ] Budget 1,992 primary attempts for base + reasoning LoRA on 332 tasks
      (332 × 3 × 2), before retries or an action-only control.
- [ ] Report valid tool-call rate, malformed-action rate, stop/terminate rate,
      and reasoning-present rate alongside task success.
- [ ] Keep the original ten-task result; report the sensitivity without Tetris;
      run a reset/no-op check before calling it broken or attributing the
      difference to the policy. It does not block the reasoning export.
- [ ] Do not use the 10-task eval to claim paper parity; it is a plumbing
      check.

---

## 6. Code touchpoints

| File | Change | Required? |
|---|---|---|
| `artifacts/scalecua211-modal/prepare_reasoning.py` | Separate reasoning driver; leaves the action-only baseline reproducible | Yes, for the 211 diagnostic |
| `scripts/cloud/modal_scalecua211.py` | Add the reasoning renderer and `prepare_reasoning.py` to the Modal image; use the reasoning driver/config | Only if running the diagnostic on Modal |
| `scripts/prepare_scalecua.py` | Add/manage `--stage manifest_pilot` + `--selection-manifest` for the 100-row LR pilot | Yes for the LR pilot |
| `configs/sft/real_cua_reasoning_general.json` | New reasoning General recipe | Yes |
| `configs/sft/real_cua_pilot_reasoning.json` | New 100-trajectory LR pilot | Yes (gate) |
| `configs/sft/real_cua_overfit_reasoning.json` | 20-trajectory reasoning overfit gate | Yes for Phase 1.5 |
| `g1/training/pilot.py` | Enforce same `max_length`/dropout/loss objective, frozen validation export, task/family-disjoint held-out IDs | Yes |
| `scripts/score_heldout.py` (new) | Produce the held-out loss report bound to export/checkpoint/renderer | Yes |
| `g1/training/acceptance.py` | Add reference-action/argument match, EOS/max-new-token, 8-16 prompt diagnostics | Yes |
| `scripts/freeze_matched_selection.py` (new) | Intersect action-only and reasoning selections for a matched 5K control | Yes for control |
| `tests/training/test_pilot.py`, `tests/training/test_acceptance.py` | Regression tests for the new gates | Yes |
| `configs/eval/lite-osworld-332.json` or `...-328.json` | Frozen inventory with explicit task IDs | Yes |
| `configs/eval/<reasoning-tasks>.json` | Runnable task manifest for `run_evaluation` | Yes |
| `configs/runtime/reasoning-eval.json` | Thinking-on, one-image runtime config | Yes |
| `scripts/merge_adapter.py` (or reuse Modal merge phase) | Merge adapters into full checkpoints for serving | Yes for evaluation |
| `docs/decisions/2026-11-20-scalecua-family-policy.md` | Reviewed family-overlap decision | Yes for General SFT |
| `g1/data/native.py` | No change; already supports include/true | No |
| `g1/training/data.py` | No change; already supervises all response tokens | No |
| `g1/training/trajectory.py` | Optional token-level loss parity | Only for strict loss parity |
| `g1/training/runner.py` | Extend post-reload generation to 8-16 prompts and record action/stop/reasoning rates | Yes for generation diagnostics |
| `scripts/audit_sft_chain.py` (new) | Assert template/token/label/length invariants on an export | Yes for Phase 1/2 |
| `scripts/compare_export_survivors.py` (new) | Intersect two exports and report shared rows, token deltas, and over-limit counts | Yes for Phase 1 |
| `g1/data/scalecua.py` | No change for config-driven reasoning; General path already implemented | No |

### 6.1 Minimal diff for the 211 export override

```diff
- source_config['renderer_config'] = 'configs/data/renderer.paper-action-only.json'
+ source_config['renderer_config'] = 'configs/data/renderer.paper-reasoning.json'
```

Do this in a **new** driver or behind an explicit flag so the existing
action-only artifact remains reproducible.

### 6.2 Optional strict loss parity

The paper says the loss is “averaged over the model’s output tokens.” The
current code uses a trajectory-balanced objective and explicitly records that
the paper weighting is `NOT_VERIFIED`. If strict parity is required:

1. Precompute total supervised tokens for each optimizer group of 32
   trajectories.
2. Accumulate `loss * supervised_tokens_in_turn` across the group.
3. Divide by the group’s total supervised tokens before the optimizer step.
4. Keep the existing trajectory-boundary and supervised-token assertions.

The current `trajectory_training_step` normalizes per trajectory and calls
`accelerator.backward` per turn, so this is not a one-line change: it needs a
group-level step that knows the total supervised tokens across the 32
trajectories (or a sampler that yields precomputed group totals). Keep it out
of the reasoning repair.

Do not combine this change with the reasoning repair in the same run; it would
confound the result. Run it as a separate ablation after the reasoning run is
accepted.

---

## 7. Acceptance checklist

### Export

- [ ] `protocol.reasoning_supervision == "include"`.
- [ ] `protocol.student_thinking_mode == true`.
- [ ] `rendered_reasoning_turns > 0`; report the ratio to
      `source_reasoning_turns` (do not require equality).
- [ ] Every trajectory has at least one reasoning turn, or the rejection is
      explicitly recorded.
- [ ] A sampled record contains teacher text in the supervised continuation.
- [ ] `response_tokens` decode exactly to `response`.
- [ ] `protocol.processor_files` hashes match the pinned Qwen3.5 processor.
- [ ] The prompt uses the student chat template; the response ends with the
      expected stop token; no API/teacher role leakage.
- [ ] `prompt_tokens + supervised_tokens <= max_length`; report p50/p95/p99/max
      and the length-rejection rate.
- [ ] Labels audit: prompt `-100`, every response token supervised,
      `sum(labels != -100) == supervised_tokens`; attention mask covers the full
      prompt+response.
- [ ] No silent truncation; rejected trajectories are listed, including
      `source_exclude_reason` and the conversion-prefixed
      `conversion:trajectory_exceeds_native_full_history_window` /
      `conversion:sequence_exceeds_limit_no_truncation`.
- [ ] `protocol.processed_image_sizes` reports `1920x1088` for a `1920x1080` source.
- [ ] Shared action-only/reasoning survivor report includes token deltas and
      over-limit counts.
- [ ] Export and selection hashes are present and match the sidecars.
- [ ] `protocol.renderer_config_hash` equals `hash_config(load_config(...))`,
      not the file SHA256.

### Training

- [ ] Preflight `PASS`.
- [ ] LR decision accepted (including a 5e-6 win).
- [ ] The LR decision binds a real 100-trajectory `pilot` run, a hash-bound
      held-out report, the same renderer hash, a frozen validation export, and
      task/family-disjoint IDs.
- [ ] 5,000 trajectories, 2 epochs, global batch 32, 314 updates.
- [ ] The 20-trajectory reasoning overfit gate passed before the 5K run.
- [ ] A matched 5K action-only LoRA control is trained, or the result is
      labeled an external-paper comparison rather than a controlled ablation.
- [ ] Finite loss and nonzero gradients.
- [ ] Adapter reload equality.
- [ ] Frozen base/vision unchanged.
- [ ] Post-reload generation on 8-16 prompts parses as valid native actions;
      valid-action, malformed-action, stop/terminate, and reasoning-present
      rates are reported.
- [ ] Complete run manifest and checkpoint hashes recorded.
- [ ] The run is described as a reasoning repair with a known loss-weighting
      mismatch, not strict paper parity.

### Evaluation

- [ ] Reasoning enabled at inference (`agent.enable_thinking: true`).
- [ ] One latest screenshot (`image_max=1`, `fold_size=1`).
- [ ] Three temperature-0 runs (`protocol.repeat_count: 3`).
- [ ] 332-task inventory, or 328 with a frozen mismatch record.
- [ ] A runnable task manifest exists; it is not the blocked
      `lite-osworld.paper-target.json` reference file.
- [ ] Base is served as-is; the action-only control (if trained) and reasoning
      adapters are merged into full checkpoints and evaluated on the same tasks.
- [ ] Matched checkpoints use a frozen common inference protocol for the causal
      claim; native-setting results are reported separately.
- [ ] Per-task table, paired bootstrap over tasks, and the 1,992-attempt budget
      reported.
- [ ] Valid tool-call, malformed-action, stop/terminate, and reasoning-present
      rates reported alongside success.
- [ ] Original ten-task result retained; sensitivity without Tetris and a
      reset/no-op check reported.
- [ ] No claim of paper parity from the 10-task set.

---

## 8. Risks and open decisions

| Risk / decision | Recommendation |
|---|---|
| LoRA LR 5e-6 may under-train | Run the LR pilot; keep 5e-6 as the parity candidate; record any override as an explicit LoRA deviation. |
| 32k token cap rejects long reasoning trajectories | Measure rejection rate before training. If high, raise the cap only with a recorded resource decision; do not truncate. Also count `trajectory_exceeds_native_full_history_window` rejects from the 100-turn cap. |
| Loss weighting differs from the paper | Keep the current objective for the first reasoning run, but label it a known mismatch; add a separate token-level ablation and reserve "paper parity" for that run. |
| Optimizer mismatch | G1 uses AdamW (`adamw_torch`); the paper says Adam. Record it and do not claim upstream optimizer parity. |
| Held-out scorer absent | Implement/run `scripts/score_heldout.py`; the gate now requires a frozen validation export, loss objective, and family-disjoint IDs. |
| Training loss looks good but generation is broken | Require the 20-trajectory reasoning overfit gate and the 8-16 prompt generation diagnostics before the 5K run; do not accept on loss alone. |
| Inference-setting confound | Evaluate matched checkpoints under a common thinking setting for the causal claim; report native-setting results separately. |
| Task-family leakage | Use held-out parent/family IDs disjoint from pilot training, not just different trajectory IDs. |
| No matched 5K action-only control | Train one with the same selection, seed, LoRA settings, and schedule, or report only an external-paper comparison; the 211 action-only run is not a 5K control. |
| Source `exclude_reason` filtering | The code rejects these rows. Confirm the paper's filter; otherwise record a selection mismatch. |
| Full FT vs LoRA capacity | Keep r=32 for the intended LoRA comparison; r=64 is a later capacity ablation. |
| Paper hardware vs single GPU | Confirm the paper's hardware (the public action-only card reports 8×H200). Effective batch is matched; record the difference. Do not claim distributed-training parity. |
| 332 vs 328 inventory | Prefer 332, but the current `lite-osworld.paper-target.json` is BLOCKED with null task IDs, and the current catalog does not identify the 41 excluded rows. Reconstruct and freeze the chosen inventory explicitly; otherwise the General export remains blocked. |
| Eval serving | Bare PEFT adapters are rejected by `checkpoint_fingerprint`; merge into full checkpoints and hash them before serving. |
| License `other` | Confirm the source terms and the audit's provenance claim before the 5K run. Do not treat the `other` label or the "visible teacher explanation" claim as sufficient without a recorded review. |
| Tetris unresolved | Keep the original ten-task result, report the sensitivity without Tetris, and run a reset/no-op check before calling it broken or attributing the difference to the policy. It does not block the reasoning export. |
| Compute budget | Use the 20-trajectory gate to measure throughput and peak memory before booking four LR candidates or the 5K run. Base + reasoning LoRA on 332 tasks costs 1,992 primary attempts before retries/control. |
| 211 run is underpowered | Use it only for format/plumbing; the main result requires 5K and the paper eval. |

---

## 9. One-paragraph answer to “what is the fix?”

Remove the action-only override, export the same successful trajectories with
`renderer.paper-reasoning.json` so the supervised continuation contains the
GPT-5.5 teacher explanations, and train with the paper's 5,000-trajectory,
2-epoch, global-batch-32, LR-5e-6 recipe using LoRA r=32/α=64 instead of full
FT. The first run keeps the current trajectory-balanced loss and is therefore
a reasoning-supervision repair with a known loss-weighting mismatch, not strict
paper parity; the paper's output-token averaging is a separate ablation. For
evaluation, merge the adapters into full checkpoints, enable thinking, run
three times at temperature 0, and use the paper's 332-task inventory (or a
frozen, documented 328-task alternative) with a runnable task manifest. The
collator and native renderer already support the reasoning format; the repair
is primarily configuration, data export, a 100-row LR-pilot manifest, and the
eval merge/serve path. Before the 5K run, pass a 20-trajectory reasoning overfit
gate and report valid-action, stop, and reasoning rates; do not accept on
training loss alone.

---

## 10. Implementation verification (2026-11-20)

- `pytest tests/training/test_pilot.py`: 16 passed.
- `pytest tests/training/test_acceptance.py tests/training/test_data.py`: 25 passed.
- `scripts/audit_sft_chain.py` on the existing 211 action-only export: PASS;
  16/16 sampled records; 1,419 rows; max 5,094 tokens; 0 over-limit; 0
  conversion rejections; processor-file hashes match.
- The 211 reasoning re-export, 100-row pilot selection, 332/328 inventory,
  5K export/training, and evaluation have not been run.
