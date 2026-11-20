# Reasoning-inclusive LoRA SFT repair plan

**Status:** proposed; no code, data, or training changes executed  
**Date:** 2026-11-20  
**Scope:** repair the action-only SFT export, then reproduce the CUA-Lite Qwen3.5-4B SFT recipe with LoRA in place of full-parameter SFT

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
`rendered_reasoning_turns: 0`, `reasoning_supervision: "omit"`, and
`student_thinking_mode: false`.

The repair is therefore:

1. Export with `configs/data/renderer.paper-reasoning.json`
   (`teacher_reasoning: include`, `student_thinking: true`,
   `enable_thinking: true`).
2. Train with the paper's Qwen3.5-4B settings: 5,000 successful GPT-5.5
   trajectories, 2 epochs, global batch 32 trajectories, Adam
   β1=0.9/β2=0.95/weight decay=0.1, LR 5e-6, 10% linear warmup, cosine decay
   to 1e-6, one screenshot, full text history, output-token loss.
3. Replace full-parameter SFT with the existing LoRA recipe (r=32, α=64,
   dropout 0, all text-backbone projections; vision frozen).
4. Evaluate with reasoning **enabled**, three temperature-0 runs, on the
   paper's 332-task Lite.OSWorld inventory or an explicitly qualified 328-task
   alternative.

The 211-trajectory run is useful only as a format/plumbing diagnostic. It is
not a paper-parity training run and cannot establish a capability gain.

---

## 2. Current state and root cause

### 2.1 What is exported today

From `artifacts/scalecua211-modal/nersc-stage/native/train.jsonl.manifest.json`:

| Field | Current value |
|---|---|
| `reasoning_supervision` | `omit` |
| `student_thinking_mode` | `false` |
| `source_reasoning_turns` | `1208` |
| `rendered_reasoning_turns` | `0` |
| `trajectory_count` | `211` |
| `sample_count` | `1419` |
| `supervised_tokens` | `88814` |
| Renderer config | `configs/data/renderer.paper-action-only.json` |

Every one of the 211 trajectories has at least one source reasoning turn
(min 1, max 21 per trajectory). The data is not the limiting factor.

### 2.2 Why the model never sees reasoning

- `artifacts/scalecua211-modal/prepare.py` loads
  `configs/data/scalecua.smoke-two.json`, which already points at the reasoning
  renderer, then overwrites `renderer_config` with the action-only renderer.
- `g1/data/native.py` honors `student_thinking: false` and
  `teacher_reasoning: "omit"`. The upstream Qwen tokenizer strips
  `reasoning_content` when thinking is disabled.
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
| Selection | Reward > 0.5, no source exclusion, upstream seed-42 order, conversion top-up | Fixed 211 manifest from 62 shards | `--stage general` over all 745 shards, seed 42 |
| Teacher reasoning | Included | Omitted | Included |
| Student thinking | Enabled | Disabled | Enabled |
| Epochs | 2 | 1 | 2 |
| Global batch | 32 rollouts | 8 trajectories | 32 trajectories |
| Microbatch | Not stated | 1 | 1 |
| Gradient accumulation | Not stated | 8 | 32 |
| Optimizer | Adam, β1=0.9, β2=0.95, weight decay=0.1 | Same | Same |
| Learning rate | 5e-6 | 1e-4 | 5e-6 primary; LR-pilot override only if recorded |
| Schedule | Linear warmup 10%, cosine decay to 1e-6 | Warmup 10%, cosine floor 2e-5 | Warmup 10%, cosine floor 1e-6 (`min_lr_ratio: 0.2`) |
| Loss | Mean over model output tokens | Mean of per-trajectory assistant-token means | Keep current for the first repair; optional token-level parity run |
| Screenshots | One latest, 1920×1080 | Same | Same |
| Text history | Full | Full | Full |
| Max sequence | Not stated | 32,768 | 32,768 (G1 resource constraint; reject, never truncate) |
| Precision | BF16 | BF16 | BF16 |
| Hardware | 8×A100 | 1 GPU | 1 GPU, effective batch matched by accumulation |
| Adapter | Full-parameter | LoRA r=32, α=64, dropout 0 | LoRA r=32, α=64, dropout 0 |
| Evaluation | 332 tasks, 3× temperature 0, reasoning on | 10 tasks, 1 run, reasoning off | 332 or qualified 328, 3× temperature 0, reasoning on |

### 3.1 The intended LoRA deviation

Only the parameterization should differ from the paper:

- Base weights frozen.
- Vision tower frozen.
- LoRA on all text-backbone attention and MLP projections:
  `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`,
  `down_proj`, `in_proj_a`, `in_proj_b`, `in_proj_qkv`, `in_proj_z`,
  `out_proj`.
- `r=32`, `lora_alpha=64`, `lora_dropout=0.0`, `bias="none"`.
- Effective batch, epochs, optimizer, schedule, data, renderer, and evaluation
  follow the paper.

### 3.2 Known mismatches that config alone cannot remove

| Mismatch | Handling |
|---|---|
| Full FT vs LoRA | Intended deviation. Keep r=32 for the first run; r=64 is a later capacity ablation, not part of parity. |
| LR 5e-6 is a full-FT LR; LoRA often needs a higher LR | Run the existing LR-pilot gate. Primary target is 5e-6. If the pilot selects a higher LR, record it as an explicit LoRA deviation. Do not silently use 1e-4. |
| Loss averaged over output tokens vs trajectory-balanced loss | The current trainer uses `mean_trajectories(mean_assistant_tokens_within_trajectory)` and marks paper loss weighting `NOT_VERIFIED`. Keep it for the first repair to isolate reasoning; add a token-level loss variant as a separate run if strict parity is required. |
| 32,768 token cap | Paper does not specify a cap. Reasoning increases supervised tokens. Measure rejected trajectories; do not truncate. |
| 8×A100 vs one GPU | Effective batch is matched with gradient accumulation. Hardware/throughput and distributed optimizer dynamics differ. |
| 332 vs 328 vs 10 tasks | Paper used 332. Current Lite.OSWorld catalog has 369 total / 328 scored. A non-332 inventory requires a frozen manifest plus a reviewed `comparison_mismatch_reason` and `protocol_decision_ref`. The 10-task set is diagnostic only. |

---

## 4. Prerequisites and blockers

### 4.1 Five-thousand-trajectory export requires a frozen evaluation inventory

`prepare_scalecua(..., stage="general")` refuses to run unless it receives a
frozen Lite.OSWorld inventory with:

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

`configs/eval/osworld-heldout-20.manifest.json` is a different schema and is
**not** a valid General-SFT inventory. The existing
`artifacts/scalecua-return-audit-5000/selection.json` is a metadata-only
5,000-candidate audit, not a converted training export; use it for overlap and
pool verification, not as a `manifest_pilot` selection.

**Decision required before the 5K export:** create/validate the 332-task
inventory, or create a 328-task inventory with the required mismatch record.
Do not relabel the 10-task or 20-task diagnostic as the paper protocol.

### 4.2 Full source pool

General selection needs all 745 GPT-5.5 training shards, a 64,189,206,240-byte
download footprint before images/export overhead. Stage them under a new root
and verify every byte against `configs/data/scalecua-source.json`.

### 4.3 Data license

Lite.ScaleCUA is labelled `other`. The source audit records that GPT-5.5 was
prompted to produce visible `Thought:` explanations and that these were moved
into `reasoning_content`; they are released teacher explanations, not an
extraction of private hidden reasoning. Confirm the source terms still permit
SFT use before the 5K run. This is a data-governance check, not a modeling
question.

---

## 5. Implementation phases

### Phase 0 — freeze the current baseline

- [ ] Record hashes of the current `native`, `step9-export`, and
      `step24-export` artifacts.
- [ ] Do not overwrite `artifacts/scalecua211-modal/native` or any existing
      checkpoint.
- [ ] Keep the current action-only run as the baseline for paired comparison.

**Exit:** immutable baseline manifest and hashes recorded.

### Phase 1 — repair the 211-trajectory export (format diagnostic)

- [ ] Create a new driver, e.g.
      `artifacts/scalecua211-modal/prepare_reasoning.py`, copied from
      `prepare.py`, with:
      - `source_config['renderer_config'] = 'configs/data/renderer.paper-reasoning.json'`
      - output `artifacts/scalecua211-modal/native-reasoning`
      - new `run_id` / `job_id`, e.g. `scalecua211-reasoning`
- [ ] Keep the same 211 selection manifest and source rows so the only change
      is reasoning supervision.
- [ ] Run the export.
- [ ] Assert all of the following:

```text
protocol.reasoning_supervision == "include"
protocol.student_thinking_mode == true
protocol.renderer_config.teacher_reasoning == "include"
protocol.renderer_config.student_thinking == true
rendered_reasoning_turns > 0
rendered_reasoning_turns is close to source_reasoning_turns (1208)
supervised_tokens > 88814
renderer_config_hash == hash(configs/data/renderer.paper-reasoning.json)
```

- [ ] Inspect at least one non-terminal record:
      - current `response` contains the teacher reasoning inside the think block;
      - a prior assistant `reasoning_content` appears in the next `prompt`;
      - `reasoning_characters > 0`;
      - `response_tokens` decode exactly to `response`;
      - `prompt_tokens + supervised_tokens <= 32768`.
- [ ] Confirm no trajectory was rejected for `sequence_exceeds_limit_no_truncation`
      or `teacher_reasoning_requested_but_unavailable`.
- [ ] Run `pytest tests/data tests/training`.

**Exit:** reasoning is demonstrably present in the supervised continuation.
This run is one epoch and is not a capability result.

### Phase 2 — build the 5,000-trajectory reasoning export

- [ ] Resolve the frozen evaluation inventory and family-policy decision
      described in §4.1.
- [ ] Stage all 745 shards; verify size and SHA256.
- [ ] Export:

```bash
.venv/bin/python scripts/prepare_scalecua.py \
  --config configs/data/scalecua.reasoning.json \
  --shard-root artifacts/scalecua5000/shards \
  --stage general \
  --output artifacts/scalecua5000/native-reasoning \
  --heldout-manifest configs/eval/lite-osworld-frozen.json \
  --family-overlap-policy documented_external_reference_mismatch \
  --family-policy-decision "docs/decisions/<record>.md"
```

- [ ] Assert:
      - `trajectory_count == 5000`;
      - `complete_source_pool == true`;
      - `reasoning_supervision == "include"`;
      - `rendered_reasoning_turns > 0`;
      - `selection_seed == 42`;
      - no silent shortfall or partial trajectory;
      - recorded conversion rejections and top-ups.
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

- [ ] Run the required LoRA LR pilot on a reasoning-rendered 100-trajectory
      subset. Candidates: `5e-6`, `2e-5`, `5e-5`, `1e-4`.
- [ ] The pilot must use the same renderer hash, model revision, LoRA rank,
      alpha, and target modules as the General recipe.
- [ ] Select using a finite held-out loss with trajectories disjoint from the
      pilot training set.
- [ ] If `5e-6` wins, the run is paper-LR parity. If another LR wins, record it
      as an explicit LoRA deviation.
- [ ] Do not launch the 5K run until the LR decision file passes
      `g1.training.pilot.require_lr_decision`.

**Note:** the existing `general` gate enforces
`(5000, 2, 32, -1)`. These are already the paper's data/epoch/batch values.
The LR value is the only recipe number that should be allowed to move, and only
with a recorded decision.

### Phase 4 — train the paper-matched LoRA run

- [ ] Preflight (no optimizer step):

```bash
.venv/bin/python scripts/train_sft.py \
  --config configs/sft/real_cua_reasoning_general.json
```

- [ ] Require `status: PASS`.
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
      - post-reload generation parses as a valid native action;
      - no max-length truncation;
      - all 5,000 trajectories consumed.

**Exit:** a reasoning-trained LoRA adapter with a hash-bound manifest and
training evidence.

### Phase 5 — reasoning-on evaluation

- [ ] Create/verify an eval config with:
      - `enable_thinking: true`;
      - one latest screenshot, 1920×1080 source;
      - full text history;
      - temperature 0, three runs;
      - the same renderer/protocol hash as training.
- [ ] Use the paper's 332-task inventory if available. Otherwise use the
      frozen 328-task inventory with the recorded mismatch decision.
- [ ] Evaluate base, action-only LoRA, and reasoning LoRA on the same tasks.
- [ ] Report per-task results, mean over three runs, paired discordance, and a
      confidence interval or McNemar test.
- [ ] Exclude or repair `osworld_multi_apps_9219480b` (Tetris rotation) for the
      diagnostic set. The prior 1.0→0.0 flip was a verifier/setup artifact, not
      a policy regression.
- [ ] Do not use the 10-task eval to claim paper parity; it is a plumbing
      check.

---

## 6. Code touchpoints

| File | Change | Required? |
|---|---|---|
| `artifacts/scalecua211-modal/prepare.py` | Remove/replace the action-only override at line 13; or create a separate reasoning driver | Yes, for the 211 diagnostic |
| `scripts/cloud/modal_scalecua211.py` | Add `configs/data/renderer.paper-reasoning.json` to the Modal image; use the reasoning driver/config | Only if running the diagnostic on Modal |
| `configs/sft/real_cua_reasoning_general.json` | New paper-matched General recipe | Yes |
| `configs/sft/real_cua_pilot_reasoning.json` | New 100-trajectory LR pilot | Yes (gate) |
| `configs/eval/<reasoning-eval>.json` | Thinking-on, 3-run eval | Yes |
| `g1/data/native.py` | No change; already supports include/true | No |
| `g1/training/data.py` | No change; already supervises all response tokens | No |
| `g1/training/trajectory.py` | Optional token-level loss parity | Only for strict loss parity |
| `g1/data/scalecua.py` | No change for config-driven reasoning; General path already implemented | No |

### 6.1 Minimal diff for the pilot override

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

Do not combine this change with the reasoning repair in the same run; it would
confound the result. Run it as a separate ablation after the reasoning run is
accepted.

---

## 7. Acceptance checklist

### Export

- [ ] `reasoning_supervision == "include"`.
- [ ] `student_thinking_mode == true`.
- [ ] `rendered_reasoning_turns > 0`; report the ratio to
      `source_reasoning_turns`.
- [ ] Every trajectory has at least one reasoning turn, or the rejection is
      explicitly recorded.
- [ ] A sampled record contains teacher text in the supervised continuation.
- [ ] `response_tokens` decode exactly to `response`.
- [ ] `prompt_tokens + supervised_tokens <= max_length`.
- [ ] No silent truncation; rejected trajectories are listed.
- [ ] Export and selection hashes are present and match the sidecars.

### Training

- [ ] Preflight `PASS`.
- [ ] LR decision accepted (or 5e-6 accepted with a recorded rationale).
- [ ] 5,000 trajectories, 2 epochs, global batch 32, 314 updates.
- [ ] Finite loss and nonzero gradients.
- [ ] Adapter reload equality.
- [ ] Frozen base/vision unchanged.
- [ ] Post-reload native action parses.
- [ ] Complete run manifest and checkpoint hashes recorded.

### Evaluation

- [ ] Reasoning enabled at inference.
- [ ] Three temperature-0 runs.
- [ ] 332-task inventory, or 328 with a frozen mismatch record.
- [ ] Base, action-only, and reasoning checkpoints evaluated on the same tasks.
- [ ] Per-task table and paired statistics reported.
- [ ] Tetris task excluded/repaired for diagnostics.
- [ ] No claim of paper parity from the 10-task set.

---

## 8. Risks and open decisions

| Risk / decision | Recommendation |
|---|---|
| LoRA LR 5e-6 may under-train | Run the LR pilot; keep 5e-6 as the parity candidate; record any override. |
| 32k cap rejects long reasoning trajectories | Measure rejection rate before training. If high, raise the cap only with a recorded resource decision; do not truncate. |
| Loss weighting differs from the paper | Keep the current objective for the first reasoning run; add a separate token-level ablation. |
| Full FT vs LoRA capacity | Keep r=32 for parity; r=64 is a later capacity ablation. |
| Single GPU vs 8×A100 | Effective batch is matched; record the hardware difference. Do not claim distributed-training parity. |
| 332 vs 328 inventory | Prefer 332; otherwise freeze 328 with the required mismatch record. |
| License `other` | Confirm source terms before the 5K run. The teacher explanations are released visible text, not private hidden CoT. |
| Broken Tetris task | Exclude or repair before using the eval as a capability signal. |
| 211 run is underpowered | Use it only for format/plumbing; the main result requires 5K and the paper eval. |

---

## 9. One-paragraph answer to “what is the fix?”

Remove the action-only override, export the same successful trajectories with
`renderer.paper-reasoning.json` so the supervised continuation contains the
GPT-5.5 teacher explanations, and train with the paper's 5,000-trajectory,
2-epoch, global-batch-32, LR-5e-6 recipe using LoRA r=32/α=64 instead of full
FT. Then evaluate with thinking enabled, three times at temperature 0, on the
paper's 332-task inventory (or a frozen, documented 328-task alternative). The
collator and native renderer already support this; the repair is primarily a
configuration and data-export change, plus the LoRA LR gate.
