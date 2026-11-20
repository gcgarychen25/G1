# G1 — Agent execution contract

Version 1 · 2026-10-25 · Planning artifact; no implementation or experiments verified.

## Start here

Read `G1_SPEC.md`, this document, and your assignment in `docs/workstreams/`. Paths below are relative to the project root. The initial repository contains specification documents and a `Qwen3.5-4B/` reference directory; inspect current files before implementing. Preserve unrelated work. Framework capabilities stated in the spec require fresh verification against pinned source.

**Required release:** baseline + genuine SFT checkpoint + held-out comparison + reproducible report, within $300. Targeted improvement is next priority. RL, Harbor integration, SGLang-Omni, extra teachers, and local deployment are optional. A scaffold or dry run is not a completed training project.

## Execution order

1. Assign W7 first to establish shared schemas, configuration conventions, ledger, and status board.
2. Run W1 environment work, W2 protocol design, and W3 source audit independently. W3 cannot approve training data until W2 publishes exclusions. W2 can design the protocol before W1 finishes profiling.
3. W7 accepts G0 only after W1 proves the real loop and W2 confirms affordable baseline/final evaluation. W4 may inspect trainer support earlier but launches training only after G0 and accepted W3 data.
4. W4 trains S0 (plain mixed-data SFT), evaluates on development tasks through W2's runner, then proposes at most one S1 targeted change initially. W2 owns evaluation execution; W4 never tunes against final-task failures.
5. W7 freezes the chosen checkpoint hash and recipe. W2 evaluates the frozen checkpoint against the original model on the same final task set. W7 consolidates the release.
6. W5/W6 activate only through an explicit scope decision recorded by W7. Do not delay the core release for them.

Agents may work in separate branches/worktrees or strictly disjoint files. Only W7 edits shared schemas, root dependency files, the main spec, and shared status. Owners propose shared edits through their handoff. W7 merges one handoff at a time and checks downstream compatibility.

## Shared interfaces (W7 implements and freezes schema_version=1)

Use existing upstream trace formats; add small manifests rather than inventing a second trajectory representation. JSON/JSONL records use explicit nulls for unknown measurements, never fabricated zeroes. Paths may be artifact URIs; include hashes for referenced immutable inputs.

| Artifact | Required fields |
|---|---|
| `data/manifests/tasks.jsonl` | `task_id`, `source`, `source_revision`, `split` (train/dev/final), `application`, `family_id`, `parent_ids`, `task_hash`, `exclusion_reason` |
| `data/manifests/train.jsonl` | `sample_id`, `source_uri`, `source_revision`, `license`, `teacher_id`, `task_id`, `family_id`, `parent_ids`, `trace_uri`, `trace_hash`, `image_uris`, `verification_status`, `reward`, `exclusion_reason` |
| `results/<run_id>/run.json` | `schema_version`, `run_id`, `kind`, `status`, `code_revision`, `model_revision`, `checkpoint_uri`, `checkpoint_hash`, `data_manifest_hash`, `protocol_hash`, `config_hash`, `seed`, `started_at`, `ended_at`, `artifact_uris` |
| `results/<run_id>/attempts.jsonl` | `run_id`, `task_id`, `attempt_id`, `seed`, `status`, `reward`, `success`, `steps`, `input_tokens`, `output_tokens`, `wall_seconds`, `trace_uri`, `error_type` |
| `results/<run_id>/training.jsonl` | `step`, `loss`, `learning_rate`, `supervised_tokens`, `elapsed_seconds`, `peak_gpu_memory_bytes`; optional RL diagnostics only for RL runs |
| `budget/ledger.jsonl` | `event_id`, `job_id`, `owner`, `provider`, `authorization_ref`, `state` (reserved/settled/cancelled), `reserved_usd`, `actual_usd`, `timestamp`, `receipt_uri` |

Task-level terminal status: `completed`, `model_failure`, `environment_error`, `infrastructure_error`. Keep all attempts, including reruns; assign unique attempt IDs. Missing/unexecuted outcomes remain null. Reject duplicate primary attempt keys in score aggregation.

Configuration ownership: W1 `configs/runtime/`; W2 `configs/eval/`; W3 `configs/data/`; W4 `configs/sft/`; W5 `configs/rl/`; W6 `configs/deploy/`. W7 defines a shared config loader and hash convention before implementation. Secrets are supplied externally and excluded from serialized configs/logs.

## Evaluation rules W2 must freeze

- Distinguish training, development, and final tasks by IDs and parent/family lineage. Unknown lineage is quarantined until resolved. Document limits: project-level separation cannot prove absence from the original model's pretraining.
- Default final protocol: one attempt per task per model, identical tasks and inference budget. Add repeats only before final results and if funded. Select tasks before inspecting model success; operational exclusions require documented setup failures, not poor model performance.
- Primary metric: task-macro completion rate. With repeats, average attempts within each task, then tasks. Also report paired percentage-point difference, wins/losses, and task-resampled paired bootstrap interval; preregister seed and resample count. Ratio is secondary and undefined at baseline zero.
- Report an all-scheduled-task rate with unresolved execution errors counted as non-completions, plus a paired valid-task sensitivity analysis and coverage. Never quietly remove model failures. Freeze a maximum of one infrastructure/environment retry per attempt, retaining both records and retry costs.
- Baseline final evaluation can run beside the frozen candidate to avoid early final-set feedback. Use only development traces for intervention selection. Hash the release candidate before final evaluation.
- If final results inspire more training, that is a new exploratory phase; do not label reuse of the same final set as untouched confirmation.

## Budget and cloud launch contract

$300 is the latest user-specified cap. No agent may interpret it as permission to launch arbitrary paid jobs. Before requesting a paid batch, prepare: provider/region, GPU and environment requirements, pinned image, exact command, data inputs, estimated runtime and total cost (including CPU/VM/storage), maximum spend, output destination, timeout, teardown command, and resume plan. Once the user authorizes a bounded batch, execute within that authorization without asking again for each step.

W7 alone reserves costs. Maintain: settled actual cost + outstanding reservations + protected evaluation reserve ≤ $300. Count a settled job once, replacing its reservation. Cancel unused reservations. Capture partial artifacts on timeout and stop billable resources. Do not launch if price or shutdown control is unknown. Never print credentials.

## Acceptance, handoff, and release

Each owner writes `docs/workstreams/WN-handoff.md` with: status; owned paths; upstream versions; exact commands and exit results; run/artifact IDs; acceptance checks passed/failed; cost; unresolved issues; next executable step. `PASS` requires the assignment's real acceptance checks. Use `PARTIAL` for portable work without GPU execution and `BLOCKED` for a concrete missing dependency. A rejected hypothesis can still be a completed experiment.

W7 maintains `docs/status.md` and `docs/decisions.md`. Each decision records rationale, affected interfaces/protocols, evidence, and owner. Each claim in `reports/final.md` links to a machine-readable result and can be regenerated. Review rendered Markdown and check artifact links; do not treat plausible prose as evidence.

Final release includes checkpoint/base/adapter hashes, processor/chat template, dependency lock, data manifests, training configs, selected protocol, original/final scores, uncertainty, costs, negative results, deployment status, and reproduction commands. Release status has two independent fields:

- `execution_complete`: required training, evaluation, and artifacts finished.
- `capability_objective`: improved / inconclusive / not_improved; separately record whether the 2× stretch target was observed.

No promise of improvement, significance, or doubling is required to report completed experiments honestly.

## Copy-paste dispatch prompt

> Work on G1 assignment WN. Read G1_SPEC.md, docs/DELEGATION.md, and docs/workstreams/WN.md first. Inspect current files and accepted upstream handoffs. Implement only owned paths, reuse pinned upstream functionality, and verify the assignment's acceptance checks. Coordinate shared changes with W7. Do not launch paid jobs without the bounded authorization described in the contract. Preserve all real results and failures; never substitute mocked execution for model/environment/training evidence. Finish with docs/workstreams/WN-handoff.md, exact reproduction commands, and remaining blockers. Continue independent authorized work when a dependency is unavailable.
