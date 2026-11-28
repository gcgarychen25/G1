# G1 evaluation protocol

Status: **DRAFT / NOT_FROZEN**. No model score, timing measurement, affordability claim, or benchmark execution is asserted. W2 portable implementation is complete; G0 acceptance still requires real W1 timing/runtime evidence and reviewed lineage.

## Pinned inventory and scope

The official [OSWorld source](https://github.com/xlang-ai/OSWorld/tree/044bc33901cb893808e3f91ebc9a17ed8e54b44c) and [test_all.json](https://github.com/xlang-ai/OSWorld/blob/044bc33901cb893808e3f91ebc9a17ed8e54b44c/evaluation_examples/test_all.json) were inspected at commit `044bc33901cb893808e3f91ebc9a17ed8e54b44c`. The latter contains 369 tasks across 10 applications. Its exact inventory is retained in `configs/eval/osworld-test-all.json`. The README identifies this current benchmark line as OSWorld-Verified. W1 uses the same official evaluator revision rather than substituting CUA-Lite's older packaging fork.

`data/manifests/tasks.jsonl` reserves every official ID for final evaluation. All 369 task files were imported from the exact clean official checkout, retaining raw-byte SHA256 hashes and task instructions for W3's duplicate screening. The [lineage review](lineage-review.md) conservatively groups the entire official source into one protected final family with a known source-origin parent. This is a broad split boundary, not recovered historical genealogy. Null parents still mean unknown, while an empty list means reviewed with no known parents. One independently authored `g1://development` task supplies G0 feasibility input without repurposing an official final task. The manifest contains 370 structurally eligible records; it cannot authorize training export or final evaluation without a frozen protocol.

For future imports, use an exact clean local checkout and a separately reviewed lineage mapping with `family_id`, `parent_ids`, `review_evidence`, and optional `split`. Preserve independent development tasks when replacing an imported manifest. The entire task/parent/family graph must remain within one split, including transitive ancestors that are absent from the manifest. Unknown lineage in external training data never counts as proof of separation. This audit cannot prove the base model's pretraining was uncontaminated.

Full evaluation is preferred. The freeze command compares real measured timings with explicit GPU, VM, setup and storage prices. It budgets both models and one operational retry for every scheduled attempt. If full evaluation does not fit the $100 envelope, it selects exactly 50 tasks, with at least one per application and proportional largest-remainder allocation of the rest. Within each application, SHA256 of `g1-subset-v1`, the fixed selection seed, and task ID determines order. No outcomes enter selection. If 50 tasks do not fit, freeze fails; it never silently reduces the task count.

Operational exclusions require `exclusion_category="setup_failure"`, a reason and an evidence URI. They are retained in the frozen protocol. Poor model performance is not an operational exclusion.

## Metrics and controls

Initial final protocol: one attempt per task per model. Selection, evaluation and bootstrap seeds are `20261025`; the paired bootstrap uses 10,000 task resamples and a two-sided 95% percentile interval. For repeated protocols supported by the metric engine, attempts are averaged within tasks before tasks are averaged. Repeats are not enabled in the initial freeze command.

The primary rate includes every scheduled task. Missing outcomes and unresolved environment/infrastructure errors contribute non-completions while remaining identifiable as missing/error records. Model failures are valid measured failures, never removed. Report paired percentage-point difference, wins/losses/ties, the task-resampled paired interval, and candidate/baseline ratio when baseline is nonzero. A paired valid-task sensitivity calculation excludes tasks with unresolved operational errors or missing repeats and reports its coverage. Operational errors make the report PARTIAL even when an error record exists for every task.

Exactly one retry is allowed after environment/infrastructure errors; retain the original and retry with the same seed, distinct IDs and explicit `repeat_index`/`retry_index`. No model-failure retry is allowed. Duplicate primary keys, duplicate attempt IDs, orphan retries, mixed run IDs, extra retries and unscheduled outcomes are rejected.

Freeze includes the task-manifest SHA256 and the runtime/agent/serving configuration hash with only the model checkpoint section excluded. Changing image history, preprocessing, temperature, action budget, generation budget or upstream revisions invalidates that freeze. Both final runs require the frozen candidate hash before execution. The baseline must use the registered base model ID/revision; the candidate checkpoint hash must match the frozen candidate. A code revision is mandatory for final runs. Checkpoint selection must use development evidence only.

## Commands

Run from the repository root. Output files use exclusive creation; choose new paths for revised proposals.

```sh
python3 scripts/eval.py validate-splits --tasks data/manifests/tasks.jsonl
python3 scripts/eval.py import-tasks --checkout .upstream/OSWorld --lineage reviewed-lineage.json --output data/manifests/tasks.reviewed.jsonl
python3 scripts/eval.py cost --profile measured-profile.json --full-count 369 --budget-usd 100 --output results/evaluation-cost.json
python3 scripts/eval.py freeze --protocol configs/eval/protocol.draft.json --tasks data/manifests/tasks.reviewed.jsonl --runtime configs/runtime/g0.json --profile measured-profile.json --output configs/eval/protocol.frozen.json
python3 scripts/eval.py run --protocol configs/eval/protocol.frozen.json --tasks data/manifests/tasks.reviewed.jsonl --runtime configs/runtime/g0.json --run-id dev-s0 --split dev --role development
python3 scripts/compare.py --baseline results/final-base --candidate results/final-g1 --output reports/comparison.json
```

Final `run` invocations additionally require `--split final --role baseline|candidate --candidate-hash <frozen-SHA256> --code-revision <revision>`. Runtime configuration and external cloud authorization are separate requirements; these commands do not purchase or reserve compute. Immutable run directories retain config/protocol snapshots, schedules, every attempt and a regenerated summary; exceptions retain partial evidence and unknown/missing outcomes. Do not merge fresh runs to hide interrupted or failed attempts.

The comparison CLI checks retained configuration hashes, task manifests, schedules and frozen final roles before regenerating the report. It reports project measurements only. The specification's published larger-model score remains external context and is not used in metrics or affordability decisions.
