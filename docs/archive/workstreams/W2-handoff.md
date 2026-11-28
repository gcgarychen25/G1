# W2 handoff

## November 1 specification update

The legacy G0 work below is retained as history. Its official-OSWorld scope, mixed-data inputs and frozen affordable protocol are not prerequisites for the revised real-trajectory SFT smoke.

Implemented `g1/data/scalecua.py`, `scripts/prepare_scalecua.py`, `configs/data/scalecua*.json`, `tests/data/test_scalecua.py`, `docs/G1_EVAL_PROTOCOL.md`, and `configs/eval/lite-osworld.paper-target.json`. The source catalog pins all 745 exact GPT-5.5 desktop train shard paths, byte sizes and SHA256s at HF revision `40c2acc496df283f175929313686255b2baa6869`. Only successful, non-excluded rows enter the candidate pool. The same deterministic selection/conversion/top-up path emits exactly 1, 20 or 5,000 whole trajectories; a shortfall retains diagnostics and emits no accepted training file. General selection needs the complete source pool and a reviewed held-out/family decision. The decision can explicitly use a mismatched current 328-task protocol; historical 332 is preferred, not an unconditional gate.

Exports preserve native response token IDs and the `native_prompt_response_concat_v1` tokenization boundary, source/processed image geometry, reasoning condition, exact parser surface, step indices/counts and supervised token counts. `selected-trajectories.json` retains source locations, hashes, quality rejections and overlap decisions; `train.jsonl.manifest.json` binds both that manifest and `train.jsonl`. An exact evaluation task ID is also treated as a protected parent of generated training tasks. Published scores remain external references.

Commands actually run for this revision:

- `.venv/bin/python -m pytest tests/data/test_scalecua.py -q` → **24 passed**, including deliberate 328-task alternative acceptance and malformed/unreviewed protocol rejection.
- `.venv/bin/python scripts/prepare_scalecua.py --help` → exit 0.
- `.venv/bin/python scripts/prepare_scalecua.py --config configs/data/scalecua.reasoning.json --shard-root artifacts/source-audit-20261101 --stage smoke --output artifacts/real-cua-smoke-v2` → exit 0; **1 real trajectory, 2 steps, 147 supervised tokens**. Seed 42 selected exact source shard 00000, row 28 from 55 eligible candidates. Both staged shards were verified against pinned source SHA256s.

The real export is native and training-eligible for the smoke stage, with `complete_source_pool=false` and `leakage_status=partial`. It is **not a trained checkpoint**, a full 5K selection, a held-out result or evidence of leakage-free data. W1 is validating this exact export through the trainer. The earlier `artifacts/real-cua-smoke/` directory preserves a failed renderer diagnostic; W7 corrected latest-image index comparison and native prompt/response token boundary handling before the successful v2 run. No files or failed evidence were overwritten.

Use `--stage overfit --output artifacts/real-cua-overfit` for exact 20-trajectory conversion. General additionally needs all pinned source shards and an explicit `--heldout-manifest`, `--family-overlap-policy` and `--family-policy-decision`. This work launched no paid jobs, CUDA forward/backward pass, optimizer update, benchmark or full-SFT checkpoint.

## Historical G0 handoff

Status: **PARTIAL** — portable evaluation implementation and tests complete; no real baseline/candidate evaluation or frozen affordable protocol.

Owned paths: `g1/evaluation/`, `scripts/eval.py`, `scripts/compare.py`, `configs/eval/`, `tests/evaluation/`, `docs/protocol.md`, `data/manifests/tasks.jsonl`. Coordinator-approved additions: `docs/lineage-review.md`, `g1/milestone.py`, `scripts/check_g0.py`, `tests/integration/test_g0.py`.

Upstream: official OSWorld commit `044bc33901cb893808e3f91ebc9a17ed8e54b44c`, queried through the connected GitHub API and imported from the exact clean local checkout. Its exact `evaluation_examples/test_all.json` inventory contains 369 task IDs across 10 applications. All are reserved for final evaluation in one conservatively protected source family, with verified raw-byte SHA256 and instructions retained for duplicate screening. `docs/lineage-review.md` documents this source grouping and its limits; it does not assert recovered historical genealogy. One independently authored development task is also included. No model outcomes were read.

Implemented: conservative transitive task/family/parent separation; quarantined unknown lineage; deterministic application-stratified selection; explicit missing/error denominator; task-macro rates and paired bootstrap; retry validation and immutable run directories; official W1 runtime orchestration; measured cost case and freeze guards; provenance-checked comparison regeneration. The profile template retains null unknown prices/timings. No dependency additions required beyond W7 contracts and the W1 runtime.

Commands actually run:

- `python3 -m pytest tests/evaluation -q` → exit 0, **30 passed**.
- `.venv/bin/python -m pytest tests/evaluation -q` → exit 0, **30 passed**.
- `python3 scripts/eval.py --help` → exit 0.
- `python3 scripts/compare.py --help` → exit 0.
- `python3 scripts/eval.py validate-splits --tasks data/manifests/tasks.jsonl` → exit 0, 369 tasks, 369 quarantined, zero runnable tasks.
- Called `import_osworld(Path('.upstream/OSWorld'))` after asserting exact Git HEAD and clean `evaluation_examples`; refreshed the owned pre-freeze manifest with 369 raw task hashes and 369 instructions. All 369 still quarantined for lineage review.

Subsequent coordinator-approved lineage review assigned all 369 official tasks one conservative final source family and appended the independently authored development task after verifying its file SHA256. The current manifest has 370 structurally eligible records, with final protocol still DRAFT and no scope accepted until measured affordability.

Final checks after integration:

- `.venv/bin/python -m pytest tests/integration/test_g0.py tests/evaluation -q` → exit 0, **46 passed**.
- `.venv/bin/python scripts/eval.py validate-splits --tasks data/manifests/tasks.jsonl` → exit 0, 370 tasks, zero quarantined, 370 structurally eligible.
- `.venv/bin/python scripts/check_g0.py --help` → exit 0.
- `.venv/bin/python scripts/check_g0.py` → expected exit 2, `accepted=false`, `status=BLOCKED`; frozen protocol, real smoke, real CUDA training compatibility and measured evaluation costs are still missing. No acceptance artifact was fabricated.

The G0 evidence checker matches W1's retained reset/screenshot/request/response/action/evaluator/teardown/native-trace artifacts and W4's real training/compatibility/adapter records. It checks immutable code/config/protocol/task/checkpoint identities, real-execution labels, finite supervised optimization, changed adapter and exact reload evidence, measured profile reconciliation, affordability, the authorized training ledger entry and protected evaluation reserve. A task reward of zero can pass runtime compatibility; it does not establish capability. Synthetic image/action diagnostics may prove real CUDA trainer compatibility only when their native-rendered metadata and run/evidence labels explicitly prohibit S0 and candidate use; the checker never calls that a trained G1 checkpoint. Positive checker tests use isolated synthetic files under pytest temporary directories and are not experiment evidence.

Test fixtures exercise metrics, missing outcomes, duplicate IDs and primary keys, operational retries, model failures, zero baseline, deterministic paired bootstrap, direct/transitive leakage, task import/hash identity, budget scope choice, freeze and candidate guards, runtime orchestration, interrupted-run evidence, and report regeneration. They prove portable code behavior only; fixture-generated attempts are not project run evidence.

Actual run IDs and measured costs: none; no paid calls/jobs launched. Real runtime, processor, GPU optimization, final evaluation and performance improvement remain NOT_VERIFIED. Final protocol remains DRAFT. W2's 50-task selection implementation is ready, but no final subset has been frozen without measured affordability and reviewed lineage.

Next executable steps: run the independently authored W1 smoke/profile under authorized cloud access; populate measured profile and current prices; execute `scripts/eval.py freeze`; complete genuine CUDA SFT compatibility and run `scripts/check_g0.py` against its retained evidence. Consult `docs/protocol.md` for exact evaluation commands. Candidate selection must use only development data, then both final roles require the frozen candidate hash and code revision.
