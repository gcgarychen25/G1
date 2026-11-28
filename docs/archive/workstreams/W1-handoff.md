# W1 handoff — initial milestone runtime

Status: **PARTIAL**. Runtime code and local verification are complete for handoff. G0's required real model/environment/evaluator loop and measured cloud profile remain unexecuted. No paid jobs or API calls were launched; actual paid cost for this work is **$0**.

## Owned implementation

- `g1/runtime/`: config/checkpoint/task preflight; bounded SGLang client; native CUA-Lite tracing; official DesktopEnv bridge; synchronous `run_task` integration API.
- `scripts/doctor.py`, `scripts/smoke.py`.
- `configs/runtime/g0.json`.
- `tests/runtime/test_runtime.py`, `tests/runtime/test_native_agent.py`.
- `docs/stack-runtime.md`, this handoff.
- Source-only checkouts under ignored `.upstream/cua-lite` and `.upstream/OSWorld`.
- Local prerequisite reports under `results/runtime-preflight-20261026-final/` and `results/g0-smoke-local-prerequisite-check-20261026/`.

No changes were made to Qwen3.5-4B reference files or shared schema/dependency files.

## Exact upstream inputs

- CUA-Lite: `2af69268c0573f4c12aac391cc03125e6d5c7974`.
- Official OSWorld: `044bc33901cb893808e3f91ebc9a17ed8e54b44c`.
- Base model: `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`.
- SGLang upstream pin: `8ba96460440c6f83ed523b33ed07b05e302ad690` / `0.5.6.post2`; server not run.
- Native local verification: Python 3.12.15, Torch 2.9.1, Transformers 5.3.0, real local Qwen3.5 processor, pinned CUA-Lite source.
- Authored development task: `data/dev_tasks/g0_note.json`, SHA256 `c50fe1fef081f8bc35caef8ab4e6754000984897ecb77b62edb86215fcae92ba`; parent authored it and W2 owns manifest/review.

## Commands actually run and results

```bash
.venv/bin/python -m pytest tests/runtime -q
```

Exit 0: **23 passed**. Includes real CUA-Lite agent/processor/parser/history integration over a fixture server/VM, coordinate conversion `[500,500] → (960,540)`, malformed XML detection, reset/evaluator failures, image-order preservation, immutable task bytes, dev/final separation, unknown action rejection, checkpoint shard changes and secret-value redaction. Fixture inference never loads model weights or makes a real model call. Its attempt record explicitly says `execution_mode=fixture`.

```bash
.venv/bin/python -m compileall -q g1/runtime scripts/doctor.py scripts/smoke.py
.venv/bin/python scripts/smoke.py --help
.venv/bin/python scripts/doctor.py --help
```

All exit 0.

```bash
.venv/bin/python scripts/doctor.py --config configs/runtime/g0.json \
  --output results/runtime-preflight-20261026-final/preflight.json
```

Exit 2, correctly **BLOCKED**: host is macOS; Docker daemon/image unavailable, VM disk/hash not configured, KVM/TUN unavailable, complete official environment dependencies not installed (`gymnasium` is the first missing native import). Checkouts match and are clean; checkpoint/processor files exist. This read-only report did not hash weight shards. Earlier `runtime-preflight-20261026`, `-v2`, `-v3` reports are retained superseded implementation snapshots; use the `-final` report.

```bash
.venv/bin/python scripts/smoke.py --config configs/runtime/g0.json \
  --tasks data/manifests/tasks.jsonl --task-id g1-dev-note-20261026 \
  --run-id g0-smoke-local-prerequisite-check-20261026
```

Exit 2: blocked **before model/VM execution** on the same host prerequisites. All local checkpoint files, including both weight shards, were actually hashed during this preflight. The immutable `run.json` records `status=BLOCKED`, `execution_mode=not_executed`; no attempt score or reward was fabricated. `attempt-0/preflight.json` retains the verified checkpoint fingerprint and diagnostics. This is not a completed smoke run.

A direct `load_task` call with the actual independently authored dev task, content revision, reviewed lineage and current runtime config succeeded (exit 0), returning task ID `g1-dev-note-20261026` and the SHA256 above.

## Accepted interface and semantics

```python
from g1.runtime import run_task
attempt = run_task(task_record, config, output_dir, run_id, attempt_id, seed)
```

`output_dir` is the exact new per-attempt directory. W2 owns `attempts.jsonl` and retry decisions. Integrity/prerequisite failures raise `ContractError` before execution and preserve preflight snapshots when available. Actual loop failures return a shared terminal attempt; unresolved measurements remain null. Reward 0 is completed execution with `success=false`.

Production smoke records contain `execution_mode=real` in the run and completed attempt, plus root `config.json`. Per-attempt evidence contains config/task/preflight, reset PNG, request prompts and ordered PNGs, raw SGLang responses, parsed action records, native LiteSample, official evaluator reward and teardown. These paths match `g1/milestone.py` G0 evidence checks. Model failures, environmental failures and infrastructure failures remain distinct. Teardown errors override success and cannot be silently accepted.

For `source=https://github.com/xlang-ai/OSWorld`, task revision must match the official evaluator pin and task bytes must match the manifest. For `source=g1://development`, `source_revision` equals task SHA256, split must be train/dev, lineage review is required, and task_path must remain within configured `data/dev_tasks`. Final tasks cannot be run through the smoke CLI.

## Real acceptance still outstanding

- Linux/NVIDIA server and official VM preparation with exact Docker/VM artifacts.
- Full official evaluator dependency installation; joint Linux stack compatibility remains NOT_VERIFIED.
- Real served Qwen3.5 checkpoint load, screenshot/history inference, official reset/step/evaluate/teardown.
- Realistic history throughput and task timing measurements; provider price, complete cost estimate and teardown controls.
- Frozen W2 protocol and W7 affordability acceptance.

The runtime never allocates paid resources. A proposed cloud batch must be priced and authorized before launch. Its wrapper must enforce a wall-clock timeout and stop its rented resources; Python cannot run cleanup after SIGKILL. `environment-resource.json` retains the owned container ID for targeted recovery.

Next executable step: prepare the bounded cloud batch using `docs/stack-runtime.md`, fill the provisioned VM path/hash and served checkpoint identity in a copied runtime config, run doctor until PASS, then run the independently authored dev task and collect a cost profile. No GPU type, hourly price or improvement is guessed in this handoff.
