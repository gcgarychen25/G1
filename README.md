# G1 — computer-use model experiments

The active workflow trains Qwen3.5-4B on verified Lite.ScaleCUA GPT-5.5 traces and compares the adapter with the base on Lite.OSWorld. See the [SFT protocol](docs/G1_SFT_PROTOCOL.md), [50-trace pilot handoff](docs/plans/2026-11-21-scalecua50-reasoning-pilot-handoff.md), and [run log](docs/G1_RUN_LOG.md).

| Step | Entry point |
|---|---|
| Prepare and verify data | `scripts/prepare_scalecua.py` and `scripts/audit_sft_chain.py` |
| Preflight and train | `scripts/train_sft.py` and `g1/training/` |
| Stage and run on Perlmutter | [NERSC manifest pilot workflow](docs/plans/2026-11-21-scalecua50-reasoning-pilot-handoff.md#4-stage-and-verify-the-worker-package) |
| Compare on Lite.OSWorld | [Pinned ten-task evaluation](docs/plans/2026-11-21-scalecua50-reasoning-pilot-handoff.md#6-compare-the-preselected-step-7-with-the-base) |

Check the frozen pilot inputs and local processor with the existing preflight:

```bash
.venv/bin/python scripts/train_sft.py --check-processor \
  --config artifacts/scalecua50-five-domain-reasoning/training-config.json
```

On a CPU host, the accepted export, dependency, and processor checks should pass. The overall preflight exits 2 when CUDA is unavailable. Keep new pilot logs, input hashes, and checkpoints in a unique directory under `artifacts/`, and link retained evidence from the run log.

## Local verification

Use Python 3.12 for native CUA-Lite compatibility. Commands run from this directory:

```bash
uv sync --frozen --extra test --extra sft --extra data --extra native-check
uv run --no-sync python -m pytest -q
```

Native integration tests require the pinned CUA-Lite source and local Qwen processor assets:

```bash
git clone https://github.com/cua-lite/cua-lite.git .upstream/cua-lite
git -C .upstream/cua-lite checkout 2af69268c0573f4c12aac391cc03125e6d5c7974
git clone https://github.com/xlang-ai/OSWorld.git .upstream/OSWorld
git -C .upstream/OSWorld checkout 044bc33901cb893808e3f91ebc9a17ed8e54b44c
G1_RUN_NATIVE_TESTS=1 uv run --no-sync python -m pytest -q
```

The existing `Qwen3.5-4B/` directory contains local weights/processor files and is excluded from Git. Native tests execute the real processor and adapter with synthetic images and fixture server/VM responses. They do not establish model or benchmark performance.

## G0 compatibility

G0's portable implementation is available. Its release gate remains open. See [the original specification](G1_SPEC.md), [progress](docs/status.md), and [verification report](reports/implementation.md).

```bash
python scripts/budget.py summary
python scripts/eval.py validate-splits --tasks data/manifests/tasks.jsonl
python scripts/doctor.py --config configs/runtime/g0.json
python scripts/prepare_compatibility.py --output artifacts/g0-compatibility
python scripts/train_sft.py --config configs/sft/g0.json
python scripts/check_g0.py
```

Use `.venv/bin/python` or activate the environment. `prepare_compatibility` requires a **new** output directory. It generates two labeled synthetic image/action diagnostics through the native CUA renderer and real processor. They are permitted only for G0 optimizer compatibility; their adapters are ineligible for S0/candidate release. Real SFT data must separately pass the provenance/lineage audit and frozen exclusions.

Doctor, training preflight, and G0 checker deliberately exit 2 on unmet prerequisites. They do not provision paid resources. The shipped runtime config has no VM disk/hash; the local host has no CUDA/KVM. `release/g0.json` records the current failed acceptance checks.

After an authorized cloud host is prepared, the independent development task is:

```bash
python scripts/smoke.py --config configs/runtime/g0.json \
  --tasks data/manifests/tasks.jsonl --task-id g1-dev-note-20261026 \
  --run-id g0-real-smoke-001
```

All 369 official task IDs stay reserved for final evaluation. The independent development task uses the official evaluator implementation without reusing a final task. Scope stays unfrozen until actual throughput and provider costs support full or 50-task evaluation.

## Working documents

- [Runtime and cloud prerequisites](docs/stack-runtime.md)
- [Evaluation protocol and commands](docs/protocol.md)
- [Conservative source/lineage review](docs/lineage-review.md)
- [Data audit and export](docs/data-audit.md)
- [Training, masking and resume](docs/training.md)
- [Rental proposal](docs/cloud-options.md)
- [Agent execution contract](docs/DELEGATION.md)

Do not treat the $300 project cap as paid-job authorization. A quoted bounded batch, resource timeout/teardown, and W7 reservation are required before spending. Keep checkpoints/screenshots/raw traces in artifact storage; retain hashes and evidence manifests here.
