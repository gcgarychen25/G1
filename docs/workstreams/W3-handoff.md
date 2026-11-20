# W3 handoff

Status: PARTIAL. All portable initial-milestone data code is implemented. Real pinned native validation, adapter rendering, processor expansion, and W4 collation pass on explicitly synthetic fixtures. No external corpus has been accepted or exported for training.

Owned paths: `g1/data/`, `scripts/audit_data.py`, `scripts/export_sft.py`, `configs/data/`, `tests/data/`, `data/manifests/train.jsonl`, and `docs/data-audit.md`.

Upstream source: CUA-Lite commit `2af69268c0573f4c12aac391cc03125e6d5c7974`, clean local checkout. Processor: local Qwen3.5-4B revision `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`, loaded through Transformers 5.3.0. Native integration ran with torch 2.9.1, Pillow 12.0.0 and the root-managed Python 3.12 environment. No source modifications to CUA-Lite or the Qwen reference directory.

Commands actually executed:

```sh
python3 -m pytest -q tests/contracts tests/data
# exit 0: 57 passed, 1 opt-in native test skipped (before final native integration rerun)
G1_RUN_NATIVE_TESTS=1 .venv/bin/python -m pytest -q tests/data tests/contracts
# final exit 0: 61 passed in 12.42s, including whole-source OSWorld rejection and native JSONL/parquet loading
.venv/bin/python scripts/audit_data.py --output /private/tmp/g1-data-audit-empty-20261026.json
# expected exit 2: empty manifest, no accepted samples, exclusions not frozen
.venv/bin/python scripts/export_sft.py --help
# exit 0
```

An earlier native integration run correctly failed: the grounding adapter rejected workflow-specific history kwargs. The recipe now applies those parameters only to `use`; the successful run above verifies the correction.

Checks covered: missing/corrupt images, source hash drift, malformed actions, duplicate trace rows/IDs, unknown provenance/lineage, transitive dev/final overlap, instruction overlap, stale/draft exclusions, source split, verified-success consistency, deterministic balanced selection/export, immutable outputs, image/hash ordering, synthetic acceptance prohibition, native canonical validation, actual Qwen image/token processing, and exact W4 supervised-token agreement. Fixture renderers do not establish model behavior. The real processor test used generated colored-square screenshots and canonical actions; it is not a real environment rollout or accepted dataset.

Output contract: JSONL with unique per-step `sample_id`, `prompt`, `response`, `image_paths`, `image_hashes`; sidecar `<output>.manifest.json`; audit `<output>.audit.json`. Sidecar `accepted=true` requires native rendering and accepted rows under frozen exclusions; `synthetic=true` always forces `accepted=false`. Hash conventions match W7 and W4.

Data/source audit is documented in [data-audit.md](../data-audit.md). GUIAct/OpenCUA remain candidates because exact dataset revisions, original license terms, lineage, and quality have not been approved. ScaleCUA's source-card request returned 429. Input training manifest remains empty and approved-license list remains empty. All 369 official benchmark IDs in W2's inventory remain protected regardless exclusion status. No leakage-free guarantee is claimed.

Run/artifact IDs: pytest temporary synthetic outputs only; no experiment run IDs. Actual incurred compute/API cost: $0. No paid calls/jobs, model optimization, or dataset downloads.

Remaining dependencies: reviewed source license/provenance and real image/action samples; W2 frozen exclusions/protocol; a manually inspected valid real batch. Next executable step is the audit CLI from `docs/data-audit.md`; it returns exit 2 while inputs remain empty/draft. Native JSON, JSONL row selection, embedded-image parquet loading (pyarrow 24.0.0), and processor paths were exercised on synthetic fixtures.
