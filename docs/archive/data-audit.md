# Data audit and SFT export

Status: PARTIAL. The audit/export implementation and a real local processor integration test are complete. **No external training corpus is accepted, no real training export exists, and no demonstration quality or leakage-free claim is made.** `data/manifests/train.jsonl` is deliberately empty; `configs/data/recipe.json` has an empty license allowlist.

The candidate source inventory is in [sources.json](../configs/data/sources.json). The [CUA-Lite GUIAct card](https://huggingface.co/datasets/cua-lite/GUIAct) exposes grounding examples; its default card displayed approximately 27.3k rows and 25.7k training rows. The [CUA-Lite OpenCUA card](https://huggingface.co/datasets/cua-lite/OpenCUA) describes desktop workflow trajectories derived from AgentNet, with approximately 22.3k default rows and 21.9k training rows. Both cards reported the license label `other`; this label is insufficient for approval. Counts are rounded card observations from 2026-10-25, not downloaded or deduplicated dataset counts. ScaleCUA card retrieval returned HTTP 429. Exact dataset revisions, complete source terms, lineage, image/action quality, and disk sizes remain unverified. No dataset downloads or teacher calls were made.

The proposed initial mixture is at most 256 trajectories, balanced 50% grounding and 50% workflow. This is a recipe to evaluate, not an established optimum. Selection uses seed 20261025 and deterministic SHA256 ordering. It preserves the requested cohort ratio and does not silently replace a missing cohort. Native token, step, and image counts are computed during export; they are unknown before data is admitted. Repeated image references preserve their exact order.

## Source and split checks

Each training manifest row follows `docs/DELEGATION.md` and adds `source_split`, `data_kind` (`grounding` or `workflow`), `instruction`, `license_review_evidence`, and `lineage_review_evidence`. Optional `trace_row` identifies a row inside JSONL/parquet; it defaults to zero. Exact revisions use commit/content hashes, not mutable branch names. `trace_hash` covers the complete trace file. Native external image paths must equal `image_uris` in order; optional source `image_hashes` enforce the raw bytes. For embedded parquet images use `<trace_uri>#row=<n>&image=<i>` as the corresponding manifest URI.

The portable audit checks file hashes, image decoding, image references, canonical message/action structure, source split, pinned provenance, license review, lineage, outcome status, duplicates, and normalized instruction overlap. Every dev/final manifest record is protected, including operationally excluded tasks. The initial recipe also rejects any source/origin URI or native source metadata naming OSWorld, even under a renamed task ID; this conservatively excludes OSWorld variants as well. A union graph catches indirect ancestry and family overlap across the entire candidate pool. Unknown lineage is quarantined; an explicit empty parent list means reviewed absence of parents. Protected instructions must be available for the overlap check. The heuristic cannot establish absence from pretraining or detect every derived variant.

`eligible_count` means portable checks passed. `accepted_count` additionally requires native CUA validation. Export requires the W2 protocol to be `FROZEN`, its task manifest hash to match, and its final IDs to reference eligible, reviewed tasks. Quarantine is retained in the audit; no malformed row is repaired automatically.

## Native model boundary

The implementation reuses [CUA-Lite's native SFT boundary](https://github.com/cua-lite/cua-lite/blob/2af69268c0573f4c12aac391cc03125e6d5c7974/lite/train/export/sft_tokenize.py) and adapter APIs at commit `2af69268c0573f4c12aac391cc03125e6d5c7974`. It validates canonical rows, loads `LiteSample`, calls `adapter.unroll`, and calls `agent_step_to_rl_step`. It does not invent a prompt template or action conversion. The local Qwen processor is pinned to `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`; its template/tokenizer/preprocessor hashes are retained in the export sidecar.

Actual integration testing found that grounding uses the upstream `FullHistoryProtocol`, which rejects the workflow history parameters. Consequently the recipe applies `history_n=100`, `image_max=4`, and `fold_size=4` only to `use` tasks. Thinking is disabled for both cohorts. The adapter configuration hash includes both common and per-task settings.

Each exported step contains `sample_id`, rendered `prompt`, supervised `response`, ordered `image_paths`, ordered `image_hashes`, provenance, and measured token counts. Processed images use content-addressed PNG filenames. The real processor verifies prefix/full token alignment and image slots, with `add_special_tokens=False` and no truncation. Oversized, empty, or misaligned examples fail loudly. The W4 collator independently checks the same boundary.

The immutable `<output>.manifest.json` sidecar records the export, input manifests, audit, protocol, processor, adapter configuration and CUA revision hashes; selected IDs; cohort counts; and exact supervised/prompt token and image counts. `<output>.audit.json` retains all input decisions. Synthetic test outputs always have `accepted=false`, even when real upstream code and the real processor were used.

## Commands

Run from the repository root. Native integration uses the isolated Python 3.12 environment; core tests also work with Python 3.10. Parquet loading additionally requires `pyarrow`; JSON/JSONL loading does not.

```sh
.venv/bin/python scripts/audit_data.py --output artifacts/data/audit.json
# Expected exit 2 with current empty manifest/draft protocol; no data approved.

G1_RUN_NATIVE_TESTS=1 .venv/bin/python -m pytest -q tests/data tests/contracts
# Executed: exit 0, 61 passed. Synthetic rows; real adapter/processor/collator and parquet loader.
```

After source license/lineage review, staging files, filling the manifest, adding approved licenses, and W2 freezing exclusions:

```sh
.venv/bin/python scripts/audit_data.py --native \
  --protocol configs/eval/protocol.frozen.json \
  --output artifacts/data/audit-reviewed.json
.venv/bin/python scripts/export_sft.py \
  --protocol configs/eval/protocol.frozen.json \
  --output artifacts/sft/train.jsonl
```

Choose new output paths for subsequent runs. Manually inspect a sample of actual screenshots and supervised actions before scaling training. That review has not been performed for an external dataset. Actual SFT and held-out gains remain separate acceptance checks owned by W4/W2.
