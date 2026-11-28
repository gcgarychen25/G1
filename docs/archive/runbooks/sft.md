# Run the other SFT recipes

Run commands from the repository root after [local setup](local-setup.md). The [SFT protocol](../G1_SFT_PROTOCOL.md) describes the data and acceptance requirements.

## Smoke and overfit

Choose the smoke values below, or set `stage=overfit`, `export_dir=artifacts/scalecua-reasoning-overfit`, and `recipe=configs/sft/real_cua_overfit_reasoning.json` with a shard pool containing at least 20 eligible trajectories.

```bash
stage=smoke
shards=artifacts/source-audit-20261101
export_dir=artifacts/real-cua-smoke-v2
recipe=configs/sft/real_cua_smoke.json

if [ ! -d "$export_dir" ]; then
  .venv/bin/python scripts/prepare_scalecua.py \
    --config configs/data/scalecua.reasoning.json --shard-root "$shards" \
    --stage "$stage" --output "$export_dir"
fi
.venv/bin/python scripts/train_sft.py --config "$recipe" --check-processor
```

After preflight passes on the reserved BF16 CUDA host, use the recipe with its matching W4 ledger entry.

```bash
.venv/bin/python scripts/train_sft.py --config "$recipe" --execute
```

## LR pilot and General SFT

The [LR pilot plan](../plans/2026-11-20-reasoning-lora-paper-parity.md#phase-3--lora-recipe-and-lr-pilot) specifies the 100-trace selection, candidate recipes, and family-disjoint validation export. Supply those inputs and use a unique run ID, job ID, and W4 reservation per candidate.

```bash
shards='<verified Lite.ScaleCUA shard root>'
.venv/bin/python scripts/prepare_scalecua.py \
  --config configs/data/scalecua.reasoning.json --shard-root "$shards" \
  --stage manifest_pilot --selection-manifest artifacts/scalecua-pilot100-reasoning/selection.json \
  --output artifacts/scalecua-pilot100-reasoning/native

recipe='<candidate config derived from configs/sft/real_cua_pilot_reasoning.json>'
.venv/bin/python scripts/train_sft.py --config "$recipe" --check-processor &&
  .venv/bin/python scripts/train_sft.py --config "$recipe" --execute

pilot_run='<accepted candidate run directory>'
validation='<family-disjoint validation export directory>'
score_dir=$(mktemp -d artifacts/lr-score.XXXXXX)
.venv/bin/python scripts/score_heldout.py --run "$pilot_run" \
  --export "$validation/train.jsonl" --export-metadata "$validation/train.jsonl.manifest.json" \
  --output "$score_dir/heldout.json"
```

For General SFT, supply the complete 745-shard pool, a frozen held-out inventory, and the reviewed family policy. Record the accepted LR decision and use the winning rate in the General recipe. The [General SFT gates](../G1_SFT_PROTOCOL.md#main-run-contract) describe the required evidence. Run the export command only when building a new export.

```bash
shards='<complete verified Lite.ScaleCUA shard root>'
heldout='<frozen Lite.OSWorld task manifest>'
family_policy='<reject or documented_external_reference_mismatch>'
family_decision='<reviewed family decision Markdown path>'
.venv/bin/python scripts/prepare_scalecua.py \
  --config configs/data/scalecua.reasoning.json --shard-root "$shards" \
  --stage general --output artifacts/scalecua5000/native-reasoning \
  --heldout-manifest "$heldout" --family-overlap-policy "$family_policy" \
  --family-policy-decision "$family_decision"

recipe=configs/sft/real_cua_reasoning_general.json
.venv/bin/python scripts/train_sft.py --config "$recipe" --check-processor &&
  .venv/bin/python scripts/train_sft.py --config "$recipe" --execute
```
