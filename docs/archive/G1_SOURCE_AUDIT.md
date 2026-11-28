# G1 source audit — revised 2026-11-01 experiment

Audited 2026-11-01–02. This supersedes the earlier mixed-corpus data proposal. It records source inspection and conversion evidence, not a trained model or a completed benchmark. No paid jobs were started.

## Decision

Use the released GPT-5.5 **reasoning-inclusive** condition as the primary G1 recipe. The canonical source contains public, prompt-controlled teacher explanations in `reasoning_content`; the pinned Qwen adapter and tokenizer can supervise that field natively. Use `configs/data/renderer.paper-reasoning.json`. Keep `renderer.paper-action-only.json` as a named ablation/fallback, never silently switch modes. The two files separately record teacher supervision (`include`/`omit`) and student thinking (`true`/`false`). The upstream tokenizer currently supports these paired modes; unsupported cross-pairings fail explicitly.

This establishes a usable rendering condition, **not exact paper reproduction**. Dataset selection, source-family overlap, the evaluation task inventory, LoRA versus full SFT, dependency versions, and the actual trained checkpoint remain separate comparison requirements. The paper's 44.8% is an external reference; it is not the public checkpoint's measured score.

## Immutable sources

| Artifact | Inspected identity | Evidence |
|---|---|---|
| CUA-Lite checkout and current GitHub main | `2af69268c0573f4c12aac391cc03125e6d5c7974` | Clean local checkout; GitHub commit API matched it. No upstream update needed. |
| `cua-lite/Lite.ScaleCUA` | `40c2acc496df283f175929313686255b2baa6869` | HF API and exact-revision tree; 745 GPT-5.5 training shards. |
| Qwen3.5-4B processor/base | `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a` | Existing local checkpoint `revision.txt`; renderer verifies this before loading. |
| Public full-SFT checkpoint | `63645de586446075b14e9ad7c34e2528e8075fac` | HF model API; model card fetched at that revision. Weights not downloaded or evaluated. |
| Paper | arXiv `2610.26071v1` | §4.1 and Appendix G. |

Public sources: [CUA-Lite pinned tree](https://github.com/cua-lite/cua-lite/tree/2af69268c0573f4c12aac391cc03125e6d5c7974), [exact dataset tree](https://huggingface.co/datasets/cua-lite/Lite.ScaleCUA/tree/40c2acc496df283f175929313686255b2baa6869), [public checkpoint card](https://huggingface.co/OnAnOrange/CUA-Lite-Qwen3.5-4B-ScaleCUA-gpt5_5-epoch2-public/blob/63645de586446075b14e9ad7c34e2528e8075fac/README.md), [paper](https://arxiv.org/html/2610.26071v1).

Read-only HTTP responses and downloaded shard evidence are retained locally in `artifacts/source-audit-20261101/`: `dataset.json`, `current_cua.json`, `checkpoint.json`, `gpt55-tree.json`, source cards, shard statistics, and rendering evidence. Artifacts are ignored by Git; their identities are recorded here so they can be retrieved again.

## Exact data selection

Allow only `desktop/use/train/desktop.use.train.gpt5_5/shard-00000-of-00745.parquet` through `shard-00744-of-00745.parquet` at the pinned dataset revision. The exact tree totals **64,189,206,240 bytes**. This is a download footprint, not a training-size measurement. `cua-lite/ScaleCUA` is a different corpus. The HF `train` split alone is insufficient: the release puts named `rl` variants under a directory containing `train` too.

The upstream desktop campaign uses seed **42** and the filter:

```python
not metadata.others.get("exclude_reason") and (metadata.others.get("episode_return") or 0) > 0.5
```

Its exporter filters first, then uses `datasets.Dataset.shuffle(seed=42)`, walks that order, and replenishes conversion failures until 5,000 **converted trajectory records** survive. Do not replace this with Python `random.shuffle` or a differently ordered file walk and call the selection identical. Record every candidate's source shard, row number, task ID, trajectory identity, content hashes, exclusion/conversion result, selected IDs, duplicate policy, and step count. The same seed does not guarantee identical selection if conversion policies differ. G1's additional validation rejects rather than truncates oversized samples and must be reported as a selection difference if it rejects any candidates. [Upstream campaign and selection code](https://github.com/cua-lite/cua-lite/blob/2af69268c0573f4c12aac391cc03125e6d5c7974/devs/exps/train/desktop/README.md), [exporter](https://github.com/cua-lite/cua-lite/blob/2af69268c0573f4c12aac391cc03125e6d5c7974/lite/train/export/export_sft.py).

`episode_return` is logged from accumulated environment step rewards; it is not a model's written success assertion. The environment evaluates task state through its verifier. The released score is source-provided evidence, not an independently replayed reward. The specified `>0.5` criterion should remain explicit because a graded verifier can supply partial credit; it is not universally synonymous with reward exactly 1.

Actual parquet schema is `images: list<struct<bytes: binary, path: string>>`, `messages: string(JSON array)`, `metadata: string(JSON object)`. Decode embedded image bytes before calling `NativeRenderer`. Canonical calls use `{id,type,function:{name,arguments}}`; screenshot references are explicit content indices; coordinates are normalized integers in `[0,1000]`. Preserve tool-result feedback and source metadata; never expose oracle/evaluator metadata as prompt text.

Observed source metadata uses `others.model_id="gpt-5.5"`, `env_id="lite.scalecua"`, `agent_id="gpt.teacher"`, and `source_split="generated_tasks"`, not literal `train`. The exact shard path and source task ID establish the training cohort. The dataset card labels its license `other`; this audit does not establish redistribution rights or replace the source terms. Source collection commits can contain `-dirty`; the immutable HF revision pins the released bytes, but does not prove collection used a clean commit.

## Reasoning and screenshots

GPT-5.5 was prompted to produce a visible `Thought:` explanation. Before publication, upstream `devs/data/internalize_cot.py` moved `inline_reasoning` parts into canonical `reasoning_content`, preserving other content and tool calls. These are released teacher explanations, not an extraction of private hidden reasoning. The Qwen adapter renders actions as native XML `computer_use` calls. The tokenizer strips `reasoning_content` when `enable_thinking=false`; changing only that flag therefore changes supervision as well as the generation prefix. [Internalization code](https://github.com/cua-lite/cua-lite/blob/2af69268c0573f4c12aac391cc03125e6d5c7974/devs/data/internalize_cot.py), [native tokenizer](https://github.com/cua-lite/cua-lite/blob/2af69268c0573f4c12aac391cc03125e6d5c7974/lite/train/export/sft_tokenize.py).

G1 uses the official `desktop.use.highr.i1.reasoning` settings: native 1920×1080 observations, `image_max=1`, `fold_size=1`, `history_n=100`, thinking enabled. Native smart resizing produces **1920×1088**, which must be recorded instead of pretending those are unchanged pixels. Old screenshots become collapse markers while past text/actions/reasoning remain. `history_n=100` preserves full history only for trajectories within that window; G1 rejects longer ones under this recipe. [Pinned profile](https://github.com/cua-lite/cua-lite/blob/2af69268c0573f4c12aac391cc03125e6d5c7974/devs/exps/train/desktop/configs/qwen3_5/desktop.use.highr.i1.reasoning.yaml).

`NativeRenderer` continues to call upstream canonical validators, `adapter.unroll`, native turn helpers, and `agent_step_to_rl_step`. Added checks verify source resolution, explicit thinking/supervision agreement, exact reasoning preservation, full historical reasoning, latest eligible image, no future-image references, image-placeholder count, native prompt/response token boundaries, and nonempty supervised tokens. A real source terminal target exposed a necessary boundary correction: the native prompt ends in `<think>\n`, while the empty-reasoning terminal response starts with `\n</think>`. Re-tokenizing their concatenated strings merges the two newlines into one BPE token, breaking the original strict-prefix assumption. G1 now follows upstream `lite/train/rollout/core/segmenter.py`: process the prompt and its images once, then append the separately encoded native `response_tokens`. Export rows declare `tokenization="native_prompt_response_concat_v1"`. The collator checks those response IDs against both encoding and exact decoding, masks all prompt IDs, and supervises every appended response ID. The terminal target is retained; no teacher text is removed and no whitespace is shifted across the text boundary. [Native segmenter](https://github.com/cua-lite/cua-lite/blob/2af69268c0573f4c12aac391cc03125e6d5c7974/lite/train/rollout/core/segmenter.py). No prompt or action template was copied. Blank terminal reasoning is preserved when the source terminal reply has none. Sequence length is capped at 32,768 for this G1 profile with failure, never silent truncation; this is an explicit G1 resource constraint, not a published paper hyperparameter.

## Actual bounded source inspection

| Shard | Bytes | SHA256 | Observed rows |
|---|---:|---|---|
| `shard-00024-of-00745.parquet` | 20,794,064 | `585ff16d009bd57d69f9bbefe478c9f662534c41d973f4135729e784d1b9086a` | 8; all excluded by source quality tags. It was the smallest file, not a valid smoke sample. |
| `shard-00000-of-00745.parquet` | 32,236,714 | `471d291c8321e334d934f3945d18b2918ea47df70cc516fdb81fb093760ee0ac` | 59; 55 pass source success/exclusion filter, carrying 187 assistant turns. |

The hashes match the HF LFS SHA256s from the pinned tree. Source row 0 is `scalecua_osworld_train_chrome_030eeff7_b492_4218_b312_701ec99ee0cc_task_verify_0`: reward 1.0, no exclusion, terminated, not truncated, three 1920×1080 images, three assistant targets, and two nonempty teacher explanations. The final `Done.` target has no reasoning. This row is suitable for conversion/optimizer plumbing diagnostics; it is not evidence of generalization or an approved main-run training/evaluation split.

## Paper, public checkpoint, and evaluation drift

The paper reports 5,000 successful GPT-5.5 trajectories, two full-SFT epochs, batch 32 trajectories, output-token loss, one latest screenshot and full text history; desktop evaluation averages three temperature-zero runs on 332 tasks. Reference scores are 22.6% base, 37.2% action-only SFT, and 44.8% reasoning-inclusive SFT. Reported hardware is eight A100s; no verified wall-clock duration is supplied. These are external published results, not G1 measurements. [Paper §4.1 / Appendix G](https://arxiv.org/html/2610.26071v1#S4.SS1).

The separate public checkpoint card instead describes action-only training, 5,000 trajectories / 42,427 steps, two completed epochs / 312 updates, eight H200s, 1280×720 requested screenshots (~1280×704 processed), history 50 and up to four images. It reports no downstream benchmark score. Its export used Transformers 5.6.0 and CUA revision `47deef05c5525d98fcb79399c6c33215925e4479`; current G1 uses Transformers 5.3.0 and the later CUA pin above. Treat these as protocol/dependency differences, not interchangeable reference checkpoints. [Public card](https://huggingface.co/OnAnOrange/CUA-Lite-Qwen3.5-4B-ScaleCUA-gpt5_5-epoch2-public/blob/63645de586446075b14e9ad7c34e2528e8075fac/README.md).

Current CUA `lite.osworld/data/catalog.lock.json` records **369 total, 41 excluded, 328 scored**, eval JSONL SHA256 `c6fea2868e34d46f65d4d1c590bbd03366be52e4b7dbb75faca722b1b9ee3937`. Exclusions are 29 infeasible, eight Google-auth, two live-site drift, one generated-evaluator bug and one trivial color precheck. The current desktop campaign reports a separate 328-task reasoning/high-resolution result of 0.4665. It must not replace or relabel the paper's 0.448/332 reference. An exact historical 332-task manifest was **not verified** during this audit. Do not reconstruct it merely by dropping four exclusion tags. [Catalog lock](https://github.com/cua-lite/cua-lite/blob/2af69268c0573f4c12aac391cc03125e6d5c7974/lite/gym/envs/lite/osworld/data/catalog.lock.json), [current campaign](https://github.com/cua-lite/cua-lite/blob/2af69268c0573f4c12aac391cc03125e6d5c7974/devs/exps/train/desktop/README.md).

ScaleCUA source task IDs encode parent OSWorld UUIDs and generated descendants. Row 0's family UUID `030eeff7-b492-4218-b312-701ec99ee0cc` is an official OSWorld source identity. Thus the older blanket ban on all OSWorld-derived training data conflicts with the requested paper dataset. Do not silently apply it and produce a different corpus, or claim zero family overlap from distinct descendant IDs. Main-run selection needs an explicit source-family overlap inventory and evaluation policy, separately from the diagnostic smoke. The paper comparison remains qualified until this is resolved.

## Executed checks and limits

Public revision/card/tree requests and the two bounded shard downloads completed; no other data corpus or model weights were downloaded. Raw JSON/Parquet inspection verified source fields, successful and excluded records, reasoning availability, source dimensions, and hashes. Portable renderer-configuration tests: **7 passed**.

Final verification: **59 passed in 28.37s**, with all `tests/data` tests enabled, including the actual source row and the real local Qwen processor. All three source targets passed the training collator with exactly `[-100] * prompt_length + response_tokens` labels. Source/processed image dimensions were 1920×1080 / 1920×1088 throughout; step image indices were `[0]`, `[1]`, `[2]`. Prompt-token counts were 3,212 / 3,361 / 3,485; supervised-token counts were 135 / 104 / 7 (**246 total**). Teacher reasoning lengths were 182 / 206 / 0 characters. `artifacts/source-audit-20261101/real-row-rendering.json` records those values, full rendered text, response IDs, source hash, and configuration hash; `native-tests.log` records the passing suite.

Replay after obtaining the verified source shard:

```bash
G1_RUN_NATIVE_TESTS=1 \
G1_SOURCE_SHARD=artifacts/source-audit-20261101/shard-00000-of-00745.parquet \
G1_SOURCE_RENDER_REPORT=artifacts/source-audit-20261101/real-row-rendering.json \
.venv/bin/python -m pytest -q tests/data
```

The executed equivalent used `pytest.main(['-q', 'tests/data'])` inside a 240-second `SIGALRM` wrapper with a 60-second faulthandler trace, and redirected output to `native-tests.log`. The wrapper exited 0. An earlier cold dependency import was interrupted; a bounded import diagnostic subsequently completed in 44.65s. Initial tests exposed (and fixed) a tuple/list comparison in the latest-image guard and the real terminal BPE boundary issue described above. The latter failed-test log and token-boundary probe are preserved beside the passing log.

The source inspection covered 67 rows in two deliberately selected shards, not a random or corpus-wide audit. No model forward, gradient update, generated action, environment reset, or benchmark replay was performed by this source audit. The main 5,000-row sample has not been selected or quality-validated.
