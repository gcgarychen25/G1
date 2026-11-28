# W7 revised-source and native-rendering handoff

Completed 2026-11-02. Authority: the revised G1 project spec dated 2026-11-01. No paid execution.

Files changed:

- `g1/data/native.py`: preserve upstream renderer; validate explicit teacher/student reasoning choices, source resolution, latest-image policy, source observation timing, full text-history window, reasoning preservation, image placeholder counts and native response-token decoding. Use upstream prompt-ID plus response-ID concatenation, preserving final empty-reasoning targets.
- `g1/data/export.py`: narrowly propagate `response_tokens` and `tokenization` to existing exports, as authorized by root.
- `configs/data/renderer.paper-reasoning.json`, `renderer.paper-action-only.json`: pinned native high-resolution, latest-image, full-text settings; independent teacher/student fields with supported pairing required. History limit 100 and maximum 32,768 tokens fail rather than truncate.
- `tests/data/test_native_contract.py`, `test_native_integration.py`: configuration rejection, source mutation prevention, actual reasoning/action ablation, historical feedback/reasoning, no future screenshots, resolution/history rejection, real-shard rendering and all three training-collator masks.
- `docs/G1_SOURCE_AUDIT.md`: source pins, exact shard cohort, source filtering/selection, reasoning decision, measured evidence, paper/public checkpoint/evaluation mismatch and lineage risks.

W1 owns the matching `ActionCollator` implementation; W2 owns new ScaleCUA selection/export. Both were notified of the exact token contract before validation.

## Verified interface

`NativeRenderer(config).render(canonical_row)` accepts decoded PIL `images`, canonical `messages`, and `metadata`. It returns the prior prompt/response/images/image_indices fields plus:

- `tokenization="native_prompt_response_concat_v1"`, `response_tokens: list[int]` from upstream `agent_step_to_rl_step`;
- `prompt_tokens`, `supervised_tokens` (the latter is response ID count);
- `source_turn_index`, `teacher_reasoning`, `student_thinking`, `reasoning_characters`;
- `source_image_sizes`, `processed_image_sizes`.

Upstream `lite/train/rollout/core/segmenter.py` concatenates processor prompt IDs and response IDs. Re-tokenizing a concatenated string was not equivalent for the real empty-reasoning terminal newline. The current contract keeps all source text and all terminal targets. New export paths must retain both token fields; old unmarked exports retain their existing strict collator behavior.

## Evidence and commands actually run

- Public GitHub/HF API calls saved in `artifacts/source-audit-20261101/`. Current CUA main equals clean existing pin `2af69268c0573f4c12aac391cc03125e6d5c7974`.
- Dataset revision `40c2acc496df283f175929313686255b2baa6869`: exact GPT-5.5 train cohort has 745 shards totaling 64,189,206,240 bytes. Downloaded only shard 24 (20.8MB, all eight rows excluded) and shard 0 (32.2MB, 55/59 source-eligible rows). Hashes and exact paths are in the source audit.
- `.venv/bin/python -m pytest -q tests/data/test_native_contract.py`: **7 passed**.
- `.venv/bin/python -m py_compile g1/data/native.py tests/data/test_native_contract.py tests/data/test_native_integration.py`: completed successfully.
- Actual bounded full data suite: environment variables below, Python `pytest.main(['-q', 'tests/data'])` under a 240-second SIGALRM and faulthandler, stdout/stderr retained in `artifacts/source-audit-20261101/native-tests.log`: **59 passed in 28.37s**, exit 0.

```bash
G1_RUN_NATIVE_TESTS=1
G1_SOURCE_SHARD=artifacts/source-audit-20261101/shard-00000-of-00745.parquet
G1_SOURCE_RENDER_REPORT=artifacts/source-audit-20261101/real-row-rendering.json
```

Equivalent replay: set the three variables above and run `.venv/bin/python -m pytest -q tests/data`.

Actual row 0 has three native targets and screenshots. Prompt tokens: 3212/3361/3485; supervised tokens: 135/104/7; teacher reasoning: 182/206/0 characters. Native source resolution 1920×1080 becomes 1920×1088. All three targets passed the real W1 collator with exact prompt masks, including the final `Done.`. `real-row-rendering.json` includes source/configuration hashes and rendered text/IDs; it explicitly records `model_forward_performed=false`.

## Limits and next step

Reasoning-inclusive native conversion is verified on one successful real trajectory and synthetic failure-mode fixtures. There was no model forward/backward, LoRA update, generated-action test, environment execution, or benchmark run. The corpus-wide reasoning/quality distribution and seeded 5,000-record selection remain W2/run-time work.

The paper's 332 evaluation tasks do not match the current 328-task scored catalog. The source task IDs encode official OSWorld parent families; distinct generated IDs are not evidence of family independence. Main training needs explicit overlap/evaluation policy and qualified external-paper reporting. Do not reapply the superseded blanket ban to silently create a different corpus, and do not claim the public action-only full-SFT checkpoint reproduces 44.8%.
