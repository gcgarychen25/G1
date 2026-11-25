# Paired trace review for Chrome and visual LoRA

The adapters changed the reasoning and actions on the held-out tasks. In this single-rollout pilot, Chrome lost one net solve (3/5 → 2/5), and visual preserved the same single solve (1/5 → 1/5). The visual adapter hit the repetition guard on all five tasks, including the successful VLC stream. [Chrome rewards](../../artifacts/scalecua-chrome25-media25-20261121/execution/chrome-paired-five.csv) · [Visual rewards](../../artifacts/scalecua-chrome25-media25-20261121/execution/visual-paired-five.csv)

## What changed

| Arm | Base → adapter total turns | Median reasoning characters per turn | Repetition-guard stops |
|---|---:|---:|---:|
| Chrome | 43 → 23 | 1,263 → 153 | 1/5 → 1/5 |
| Visual | 39 → 39 | 1,237 → 142 | 2/5 → 5/5 |

The rendered first prompt text matched exactly in all ten pairs. The first complete response differed in all ten. Across the 51 same-index turns where both arms had a response, zero raw responses were character-identical. The first normalized tool call, including coordinates and arguments, differed in nine pairs. Some of those coordinate changes preserved the same opening action, such as clicking the GIMP Background layer. The archived bundles omit screenshots, so the first prompt text match cannot establish pixel-identical initial observations. Beyond each divergence, equal turn numbers often correspond to different desktop states.

| Task | Reward, base → LoRA | Behavior observed in the traces |
|---|---:|---|
| Reopen closed Chrome tab | 0 → 1 | The base navigated History and declared success. LoRA used Ctrl+Shift+T immediately and passed in two turns. |
| Chrome light mode | 0 → 0 | The base opened Settings through menus. LoRA opened the Appearance URL directly. Both attempted the Light option and received zero. |
| Chrome Safe Browsing | 1 → 1 | LoRA opened the Security settings URL directly and applied Enhanced protection in three turns, versus six for the base. |
| DOJ Civil Division forms | 1 → 0 | The base navigated through Resources → Forms and reached a state the verifier accepted before the loop guard. LoRA used site search, clicked a result twice, and declared success with reward zero. |
| United baggage calculator | 1 → 0 | The base found the calculator via Help → Baggage. LoRA went to a Bags page and repeated the same scroll until the loop guard fired. |
| Green GIMP background | 0 → 0 | The base got stuck in the Layer menu. LoRA tried Bucket Fill and a color picker, then repeatedly clicked the tool. |
| Center the yellow triangle | 0 → 0 | The base tried one drag and saved. LoRA kept cycling a shortcut and the same drag until the loop guard fired. |
| Play local video in VLC | 0 → 0 | The base got stuck in the Open File dialog. LoRA repeatedly single-clicked the desktop video icon. |
| VLC network stream | 1 → 1 | Both used Media → Open Network Stream and entered the URL. The base terminated after playback. LoRA repeated waits until the loop guard fired, and the verifier still awarded full credit. |
| Document-guided image edit | 0 → 0 | The base opened the instruction document before a malformed tool call. LoRA generated 42 copies of Ctrl+Alt+T in its first response. The loop guard stopped the rollout after that turn. |

## What the traces can explain

- **The adapters learned recognizable properties of the targets.** Median reasoning length in the Chrome and visual training exports was 204 and 190 characters respectively, including turns with no reasoning. Both adapters produced reasoning much closer to those lengths than the base. All 25 terminal targets in each export ended with plain `Done.` The Chrome adapter switched from zero to three response-style stops across the five tasks. The live prompt asks for a structured terminal call. The stop-format mismatch merits an isolated check.
- **The visual evaluation covers different operations.** Training emphasized GIMP resize, crop, export, canvas and layer operations, plus VLC rotation, frame capture and visual effects. The visual held-out set asks for precise object placement, recoloring, local playback, network streaming and a document-guided edit. It tests app-level transfer. The two VLC examples leave transfer to rotation, frame capture and video export unmeasured. Chrome has closer skill coverage, including nine website-navigation demos, and still regressed on two new sites.
- **Seven updates give a plausible training-length hypothesis, with no dose-response evidence.** Each adapter saw 25 successful demonstrations in one pass. The observed style shift and new action routes show that the resulting weights changed behavior. The held-out runs use only the final step-7 checkpoints. Losses across updates also come from different examples. These observations cannot establish how additional epochs would affect success, or isolate training duration from task coverage or output format.
- **The most informative comparison would control the task skill and the checkpoint.** Keep these ten tasks as a regression set. Add a fresh skill-matched set with novel assets, such as resize, crop, rotation and frame export. Compare the existing checkpoints under the same inference runtime on both sets before spending more GPU time. Pin the evaluated endpoint and report paired results across resets. The Chrome base and adapter workers used different cuDNN versions after the adapter merge setup. Visual matched the logged cuDNN, PyTorch and Transformers versions.

## Evidence

For each task, the review used `01_prompt.txt`, `02_response.txt`, `03_actions.json`, `04_results.json` and the rollout summary from the four archived bundles. Reasoning length is the number of characters before the first `</think>` in `02_response.txt`. Tool call equality uses normalized names and arguments with generated call IDs removed. Loop stops come from the final environment result. The numerical comparisons are descriptive for these rollouts.

[Chrome base archive](../../artifacts/scalecua-chrome25-media25-20261121/execution/eval-base/results.tar.gz) · [Chrome step 7 archive](../../artifacts/scalecua-chrome25-media25-20261121/execution/eval-chrome-step7/results.tar.gz) · [Visual base archive](../../artifacts/scalecua-chrome25-media25-20261121/execution/visual-eval-base/results.tar.gz) · [Visual step 7 archive](../../artifacts/scalecua-chrome25-media25-20261121/execution/visual-eval-step7/results.tar.gz) · [Training task catalog](../../artifacts/scalecua-chrome25-media25-20261121/task-catalog.md)
