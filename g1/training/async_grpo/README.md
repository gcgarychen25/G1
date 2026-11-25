# Async GRPO

Planned home for the GRPO learner. Consume [policy rollouts](../../runtime/rollouts/README.md) grouped by task and initial state. Own group admission, policy staleness limits, reward-to-advantage calculation, policy updates, and the learner state needed for resume. Keep verifier outcomes and worker failures distinguishable.

The first implementation should load an SFT checkpoint, collect one eligible group, apply a verifier-backed update, publish the new policy version, and reload the saved learner state. Add `scripts/train_async_grpo.py` and `configs/async_grpo/` with that cycle.
