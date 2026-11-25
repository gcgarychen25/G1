# Policy rollouts

Planned home for episode collection shared by [async GRPO](../../training/async_grpo/README.md) and other methods that need online samples. A worker loads an identified policy, resets an environment, executes actions through the harness, and returns the trajectory and any verifier outcome.

An episode should identify the policy checkpoint, task, initial state or reset seed, and runtime protocol. Retain generated tokens, behavior-policy log probabilities when requested, and termination or infrastructure status. The consuming trainer owns admission rules, reward interpretation, and update scheduling.

Start with one reproducible rollout group through the existing [runtime runner](../runner.py) or the pinned Lite.OSWorld harness, depending on the environment.
