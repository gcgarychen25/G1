# Supervised fine-tuning

Target home for the supervised trainer, its recipe validation, token masking, trajectory batching, and resume state. It consumes audited, rendered demonstrations and emits a checkpoint with its model, recipe, and export identities.

The current implementation lives one level up in [runner.py](../runner.py), [data.py](../data.py), [trajectory.py](../trajectory.py), and [config.py](../config.py). The active entry point is [train_sft.py](../../../scripts/train_sft.py) with recipes under [configs/sft](../../../configs/sft/). Move modules into this directory when the import paths and existing pilot bundle can be checked together.
