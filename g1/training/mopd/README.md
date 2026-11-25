# MOPD

Planned home for the distillation objective, its record validation, and training state. Specify the objective, required teacher signals, and how teachers are selected before defining the training record. Record teacher revisions and student checkpoint lineage.

Reuse [policy rollouts](../../runtime/rollouts/README.md) if the objective uses student-generated episodes. Keep teacher target generation and loss computation under this method. The first implementation should validate a small batch, run one update, reload the resulting checkpoint, and evaluate it through the shared benchmark path. Add `scripts/train_mopd.py` and `configs/mopd/` with that recipe.
