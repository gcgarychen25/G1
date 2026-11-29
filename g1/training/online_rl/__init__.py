"""Stage 3 Online Multimodal LoRA RL (RLOO-N + TIS + Token-Mean + Frozen-ep2 KL)."""
from g1.training.online_rl.objective import (
    RLObjectiveConfig,
    TurnRLOutput,
    compute_rloo_advantages,
    compute_rloo_tis_turn_loss,
)

__all__ = [
    "RLObjectiveConfig",
    "TurnRLOutput",
    "compute_rloo_advantages",
    "compute_rloo_tis_turn_loss",
]
