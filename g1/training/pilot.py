"""Require recorded pilot and held-out evidence before a General SFT launch."""
import math
from pathlib import Path

from g1.contracts import ContractError, hash_config, hash_file, load_config


def require_lr_decision(config, metadata):
    if config.get("stage") != "general":
        return {"required": False}
    path = Path(config.get("lr_decision_path", "results/lr-pilot/decision.json"))
    decision = load_config(path)
    if decision.get("accepted") is not True or decision.get("selected_learning_rate") != config["learning_rate"]:
        raise ContractError("General SFT learning rate must match an accepted pilot decision")
    def linked(key):
        value = decision.get(key + "_path")
        if not isinstance(value, str) or not value:
            raise ContractError(f"Pilot decision requires {key} evidence")
        target = Path(value)
        if not target.is_absolute():
            target = path.parent / target
        if hash_file(target) != decision.get(key + "_hash"):
            raise ContractError(f"Pilot decision {key} evidence hash mismatch")
        return target, load_config(target)
    run_path, run = linked("selected_run")
    _, heldout = linked("heldout_report")
    if run.get("status") != "PASS" or run.get("execution_mode") != "real" or run.get("synthetic_input") is not False or run.get("training_eligible") is not True:
        raise ContractError("LR decision requires a successful real-data pilot training run")
    recipe = load_config(run_path.parent / "config.json")
    export = load_config(run_path.parent / "export-metadata.json")
    compatibility = load_config(run_path.parent / "compatibility.json")
    if run.get("config_hash") != hash_config(recipe) or recipe.get("mode") != "real_cua_sft" or recipe.get("stage") not in {"pilot", "overfit"}:
        raise ContractError("Selected LR run is not a hash-bound pilot or overfit recipe")
    for key in ("model_revision", "learning_rate", "lora_rank", "lora_alpha", "lora_target_modules"):
        if recipe.get(key) != config.get(key):
            raise ContractError(f"Selected LR pilot differs in {key}")
    required = ("nonzero_gradient_observed", "finite_loss_observed", "changed_adapter_weights", "adapter_reload_equal", "frozen_base_unchanged", "reload_generated_valid_action")
    if compatibility.get("execution_mode") != "real" or not all(compatibility.get(key) is True for key in required):
        raise ContractError("Pilot acceptance evidence is incomplete")
    renderer_hash = metadata["protocol"]["renderer_config_hash"]
    if export.get("protocol", {}).get("renderer_config_hash") != renderer_hash or heldout.get("renderer_config_hash") != renderer_hash:
        raise ContractError("LR pilot and held-out diagnostic use a different rendering protocol")
    loss = heldout.get("loss")
    if heldout.get("status") != "PASS" or heldout.get("execution_mode") != "real" or type(loss) not in (int, float) or not math.isfinite(loss) or loss < 0:
        raise ContractError("Finite real held-out diagnostic loss is required")
    ids = heldout.get("trajectory_ids")
    if not isinstance(ids, list) or not ids or len(set(ids)) != len(ids) or set(ids) & set(export.get("selected_trajectory_ids", [])):
        raise ContractError("Held-out trajectories must be distinct from the selected pilot training data")
    if heldout.get("model_revision") != config["model_revision"] or heldout.get("checkpoint_hash") != run.get("checkpoint_hash") or not run.get("checkpoint_hash"):
        raise ContractError("Held-out loss is not bound to the selected pilot checkpoint")
    return {"required": True, "decision_hash": hash_file(path), "selected_run_hash": hash_file(run_path),
            "selected_learning_rate": config["learning_rate"], "heldout_loss": loss,
            "heldout_trajectories": len(ids), "renderer_config_hash": renderer_hash}
