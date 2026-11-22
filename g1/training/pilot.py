"""Require recorded pilot and held-out evidence before a General SFT launch."""
import math
import re
from pathlib import Path

from g1.contracts import ContractError, hash_config, hash_file, load_config

_HEX64 = re.compile(r"[0-9a-f]{64}")


def _require_hex64(value, name):
    if not isinstance(value, str) or _HEX64.fullmatch(value) is None:
        raise ContractError(f"{name} must be a 64-character hex digest")


def _linked(decision, decision_path, key):
    value = decision.get(key + "_path")
    if not isinstance(value, str) or not value:
        raise ContractError(f"Pilot decision requires {key} evidence")
    target = Path(value)
    if not target.is_absolute():
        target = decision_path.parent / target
    _require_hex64(decision.get(key + "_hash"), f"{key}_hash")
    if hash_file(target) != decision.get(key + "_hash"):
        raise ContractError(f"Pilot decision {key} evidence hash mismatch")
    return target, load_config(target)


def _pilot_selection(export, run_path, recipe):
    """Load the pilot selection sidecar and return task/family IDs."""
    name = export.get("selected_manifest_path")
    if not isinstance(name, str) or Path(name).name != name:
        raise ContractError("Pilot export is missing its selected trajectory manifest")
    selection_path = run_path.parent / name
    if not selection_path.is_file():
        selection_path = Path(recipe["export_metadata_path"]).parent / name
    _require_hex64(export.get("selected_manifest_hash"), "selected_manifest_hash")
    if hash_file(selection_path) != export["selected_manifest_hash"]:
        raise ContractError("Pilot selected trajectory manifest hash mismatch")
    selection = load_config(selection_path)
    rows = selection.get("selected")
    if not isinstance(rows, list) or not rows:
        raise ContractError("Pilot selected trajectory manifest is empty")
    task_ids = {row.get("task_id") for row in rows if isinstance(row, dict) and row.get("task_id")}
    family_ids = {row.get("parent_id") for row in rows if isinstance(row, dict) and row.get("parent_id")}
    if not task_ids or not family_ids or any(not isinstance(row, dict) or not row.get("parent_id") for row in rows):
        raise ContractError("Pilot selection must record task and family IDs for every row")
    return task_ids, family_ids


def _id_set(report, key):
    values = report.get(key)
    if not isinstance(values, list) or not values or any(not isinstance(x, str) or not x for x in values):
        raise ContractError(f"Held-out report requires nonempty {key}")
    if len(set(values)) != len(values):
        raise ContractError(f"Held-out report has duplicate {key}")
    return set(values)


def require_lr_decision(config, metadata):
    if config.get("stage") != "general":
        return {"required": False}
    path = Path(config.get("lr_decision_path", "results/lr-pilot/decision.json"))
    decision = load_config(path)
    if decision.get("accepted") is not True or decision.get("selected_learning_rate") != config["learning_rate"]:
        raise ContractError("General SFT learning rate must match an accepted pilot decision")

    run_path, run = _linked(decision, path, "selected_run")
    _, heldout = _linked(decision, path, "heldout_report")
    if run.get("status") != "PASS" or run.get("execution_mode") != "real" or run.get("synthetic_input") is not False or run.get("training_eligible") is not True:
        raise ContractError("LR decision requires a successful real-data pilot training run")
    recipe = load_config(run_path.parent / "config.json")
    export = load_config(run_path.parent / "export-metadata.json")
    compatibility = load_config(run_path.parent / "compatibility.json")
    if run.get("config_hash") != hash_config(recipe) or recipe.get("mode") != "real_cua_sft" or recipe.get("stage") not in {"pilot", "overfit"}:
        raise ContractError("Selected LR run is not a hash-bound pilot or overfit recipe")

    for key in ("model_revision", "learning_rate", "max_length", "lora_rank", "lora_alpha",
                "lora_dropout", "loss_objective"):
        if recipe.get(key) != config.get(key):
            raise ContractError(f"Selected LR pilot differs in {key}")
    if set(recipe.get("lora_target_modules") or []) != set(config.get("lora_target_modules") or []):
        raise ContractError("Selected LR pilot differs in lora_target_modules")

    required = ("nonzero_gradient_observed", "finite_loss_observed", "changed_adapter_weights",
                "adapter_reload_equal", "frozen_base_unchanged", "reload_generated_valid_action")
    if compatibility.get("execution_mode") != "real" or not all(compatibility.get(key) is True for key in required):
        raise ContractError("Pilot acceptance evidence is incomplete")

    renderer_hash = metadata["protocol"]["renderer_config_hash"]
    if export.get("protocol", {}).get("renderer_config_hash") != renderer_hash or heldout.get("renderer_config_hash") != renderer_hash:
        raise ContractError("LR pilot and held-out diagnostic use a different rendering protocol")

    if heldout.get("loss_objective") != config["loss_objective"] or heldout.get("max_length") != config["max_length"]:
        raise ContractError("Held-out loss is not bound to the recipe loss objective and max_length")
    loss = heldout.get("loss")
    if heldout.get("status") != "PASS" or heldout.get("execution_mode") != "real" or type(loss) not in (int, float) or not math.isfinite(loss) or loss < 0:
        raise ContractError("Finite real held-out diagnostic loss is required")

    heldout_export_hash = heldout.get("export_hash")
    _require_hex64(heldout_export_hash, "heldout export_hash")
    validation_hash = decision.get("validation_export_hash")
    _require_hex64(validation_hash, "validation_export_hash")
    if heldout_export_hash != validation_hash:
        raise ContractError("Held-out report is not bound to the frozen validation export")
    validation_path = decision.get("validation_export_path")
    if not isinstance(validation_path, str) or not validation_path:
        raise ContractError("LR decision requires validation_export_path")
    validation_target = Path(validation_path)
    if not validation_target.is_absolute():
        validation_target = path.parent / validation_target
    if hash_file(validation_target) != validation_hash:
        raise ContractError("Frozen validation export hash mismatch")

    ids = _id_set(heldout, "trajectory_ids")
    if ids & set(export.get("selected_trajectory_ids", [])):
        raise ContractError("Held-out trajectories must be distinct from the selected pilot training data")

    pilot_task_ids, pilot_families = _pilot_selection(export, run_path, recipe)
    heldout_task_ids = _id_set(heldout, "task_ids")
    heldout_families = _id_set(heldout, "parent_ids")
    if heldout_task_ids & pilot_task_ids:
        raise ContractError("Held-out tasks overlap the pilot training tasks")
    if heldout_families & pilot_families:
        raise ContractError("Held-out task families overlap the pilot training families")

    if heldout.get("model_revision") != config["model_revision"] or heldout.get("checkpoint_hash") != run.get("checkpoint_hash") or not run.get("checkpoint_hash"):
        raise ContractError("Held-out loss is not bound to the selected pilot checkpoint")
    return {"required": True, "decision_hash": hash_file(path), "selected_run_hash": hash_file(run_path),
            "selected_learning_rate": config["learning_rate"], "heldout_loss": loss,
            "heldout_trajectories": len(ids), "heldout_tasks": len(heldout_task_ids),
            "heldout_families": len(heldout_families), "renderer_config_hash": renderer_hash,
            "validation_export_hash": validation_hash}
