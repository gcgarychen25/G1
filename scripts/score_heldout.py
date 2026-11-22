#!/usr/bin/env python3
"""Compute a hash-bound held-out loss report for a trained LoRA adapter."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from g1.contracts import ContractError, hash_config, hash_file, load_config, write_json
from g1.training.config import model_source
from g1.training.data import ActionCollator, load_examples
from g1.training.runner import directory_hash
from g1.training.trajectory import group_trajectories


def trajectory_loss(model, collator, trajectory):
    """Mirror the trainer's trajectory-balanced objective without backward."""
    import torch
    denominator = trajectory["supervised_tokens"]
    if type(denominator) is not int or denominator <= 0:
        raise ContractError("Held-out trajectory has invalid supervised token count")
    total = 0.0
    device = next(model.parameters()).device
    for row in trajectory["steps"]:
        batch = collator([row])
        tokens = int((batch["labels"] != -100).sum().item())
        if tokens != row["supervised_tokens"]:
            raise ContractError("Held-out supervised token count drifted from the export")
        batch = {key: (value.to(device) if torch.is_tensor(value) else value)
                 for key, value in batch.items()}
        with torch.no_grad():
            loss = model(**batch).loss
        if loss.ndim or not torch.isfinite(loss).item():
            raise ContractError("Nonfinite held-out loss")
        total += float(loss.item()) * tokens / denominator
    return total


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, help="Completed pilot run directory")
    parser.add_argument("--checkpoint", help="Adapter directory; defaults to run.checkpoint_uri")
    parser.add_argument("--export", required=True, help="Held-out native JSONL export")
    parser.add_argument("--export-metadata", required=True, help="Held-out export manifest")
    parser.add_argument("--max-trajectories", type=int, default=0)
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    try:
        run_path = Path(args.run)
        run = load_config(run_path / "run.json")
        config = load_config(run_path / "config.json")
        train_metadata = load_config(run_path / "export-metadata.json")
        checkpoint = Path(args.checkpoint or run.get("checkpoint_uri") or "")
        if not checkpoint.is_dir():
            raise ContractError("Held-out scorer requires an adapter checkpoint directory")
        if run.get("status") != "PASS" or run.get("execution_mode") != "real":
            raise ContractError("Held-out scorer requires a successful real pilot run")
        if run.get("config_hash") != hash_config(config):
            raise ContractError("Pilot config hash differs from run.json")
        checkpoint_hash = directory_hash(checkpoint)
        if run.get("checkpoint_hash") != checkpoint_hash:
            raise ContractError("Held-out checkpoint hash differs from run.json")

        export = Path(args.export)
        metadata = load_config(args.export_metadata)
        if metadata.get("export_hash") != hash_file(export):
            raise ContractError("Held-out export hash differs from its sidecar")
        renderer_hash = train_metadata["protocol"]["renderer_config_hash"]
        if metadata.get("protocol", {}).get("renderer_config_hash") != renderer_hash:
            raise ContractError("Held-out export uses a different rendering protocol")
        if metadata.get("processor_revision") != config["model_revision"]:
            raise ContractError("Held-out export processor revision differs from the student")
        if metadata.get("protocol", {}).get("max_sequence_length") != config["max_length"]:
            raise ContractError("Held-out export max_sequence_length differs from the recipe")
        if config.get("loss_objective") != "mean_trajectories(mean_assistant_tokens_within_trajectory)":
            raise ContractError("Held-out scorer supports only the recorded trajectory-balanced objective")

        selection_name = metadata.get("selected_manifest_path")
        if not isinstance(selection_name, str) or Path(selection_name).name != selection_name:
            raise ContractError("Held-out export is missing its selected trajectory manifest")
        selection_path = export.parent / selection_name
        if metadata.get("selected_manifest_hash") != hash_file(selection_path):
            raise ContractError("Held-out selection manifest hash mismatch")
        selection = load_config(selection_path)
        selected = selection.get("selected")
        if not isinstance(selected, list) or not selected:
            raise ContractError("Held-out selection manifest is empty")
        by_id = {}
        for row in selected:
            trajectory_id = row.get("trajectory_id") if isinstance(row, dict) else None
            if not isinstance(trajectory_id, str) or not trajectory_id:
                raise ContractError("Held-out selection row is missing trajectory_id")
            if trajectory_id in by_id:
                raise ContractError("Held-out selection has duplicate trajectory IDs")
            by_id[trajectory_id] = row

        rows = load_examples(export)
        groups = group_trajectories(rows)
        if args.max_trajectories:
            if args.max_trajectories < 1:
                raise ContractError("max_trajectories must be positive")
            groups = groups[:args.max_trajectories]
        if not groups:
            raise ContractError("Held-out export has no trajectories")

        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor
        from peft import PeftModel
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise ContractError("Held-out scorer requires a BF16-capable CUDA device")
        processor = AutoProcessor.from_pretrained(
            model_source(config), revision=config["model_revision"], trust_remote_code=False,
            local_files_only=config.get("local_files_only", False))
        collator = ActionCollator(processor, config["max_length"])
        base = AutoModelForImageTextToText.from_pretrained(
            model_source(config), revision=config["model_revision"], torch_dtype=torch.bfloat16,
            trust_remote_code=False, local_files_only=config.get("local_files_only", False),
            attn_implementation="eager")
        base.config.use_cache = False
        model = PeftModel.from_pretrained(base, checkpoint, is_trainable=False)
        model.eval()

        losses = [trajectory_loss(model, collator, trajectory) for trajectory in groups]
        trajectory_ids = [trajectory["trajectory_id"] for trajectory in groups]
        task_ids, parent_ids = set(), set()
        for trajectory_id in trajectory_ids:
            row = by_id.get(trajectory_id)
            if row is None:
                raise ContractError(f"Held-out trajectory missing from selection: {trajectory_id}")
            task_ids.add(row["task_id"])
            if row.get("parent_id"):
                parent_ids.add(row["parent_id"])
        report = {
            "schema_version": 1, "status": "PASS", "execution_mode": "real",
            "synthetic_input": False, "training_eligible": True,
            "loss": sum(losses) / len(losses),
            "loss_objective": config["loss_objective"], "max_length": config["max_length"],
            "trajectory_ids": trajectory_ids, "task_ids": sorted(task_ids), "parent_ids": sorted(parent_ids),
            "trajectories": len(trajectory_ids), "turns": sum(len(t["steps"]) for t in groups),
            "supervised_tokens": sum(t["supervised_tokens"] for t in groups),
            "export_path": str(export), "export_hash": hash_file(export),
            "selection_path": str(selection_path), "selection_hash": hash_file(selection_path),
            "renderer_config_hash": renderer_hash, "model_revision": config["model_revision"],
            "checkpoint_path": str(checkpoint), "checkpoint_hash": checkpoint_hash,
            "run_path": str(run_path), "run_hash": hash_file(run_path / "run.json"),
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        write_json(args.output, report)
        print(json.dumps({"status": "PASS", "loss": report["loss"],
                          "trajectories": report["trajectories"],
                          "turns": report["turns"]}, sort_keys=True))
        return 0
    except (ContractError, OSError, ImportError, ValueError) as exc:
        print(f"score_heldout: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
