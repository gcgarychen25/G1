"""Fail-closed SFT inputs and cloud compatibility preflight."""
import importlib.metadata
import math
import re
from pathlib import Path

from g1.contracts import ContractError, hash_config, hash_file, load_config, read_jsonl
from .data import load_examples

MODEL_REVISION = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"


def validate_config(config):
    if config.get("schema_version") != 1 or config.get("backend") != "transformers_peft":
        raise ContractError("Expected schema_version=1 and backend=transformers_peft")
    if config.get("model_id") != "Qwen/Qwen3.5-4B":
        raise ContractError("Initial SFT recipe is restricted to Qwen/Qwen3.5-4B")
    if not re.fullmatch(r"[0-9a-f]{40}", config.get("model_revision", "")):
        raise ContractError("Pin model_revision to an immutable commit")
    real = config.get("mode") == "real_cua_sft"
    for name in ("max_length", "gradient_accumulation_steps", "save_steps", "lora_rank", "lora_alpha"):
        if type(config.get(name)) is not int or config[name] <= 0:
            raise ContractError(f"{name} must be a positive integer")
    if type(config.get("max_steps")) is not int or not (config["max_steps"] > 0 or real and config["max_steps"] == -1):
        raise ContractError("max_steps must be positive, or -1 for epoch-based real CUA SFT")
    if type(config.get("seed")) is not int or config["seed"] < 0:
        raise ContractError("seed must be a nonnegative integer")
    microbatch = config.get("microbatch_size")
    if type(microbatch) is not int or microbatch <= 0 or not real and microbatch != 1:
        raise ContractError("Only real CUA SFT supports multiple trajectories per microbatch")
    grouping = config.get("trajectory_grouping", "random")
    allow_mbs1_length = real and config.get("stage") == "slora"
    if grouping not in ("random", "length") or grouping == "length" and (not real or (microbatch < 2 and not allow_mbs1_length)):
        raise ContractError("Length grouping requires real CUA SFT with multiple trajectories per microbatch")
    trajectories_per_update = microbatch * config["gradient_accumulation_steps"]
    for name in ("learning_rate", "lora_dropout"):
        value = config.get(name)
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ContractError(f"Invalid {name}")
    if config["learning_rate"] == 0 or config["lora_dropout"] >= 1:
        raise ContractError("Learning rate must be positive; dropout must be below one")
    seconds = config.get("max_seconds")
    if type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds <= 0:
        raise ContractError("max_seconds must be positive and finite")
    targets = config.get("lora_target_modules")
    if not isinstance(targets, list) or not targets or any(not isinstance(x, str) or not x for x in targets):
        raise ContractError("Explicit LoRA target modules required")
    attn_impl = config.get("attn_implementation")
    if attn_impl is not None and attn_impl not in {"sdpa", "flash_attention_2", "eager"}:
        raise ContractError("attn_implementation must be one of sdpa, flash_attention_2, eager")
    if config.get("mode") not in {"compatibility", "s0", "real_cua_sft"}:
        raise ContractError("Unknown SFT mode")
    if real:
        from .acceptance import ALL_TARGETS, ALLOWED_TARGET_SETS
        from .trajectory import VALID_LOSS_OBJECTIVES
        if config["model_revision"] != MODEL_REVISION:
            raise ContractError("Revised-spec SFT must use the pinned Qwen3.5-4B base")
        if config.get("stage") not in {"smoke", "overfit", "pilot", "general", "manifest_pilot", "slora"}:
            raise ContractError("Unknown real CUA SFT stage")
        if config["stage"] == "slora":
            if len(targets) != len(set(targets)) or set(targets) not in ALLOWED_TARGET_SETS.values():
                raise ContractError("S-LoRA stage requires a validated target profile (full12, safe8, or attn_mlp7)")
        elif set(targets) != ALL_TARGETS or len(targets) != len(ALL_TARGETS):
            raise ContractError("Real CUA SFT requires complete hybrid-attention and MLP targets")
        for name in ("num_train_epochs", "expected_trajectories", "generation_max_new_tokens"):
            if type(config.get(name)) is not int or config[name] <= 0:
                raise ContractError(f"{name} must be a positive integer")
        if config["stage"] == "smoke" and (config["expected_trajectories"] not in (1, 2) or config["max_steps"] != config["expected_trajectories"] or trajectories_per_update != 1):
            raise ContractError("Smoke requires one or two trajectories, one optimizer update per trajectory")
        if config["stage"] == "smoke" and config.get("warmup_ratio") != 0:
            raise ContractError("Smoke requires zero warmup so the first update actually changes the adapter")
        if config["stage"] == "overfit" and config["expected_trajectories"] != 20:
            raise ContractError("Overfit diagnostic requires20 trajectories")
        if config["stage"] == "pilot" and config["expected_trajectories"] > 100:
            raise ContractError("LR pilot is limited to100 trajectories; use General for larger training")
        if config["stage"] == "manifest_pilot":
            if (config["num_train_epochs"], config["max_steps"]) != (1, -1):
                raise ContractError("Manifest pilot requires one full epoch")
            early_step = config.get("early_checkpoint_step")
            updates = math.ceil(config["expected_trajectories"] / trajectories_per_update)
            if type(early_step) is not int or not 1 <= early_step <= updates:
                raise ContractError("Manifest pilot requires an early checkpoint within the epoch")
            stop_step = config.get("stop_after_step", updates)
            if type(stop_step) is not int or not 1 <= stop_step <= updates:
                raise ContractError("Pilot stop must be an optimizer update within the epoch")
        if config["stage"] == "general" and (config["expected_trajectories"], config["num_train_epochs"], trajectories_per_update, config["max_steps"]) != (5000, 2, 32, -1):
            raise ContractError("General SFT requires 5000 trajectories, two epochs, global batch32")
        if config.get("loss_objective") not in VALID_LOSS_OBJECTIVES:
            raise ContractError("Explicit trajectory loss objective required")
        workers = config.get("dataloader_num_workers", 0)
        if type(workers) is not int or workers < 0:
            raise ContractError("dataloader_num_workers must be a nonnegative integer")
        if config.get("init_adapter_path") is not None and (not isinstance(config["init_adapter_path"], str) or not config["init_adapter_path"]):
            raise ContractError("init_adapter_path must be a nonempty path string")
        if config.get("require_fast_kernels") is not None and type(config["require_fast_kernels"]) is not bool:
            raise ContractError("require_fast_kernels must be boolean")
        if config.get("skip_reload_generation") is not None and type(config["skip_reload_generation"]) is not bool:
            raise ContractError("skip_reload_generation must be boolean")
        annealing = config.get("domain_annealing")
        if annealing is not None:
            if config.get("stage") != "slora" or grouping != "length":
                raise ContractError("domain_annealing requires stage='slora' with trajectory_grouping='length'")
            if not isinstance(annealing, dict):
                raise ContractError("domain_annealing must be a dict")
            t_doms = annealing.get("target_domains")
            phases = annealing.get("phases")
            if not isinstance(t_doms, list) or not t_doms or any(not isinstance(x, str) or not x for x in t_doms):
                raise ContractError("domain_annealing.target_domains must be a nonempty list of strings")
            if not isinstance(phases, list) or not phases:
                raise ContractError("domain_annealing.phases must be a nonempty list")
            prev_end = 0.0
            for phase in phases:
                if not isinstance(phase, dict):
                    raise ContractError("Each domain_annealing phase must be a dict")
                end_f, ratio = phase.get("end_fraction"), phase.get("target_ratio")
                if type(end_f) not in (int, float) or not math.isfinite(end_f) or not (prev_end < end_f <= 1.0):
                    raise ContractError("domain_annealing phase end_fraction must strictly increase into (0, 1]")
                if type(ratio) not in (int, float) or not math.isfinite(ratio) or not (0.0 <= ratio <= 1.0):
                    raise ContractError("domain_annealing phase target_ratio must lie in [0, 1]")
                prev_end = float(end_f)
            if not math.isclose(prev_end, 1.0, abs_tol=1e-6):
                raise ContractError("Final domain_annealing phase must have end_fraction == 1.0")
        for name in ("adam_beta1", "adam_beta2", "weight_decay", "warmup_ratio", "min_lr_ratio"):
            value = config.get(name)
            if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value < 1:
                raise ContractError(f"Invalid {name}")
        if not re.fullmatch(r"[0-9a-f]{40}", config.get("cua_revision", "")) or not config.get("cua_checkout"):
            raise ContractError("Pinned native CUA parser required")
    for key in ("export_path", "export_metadata_path", "output_dir", "run_id", "ledger_path", "job_id"):
        if not isinstance(config.get(key), str) or not config[key]:
            raise ContractError(f"Missing config field: {key}")
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", config["run_id"]):
        raise ContractError("run_id must be a safe directory name")
    hash_config(config)
    return config


def resume_identity(config, export_hash):
    """Recipe identity survives relocation/new job IDs but forbids data drift."""
    keys = ("backend", "mode", "model_id", "model_revision", "seed", "max_steps",
            "max_length", "microbatch_size", "gradient_accumulation_steps", "learning_rate",
            "lora_rank", "lora_alpha", "lora_dropout", "lora_target_modules")
    recipe = {key: config.get(key) for key in (*keys, "stage", "num_train_epochs", "expected_trajectories",
                                               "loss_objective", "adam_beta1", "adam_beta2", "weight_decay",
                                               "warmup_ratio", "min_lr_ratio", "cua_revision")}
    if config.get("trajectory_grouping") == "length":
        recipe["trajectory_grouping"] = "length"
    if config.get("attn_implementation") is not None:
        recipe["attn_implementation"] = config["attn_implementation"]
    if config.get("init_adapter_path") is not None:
        recipe["init_adapter_path"] = config["init_adapter_path"]
    if config.get("domain_annealing") is not None:
        recipe["domain_annealing"] = config["domain_annealing"]
    return {"schema_version": 1, "export_hash": export_hash, "recipe_hash": hash_config(recipe)}


def accepted_inputs(config):
    meta = load_config(config["export_metadata_path"])
    real = config["mode"] == "real_cua_sft"
    diagnostic = meta.get("input_kind") == "synthetic_compatibility"
    if diagnostic:
        if not (config["mode"] == "compatibility" and meta.get("synthetic_input") is True
                and meta.get("accepted") is False and meta.get("training_eligible") is False
                and meta.get("eligible_for_candidate") is False
                and meta.get("native_renderer") is True):
            raise ContractError("Synthetic compatibility data cannot be used for S0")
    elif meta.get("accepted") is not True or meta.get("synthetic") is True or meta.get("synthetic_input") is True:
        raise ContractError("Export is not accepted for training")
    if real:
        exact = {"input_kind": "real_cua_sft", "dataset_id": "cua-lite/Lite.ScaleCUA",
                 "native_renderer": True, "synthetic_input": False, "training_eligible": True}
        if config.get("stage") == "slora":
            allowed_teachers = {
                "gpt5_5": "desktop/use/train/desktop.use.train.gpt5_5/*",
                "qwen3_8_27b": "desktop/use/train/desktop.use.train.qwen3_8_27b/*",
                "qwen3_5_27b": "desktop/use/train/desktop.use.train.qwen3_5_27b/*",
            }
            teacher_id = meta.get("teacher_id")
            if teacher_id not in allowed_teachers or meta.get("shard_pattern") != allowed_teachers[teacher_id]:
                raise ContractError("S-LoRA export requires a reviewed Lite.ScaleCUA teacher cohort")
        else:
            exact.update(teacher_id="gpt5_5", shard_pattern="desktop/use/train/desktop.use.train.gpt5_5/*")
        if any(meta.get(key) != value for key, value in exact.items()):
            raise ContractError("Real CUA SFT requires provenance-verified GPT5.5 native export")
        if meta.get("source_revision") != "40c2acc496df283f175929313686255b2baa6869":
            raise ContractError("Dataset revision differs from the reviewed Lite.ScaleCUA pin")
        if not isinstance(meta.get("protocol"), dict):
            raise ContractError("Export must record reasoning/thinking/image/history protocol")
        protocol = meta["protocol"]
        required_protocol = {"reasoning_supervision", "student_thinking_mode", "image_policy", "history_policy", "renderer_config", "renderer_config_hash"}
        if not required_protocol <= protocol.keys() or hash_config(protocol["renderer_config"]) != protocol["renderer_config_hash"]:
            raise ContractError("Native renderer protocol is incomplete or its hash changed")
        if meta.get("cua_revision") != config["cua_revision"]:
            raise ContractError("Export and runtime native parser revisions differ")
        manifest_name = meta.get("selected_manifest_path")
        if not isinstance(manifest_name, str) or Path(manifest_name).name != manifest_name:
            raise ContractError("Selected trajectory manifest must be beside its export sidecar")
        selected_path = Path(config["export_metadata_path"]).parent / manifest_name
        if hash_file(selected_path) != meta.get("selected_manifest_hash") or meta.get("data_manifest_hash") != meta.get("selected_manifest_hash"):
            raise ContractError("Selected trajectory manifest hash differs from export sidecar")
        selection = load_config(selected_path)
        if selection.get("source_revision") != meta["source_revision"] or [row.get("trajectory_id") for row in selection.get("selected", [])] != meta.get("selected_trajectory_ids"):
            raise ContractError("Selected trajectory provenance differs from export sidecar")
        if config["stage"] == "manifest_pilot":
            if (selection.get("stage") != "manifest_pilot"
                    or not re.fullmatch(r"[0-9a-f]{64}", selection.get("input_selection_manifest_sha256", ""))):
                raise ContractError("Manifest pilot requires the fixed source selection provenance")
        if config["stage"] == "general" and meta.get("complete_source_pool") is not True:
            raise ContractError("General SFT requires the complete source pool before selection")
    if meta.get("export_hash") != hash_file(config["export_path"]):
        raise ContractError("Export hash differs from accepted sidecar")
    if meta.get("processor_revision") != config["model_revision"]:
        raise ContractError("Export processor revision differs from student")
    required_hashes = (("data_manifest_hash", "adapter_config_hash", "selected_manifest_hash") if real else
                       ("data_manifest_hash", "adapter_config_hash") if diagnostic else
                       ("data_manifest_hash", "task_manifest_hash", "protocol_hash", "adapter_config_hash", "audit_hash"))
    for key in required_hashes:
        if not re.fullmatch(r"[0-9a-f]{64}", meta.get(key, "")):
            raise ContractError(f"Accepted export needs immutable {key}")
    rows = load_examples(config["export_path"])
    if meta.get("sample_count") != len(rows):
        raise ContractError("Export sample count differs from sidecar")
    if real:
        from .trajectory import group_trajectories
        groups = group_trajectories(rows)
        if len(groups) != config["expected_trajectories"] or meta.get("trajectory_count") != len(groups):
            raise ContractError("Trajectory count differs from requested stage")
        if meta.get("selected_trajectory_ids") != [group["trajectory_id"] for group in groups]:
            raise ContractError("Selected trajectory IDs differ from export")
        for row in rows:
            if row.get("tokenization") != "native_prompt_response_concat_v1" or not isinstance(row.get("response_tokens"), list) or len(row["response_tokens"]) != row["supervised_tokens"]:
                raise ContractError("Real CUA SFT requires the native separate prompt/response token boundary")
            surface = row.get("parser_surface")
            if not isinstance(surface, dict) or set(surface) != {"dims", "extra_tool_schemas", "valid_actions"}:
                raise ContractError("Each row requires its original native parser surface")
            if row.get("prompt_tokens", 0) + row["supervised_tokens"] > config["max_length"]:
                raise ContractError("Native export exceeds configured max_length; never truncate")
    return rows, meta


def model_source(config):
    """Local weights are permitted only with the same immutable model pin."""
    source = config.get("model_path", config["model_id"])
    path = Path(source)
    if path.exists():
        pin = path / "revision.txt"
        if not pin.is_file() or pin.read_text().strip() != config["model_revision"]:
            raise ContractError("Local model revision differs from configured model")
    return source


def require_reservation(config):
    from g1.contracts import BudgetLedger
    policy = load_config(config.get("budget_policy", "budget/policy.json"))
    ledger = BudgetLedger(config["ledger_path"], policy["cap_usd"], policy["protected_evaluation_usd"])
    if not ledger.summary()["within_cap"]:
        raise ContractError("Budget already exceeds cap")
    events = read_jsonl(config["ledger_path"], "budget")
    event = next((x for x in reversed(events) if x["job_id"] == config["job_id"]), None)
    if not event or event["state"] != "reserved" or event["owner"] != "W4":
        raise ContractError("W7 must record an authorized W4 reservation before execution")
    if event["provider"] == "nersc":
        import os
        if not os.environ.get("SLURM_JOB_ID"):
            raise ContractError("NERSC reservations require an active Slurm job")
    return event


def preflight(config, check_processor=False):
    validate_config(config)
    checks = []
    def check(name, operation):
        try:
            detail = operation()
            checks.append({"check": name, "passed": True, "detail": detail})
        except Exception as exc:
            # Avoid serializing model/data/provider exception strings with secrets.
            checks.append({"check": name, "passed": False, "error_type": type(exc).__name__})
    check("accepted_export", lambda: {"samples": len(accepted_inputs(config)[0])})
    if config.get("stage") == "general":
        from .pilot import require_lr_decision
        check("learning_rate_pilot", lambda: require_lr_decision(config, accepted_inputs(config)[1]))
    check("dependencies", lambda: {k: importlib.metadata.version(k) for k in ("torch", "transformers", "peft", "accelerate", "safetensors")})
    def cuda():
        import torch
        if not torch.cuda.is_available():
            raise ContractError("Cloud CUDA device required")
        if not torch.cuda.is_bf16_supported():
            raise ContractError("Selected recipe requires CUDA bfloat16 support")
        return {"device": torch.cuda.get_device_name(0), "bf16": torch.cuda.is_bf16_supported()}
    check("cuda", cuda)
    if check_processor:
        def processor_check():
            from transformers import AutoProcessor
            from .data import ActionCollator
            rows, _ = accepted_inputs(config)
            processor = AutoProcessor.from_pretrained(model_source(config), revision=config["model_revision"], trust_remote_code=False,
                                                      local_files_only=config.get("local_files_only", False))
            checked = rows if config.get("stage") == "smoke" else rows[:1]
            collator = ActionCollator(processor, config["max_length"])
            lengths = []
            for row in checked:
                batch = collator([row])
                lengths.append(int(batch["input_ids"].shape[-1]))
            return {"samples": len(checked), "tokens": sum(lengths), "max_step_tokens": max(lengths),
                    "supervised_tokens": collator.supervised_tokens, "visual_inputs": collator.visual_inputs}
        check("real_processor", processor_check)
    return {"schema_version": 1, "status": "PASS" if all(x["passed"] for x in checks) else "BLOCKED",
            "config_hash": hash_config(config), "checks": checks,
            "training_executed": False, "cloud_compatibility": "NOT_VERIFIED"}
