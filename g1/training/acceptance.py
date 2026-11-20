"""Measured module coverage, immutable frozen parameters, and native parsing."""
from collections import Counter
import hashlib
import importlib
import re

from g1.contracts import ContractError

FULL_ATTENTION = {"q_proj", "k_proj", "v_proj", "o_proj"}
LINEAR_ATTENTION = {"in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj"}
MLP = {"gate_proj", "up_proj", "down_proj"}
ALL_TARGETS = FULL_ATTENTION | LINEAR_ATTENTION | MLP


def target_modules(base, config):
    import torch
    names = [name for name, module in base.named_modules()
             if name.rsplit(".", 1)[-1] in config["lora_target_modules"]
             and "visual" not in name and "vision" not in name and isinstance(module, torch.nn.Linear)]
    if not names:
        raise ContractError("No configured LoRA text modules found")
    if config["mode"] == "real_cua_sft":
        layers = base.config.text_config.layer_types
        expected = Counter({key: len(layers) for key in MLP})
        for family, targets in (("full_attention", FULL_ATTENTION), ("linear_attention", LINEAR_ATTENTION)):
            expected.update({key: layers.count(family) for key in targets})
        actual = Counter(name.rsplit(".", 1)[-1] for name in names)
        if actual != expected:
            raise ContractError("LoRA coverage does not include every hybrid-attention and MLP projection")
        for index, layer_type in enumerate(layers):
            layer_names = [name for name in names if re.search(rf"\.layers\.{index}\.", name)]
            required = MLP | (FULL_ATTENTION if layer_type == "full_attention" else LINEAR_ATTENTION)
            if Counter(name.rsplit(".", 1)[-1] for name in layer_names) != Counter(required):
                raise ContractError("LoRA layer coverage is incomplete or duplicated")
    return names


def parameter_report(model):
    trainable = {name: parameter.numel() for name, parameter in model.named_parameters() if parameter.requires_grad}
    if not trainable or any("lora_" not in name or "visual" in name or "vision" in name for name in trainable):
        raise ContractError("Only text-backbone LoRA parameters may be trainable")
    total = sum(parameter.numel() for parameter in model.parameters())
    count = sum(trainable.values())
    return {"total_parameters": total, "trainable_parameters": count,
            "trainable_fraction": count / total, "trainable_parameter_names": trainable,
            "vision_frozen": True, "base_requires_grad_false": True}


def frozen_digest(model):
    """Exact digest of every non-LoRA parameter; stream one tensor at a time."""
    import torch
    digest = hashlib.sha256()
    for name, parameter in sorted(model.named_parameters()):
        if "lora_" in name:
            continue
        if parameter.requires_grad:
            raise ContractError("A base parameter became trainable")
        digest.update(name.encode())
        digest.update(str(tuple(parameter.shape)).encode())
        digest.update(str(parameter.dtype).encode())
        digest.update(parameter.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def parse_generated_action(text, surface, config):
    from g1.data.native import prepare_upstream
    prepare_upstream(config["cua_checkout"], config["cua_revision"])
    from lite.agents.core.adapter import AgentAdapterRegistry
    from lite.core.metadata import LiteCUAMetadata
    from lite.core.messages.final import MODEL_OUTPUT_ERROR_KEY
    from lite.core.tools.schemas import tool_schema_name, tool_schema_validation_errors
    from lite.utils.registry import compose_key
    importlib.import_module("lite.agents.models.qwen3_5.adapter")
    metadata = LiteCUAMetadata(**surface)
    adapter = AgentAdapterRegistry.get(compose_key("qwen3_5", *metadata.dims), metadata=metadata)
    message = adapter.parse_raw_assistant_response(text)
    schemas = {tool_schema_name(schema): schema for schema in adapter._assemble_tool_schemas()}
    for call in message.get("tool_calls", []):
        schema = schemas.get(call.get("name"))
        if schema is None or tool_schema_validation_errors(schema, call.get("arguments", {})):
            raise ContractError("Generated action does not satisfy the advertised native schema")
    canonical = adapter.convert_message_from_agent(message)
    if not canonical.get("tool_calls") or canonical.get(MODEL_OUTPUT_ERROR_KEY):
        raise ContractError("Reloaded adapter did not generate a valid native action")
    # A parsed action is syntax/schema evidence, not an environment success.
    return canonical


def generate_and_parse(model, processor, row, config):
    import torch
    from PIL import Image
    images = []
    try:
        for path in row["image_paths"]:
            with Image.open(path) as image:
                images.append(image.convert("RGB"))
        batch = processor(text=row["prompt"], images=images, return_tensors="pt",
                          padding=False, truncation=False, add_special_tokens=False)
        device = next(model.parameters()).device
        batch = {key: value.to(device) for key, value in batch.items()}
        model.eval()
        with torch.no_grad():
            output = model.generate(**batch, do_sample=False, max_new_tokens=config["generation_max_new_tokens"], use_cache=True)
        text = processor.tokenizer.decode(output[0, batch["input_ids"].shape[-1]:], skip_special_tokens=False)
        result = {"sample_id": row["sample_id"], "generated_text": text, "parsed_action": None,
                  "valid_native_action": False, "temperature": 0, "executed_in_environment": False}
        try:
            result["parsed_action"] = parse_generated_action(text, row["parser_surface"], config)
            result["valid_native_action"] = True
        except Exception as exc:
            result["error_type"] = type(exc).__name__
            result["error_message"] = str(exc)
        return result
    finally:
        for image in images:
            image.close()
