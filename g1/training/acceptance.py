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
SAFE8_TARGETS = FULL_ATTENTION | MLP | {"out_proj"}
ATTN_MLP7_TARGETS = FULL_ATTENTION | MLP
ALLOWED_TARGET_SETS = {
    "full12": ALL_TARGETS,
    "safe8": SAFE8_TARGETS,
    "attn_mlp7": ATTN_MLP7_TARGETS,
}


def target_modules(base, config):
    import torch
    configured = set(config["lora_target_modules"])
    names = [name for name, module in base.named_modules()
             if name.rsplit(".", 1)[-1] in configured
             and "visual" not in name and "vision" not in name and isinstance(module, torch.nn.Linear)]
    if not names:
        raise ContractError("No configured LoRA text modules found")
    if config["mode"] == "real_cua_sft":
        layers = base.config.text_config.layer_types
        expected = Counter({key: len(layers) for key in (MLP & configured)})
        for family, targets in (("full_attention", FULL_ATTENTION & configured),
                                ("linear_attention", LINEAR_ATTENTION & configured)):
            expected.update({key: layers.count(family) for key in targets})
        actual = Counter(name.rsplit(".", 1)[-1] for name in names)
        if actual != expected:
            raise ContractError("LoRA coverage does not include every hybrid-attention and MLP projection")
        for index, layer_type in enumerate(layers):
            layer_names = [name for name in names if re.search(rf"\.layers\.{index}\.", name)]
            required = (MLP & configured) | ((FULL_ATTENTION if layer_type == "full_attention" else LINEAR_ATTENTION) & configured)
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


def _tool_calls(message):
    calls = message.get("tool_calls") if isinstance(message, dict) else None
    if not isinstance(calls, list):
        return []
    return [{"name": call.get("name"), "arguments": call.get("arguments")} for call in calls]


def compare_actions(parsed, reference):
    """Compare generated and reference tool calls, not just schema validity."""
    parsed_calls = _tool_calls(parsed)
    reference_calls = _tool_calls(reference)
    names_match = [call["name"] for call in parsed_calls] == [call["name"] for call in reference_calls]
    arguments_match = [call["arguments"] for call in parsed_calls] == [call["arguments"] for call in reference_calls]
    return {"action_match": bool(parsed_calls) and names_match and arguments_match,
            "tool_names_match": names_match, "arguments_match": arguments_match,
            "tool_call_count": len(parsed_calls), "reference_tool_call_count": len(reference_calls)}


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
        generated_ids = output[0, batch["input_ids"].shape[-1]:].tolist()
        text = processor.tokenizer.decode(generated_ids, skip_special_tokens=False,
                                          clean_up_tokenization_spaces=False)
        eos_token_id = processor.tokenizer.eos_token_id
        eos_positions = [index for index, token in enumerate(generated_ids) if token == eos_token_id]
        ended_with_eos = bool(eos_positions)
        if ended_with_eos:
            trailing = processor.tokenizer.decode(generated_ids[eos_positions[-1] + 1:],
                                                  skip_special_tokens=False,
                                                  clean_up_tokenization_spaces=False)
            ended_with_eos = not trailing.strip()
        hit_max_new_tokens = len(generated_ids) >= config["generation_max_new_tokens"] and not ended_with_eos
        reasoning_present = "</think" in text and bool(text.split("</think", 1)[0].strip())
        result = {"sample_id": row["sample_id"], "generated_text": text, "parsed_action": None,
                  "valid_native_action": False, "temperature": 0, "executed_in_environment": False,
                  "generated_tokens": len(generated_ids), "eos_token_id": eos_token_id,
                  "ended_with_eos": ended_with_eos, "hit_max_new_tokens": hit_max_new_tokens,
                  "reasoning_present": reasoning_present}
        try:
            result["parsed_action"] = parse_generated_action(text, row["parser_surface"], config)
            result["valid_native_action"] = True
            result["reasoning_present"] = reasoning_present or bool(result["parsed_action"].get("reasoning_content"))
        except Exception as exc:
            result["error_type"] = type(exc).__name__
            result["error_message"] = str(exc)
        try:
            reference = parse_generated_action(row["response"], row["parser_surface"], config)
            result["reference_action"] = reference
            result.update(compare_actions(result.get("parsed_action"), reference))
        except Exception as exc:
            result["reference_error_type"] = type(exc).__name__
            result["reference_error_message"] = str(exc)
            result.update({"action_match": False, "tool_names_match": False, "arguments_match": False,
                           "tool_call_count": 0, "reference_tool_call_count": 0})
        return result
    finally:
        for image in images:
            image.close()


def generation_diagnostics(model, processor, trajectories, config, max_samples=16):
    """Generate from one prompt per trajectory and report parse/match/EOS rates."""
    if type(max_samples) is not int or max_samples < 1:
        raise ContractError("max_samples must be a positive integer")
    selected = []
    for trajectory in list(trajectories)[:max_samples]:
        steps = trajectory.get("steps") if isinstance(trajectory, dict) else None
        if not isinstance(steps, list) or not steps:
            raise ContractError("Generation diagnostics require trajectory steps")
        selected.append(steps[0])
    if not selected:
        raise ContractError("Generation diagnostics require at least one trajectory")
    results = [generate_and_parse(model, processor, row, config) for row in selected]
    total = len(results)
    def rate(key):
        return sum(bool(result.get(key)) for result in results) / total
    malformed = sum(not result.get("valid_native_action") for result in results)
    cap_hits = sum(bool(result.get("hit_max_new_tokens")) for result in results)
    normal_eos = sum(bool(result.get("ended_with_eos")) and not result.get("hit_max_new_tokens") for result in results)
    return {"schema_version": 1, "samples": total,
            "valid_native_action_rate": rate("valid_native_action"),
            "action_match_rate": rate("action_match"),
            "arguments_match_rate": rate("arguments_match"),
            "malformed_action_rate": malformed / total,
            "generation_cap_hit_rate": cap_hits / total,
            "normal_eos_rate": normal_eos / total,
            "reasoning_present_rate": rate("reasoning_present"),
            "status": "PASS" if malformed == 0 else "PARTIAL",
            "results": results}
