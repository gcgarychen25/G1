from pathlib import Path
from types import SimpleNamespace

import pytest

from g1.contracts import ContractError, load_config
from g1.training.acceptance import ALL_TARGETS, compare_actions, frozen_digest, generation_diagnostics, parameter_report, target_modules, parse_generated_action


def test_parameter_freezing_hash_detects_mutation():
    torch = pytest.importorskip('torch')
    model = torch.nn.Module()
    model.register_parameter('base', torch.nn.Parameter(torch.ones(2), requires_grad=False))
    model.register_parameter('lora_A', torch.nn.Parameter(torch.ones(1)))
    report = parameter_report(model)
    assert report['trainable_parameters'] == 1
    before = frozen_digest(model)
    with torch.no_grad():
        model.lora_A.add_(1)
    assert before == frozen_digest(model)
    with torch.no_grad():
        model.base.add_(1)
    assert before != frozen_digest(model)
    model.base.requires_grad_(True)
    with pytest.raises(ContractError):
        parameter_report(model)
    with pytest.raises(ContractError):
        frozen_digest(model)


def test_coverage_requires_every_hybrid_layer_and_mlp():
    torch = pytest.importorskip('torch')
    from g1.training.acceptance import FULL_ATTENTION, LINEAR_ATTENTION, MLP
    model = torch.nn.Module()
    model.text = torch.nn.Module()
    model.text.layers = torch.nn.ModuleList()
    for targets in (LINEAR_ATTENTION, FULL_ATTENTION):
        layer = torch.nn.Module()
        for name in targets | MLP:
            layer.add_module(name, torch.nn.Linear(2, 2))
        model.text.layers.append(layer)
    model.config = SimpleNamespace(text_config=SimpleNamespace(layer_types=['linear_attention', 'full_attention']))
    cfg = {'mode': 'real_cua_sft', 'lora_target_modules': sorted(ALL_TARGETS)}
    assert len(target_modules(model, cfg)) == 15
    del model.text.layers[0].in_proj_z
    with pytest.raises(ContractError, match='coverage'):
        target_modules(model, cfg)


def test_compares_reference_arguments_not_just_schema():
    reference = {"tool_calls": [{"name": "computer_use",
                                 "arguments": {"action": "left_click", "coordinate": [100, 200]}}]}
    parsed = {"tool_calls": [{"name": "computer_use",
                              "arguments": {"action": "left_click", "coordinate": [100, 200]}}]}
    wrong = {"tool_calls": [{"name": "computer_use",
                             "arguments": {"action": "left_click", "coordinate": [101, 200]}}]}
    assert compare_actions(parsed, reference)["action_match"] is True
    assert compare_actions(wrong, reference)["action_match"] is False
    assert compare_actions(parsed, reference)["tool_names_match"] is True


def test_generation_diagnostics_aggregates_rates(monkeypatch):
    import g1.training.acceptance as acceptance
    def fake_generate(model, processor, row, config):
        return {"sample_id": row["sample_id"], "valid_native_action": True, "action_match": True,
                "arguments_match": True, "hit_max_new_tokens": False, "ended_with_eos": True,
                "reasoning_present": True}
    monkeypatch.setattr(acceptance, "generate_and_parse", fake_generate)
    report = generation_diagnostics(None, None, [{"steps": [{"sample_id": "s"}]}],
                                    {"generation_max_new_tokens": 10})
    assert report["samples"] == 1
    assert report["valid_native_action_rate"] == 1.0
    assert report["normal_eos_rate"] == 1.0
    assert report["status"] == "PASS"


@pytest.mark.parametrize('action,valid', [('left_click', True), ('definitely_invalid', False)])
def test_actual_native_parser_rejects_unknown_action(action, valid):
    if not Path('.upstream/cua-lite/lite').is_dir():
        pytest.skip('Pinned native CUA checkout not available')
    cfg = load_config(Path(__file__).parents[2] / 'configs/sft/real_cua_smoke.json')
    surface = {'dims': ['desktop', 'use'], 'extra_tool_schemas': [], 'valid_actions': None}
    text = f'<tool_call>\n<function=computer_use>\n<parameter=action>\n{action}\n</parameter>\n<parameter=coordinate>\n[100,200]\n</parameter>\n</function>\n</tool_call>'
    if valid:
        parsed = parse_generated_action(text, surface, cfg)
        assert parsed['tool_calls']
    else:
        with pytest.raises(ContractError):
            parse_generated_action(text, surface, cfg)


def test_actual_processor_keeps_native_terminal_response_boundary(tmp_path):
    if not Path('Qwen3.5-4B/tokenizer.json').is_file():
        pytest.skip('Pinned local Qwen processor not available')
    torch = pytest.importorskip('torch')
    from transformers import AutoProcessor
    from PIL import Image
    from g1.training.data import ActionCollator
    processor = AutoProcessor.from_pretrained('Qwen3.5-4B', local_files_only=True, trust_remote_code=False)
    image = tmp_path / 'image.png'
    Image.new('RGB', (128, 64), color='white').save(image)
    prompt = processor.apply_chat_template([{'role': 'user', 'content': [{'type': 'image', 'image': str(image)}, {'type': 'text', 'text': 'Finish the task.'}]}], tokenize=False, add_generation_prompt=True, enable_thinking=True)
    response = '\n</think>\n\nDone.<|im_end|>\n'
    tokens = processor.tokenizer.encode(response, add_special_tokens=False)
    row = {'prompt': prompt, 'response': response, 'response_tokens': tokens, 'image_paths': [str(image)],
           'tokenization': 'native_prompt_response_concat_v1'}
    collator = ActionCollator(processor, 32768)
    batch = collator([row])
    assert batch['input_ids'][0, -len(tokens):].tolist() == tokens
    assert batch['labels'][0, -len(tokens):].tolist() == tokens
    assert torch.all(batch['labels'][0, :-len(tokens)] == -100)
    assert batch['attention_mask'].shape == batch['input_ids'].shape
    assert batch['mm_token_type_ids'].shape == batch['input_ids'].shape
    assert torch.all(batch['mm_token_type_ids'][0, -len(tokens):] == 0)
    assert collator.supervised_tokens == len(tokens)
    with pytest.raises(ContractError, match='boundary'):
        collator([{key: value for key, value in row.items() if key not in {'tokenization', 'response_tokens'}}])
    with pytest.raises(ContractError, match='token IDs'):
        collator([{**row, 'response_tokens': [1] * len(tokens)}])
