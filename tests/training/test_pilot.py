import json
from pathlib import Path

import pytest

from g1.contracts import ContractError, hash_file, hash_config, load_config
from g1.training.pilot import require_lr_decision


def fixture(tmp_path):
    config = load_config(Path(__file__).parents[2] / 'configs/sft/real_cua_general.json')
    config['lr_decision_path'] = str(tmp_path / 'decision.json')
    recipe = {**config, 'stage': 'pilot'}

    selection = {'selected': [{'trajectory_id': 'train', 'task_id': 'train-task', 'parent_id': 'family-train'}]}
    selection_path = tmp_path / 'selected-trajectories.json'
    selection_path.write_text(json.dumps(selection))
    metadata = {
        'protocol': {'renderer_config_hash': 'a' * 64},
        'selected_trajectory_ids': ['train'],
        'selected_manifest_path': selection_path.name,
        'selected_manifest_hash': hash_file(selection_path),
    }
    run = {'status': 'PASS', 'execution_mode': 'real', 'synthetic_input': False, 'training_eligible': True,
           'config_hash': hash_config(recipe), 'checkpoint_hash': 'b' * 64}
    evidence = dict.fromkeys(['nonzero_gradient_observed', 'finite_loss_observed', 'changed_adapter_weights', 'adapter_reload_equal', 'frozen_base_unchanged', 'reload_generated_valid_action'], True)
    evidence['execution_mode'] = 'real'

    validation = tmp_path / 'heldout-export.jsonl'
    validation.write_text('{"sample_id":"heldout"}\n')
    heldout = {
        'status': 'PASS', 'execution_mode': 'real', 'loss': 1.2,
        'trajectory_ids': ['heldout'],
        'task_ids': ['heldout-task'],
        'parent_ids': ['family-heldout'],
        'export_hash': hash_file(validation),
        'loss_objective': config['loss_objective'],
        'max_length': config['max_length'],
        'renderer_config_hash': 'a' * 64,
        'checkpoint_hash': 'b' * 64,
        'model_revision': config['model_revision'],
    }
    for name, obj in [('run.json', run), ('config.json', recipe), ('export-metadata.json', metadata),
                      ('compatibility.json', evidence), ('heldout.json', heldout)]:
        (tmp_path / name).write_text(json.dumps(obj))
    decision = {
        'accepted': True,
        'selected_learning_rate': config['learning_rate'],
        'selected_run_path': 'run.json',
        'selected_run_hash': hash_file(tmp_path / 'run.json'),
        'heldout_report_path': 'heldout.json',
        'heldout_report_hash': hash_file(tmp_path / 'heldout.json'),
        'validation_export_path': validation.name,
        'validation_export_hash': hash_file(validation),
    }
    (tmp_path / 'decision.json').write_text(json.dumps(decision))
    return config, metadata, decision


def test_general_requires_bound_pilot_and_heldout_diagnostic(tmp_path):
    config, metadata, _ = fixture(tmp_path)
    assert require_lr_decision(config, metadata)['heldout_loss'] == 1.2
    (tmp_path / 'decision.json').unlink()
    with pytest.raises((ContractError, OSError)):
        require_lr_decision(config, metadata)


@pytest.mark.parametrize('change', [
    {'selected_learning_rate': 3e-4},
    {'accepted': False},
    {'selected_run_hash': 'a' * 64},
    {'validation_export_hash': 'c' * 64},
])
def test_rejects_wrong_lr_missing_decision_and_changed_run(tmp_path, change):
    config, metadata, decision = fixture(tmp_path)
    (tmp_path / 'decision.json').write_text(json.dumps({**decision, **change}))
    with pytest.raises(ContractError):
        require_lr_decision(config, metadata)


@pytest.mark.parametrize('filename,change', [
    ('run.json', {'status': 'failed'}),
    ('heldout.json', {'loss': -1}),
    ('heldout.json', {'trajectory_ids': ['train']}),
    ('heldout.json', {'renderer_config_hash': 'c' * 64}),
    ('heldout.json', {'loss_objective': 'wrong'}),
    ('heldout.json', {'max_length': 1}),
    ('heldout.json', {'task_ids': ['train-task']}),
    ('heldout.json', {'parent_ids': ['family-train']}),
    ('heldout.json', {'export_hash': 'c' * 64}),
])
def test_rejects_failed_run_and_invalid_heldout_even_when_hash_updated(tmp_path, filename, change):
    config, metadata, decision = fixture(tmp_path)
    target = tmp_path / filename
    target.write_text(json.dumps({**json.loads(target.read_text()), **change}))
    decision['selected_run_hash' if filename == 'run.json' else 'heldout_report_hash'] = hash_file(target)
    (tmp_path / 'decision.json').write_text(json.dumps(decision))
    with pytest.raises(ContractError):
        require_lr_decision(config, metadata)


def test_rejects_pilot_recipe_drift(tmp_path):
    config, metadata, _ = fixture(tmp_path)
    recipe_path = tmp_path / 'config.json'
    recipe = json.loads(recipe_path.read_text())
    recipe['lora_dropout'] = 0.1
    recipe_path.write_text(json.dumps(recipe))
    run_path = tmp_path / 'run.json'
    run = json.loads(run_path.read_text())
    run['config_hash'] = hash_config(recipe)
    run_path.write_text(json.dumps(run))
    decision_path = tmp_path / 'decision.json'
    decision = json.loads(decision_path.read_text())
    decision['selected_run_hash'] = hash_file(run_path)
    decision_path.write_text(json.dumps(decision))
    with pytest.raises(ContractError, match='lora_dropout'):
        require_lr_decision(config, metadata)


def test_rejects_missing_validation_file(tmp_path):
    config, metadata, _ = fixture(tmp_path)
    (tmp_path / 'heldout-export.jsonl').unlink()
    with pytest.raises((ContractError, OSError)):
        require_lr_decision(config, metadata)
