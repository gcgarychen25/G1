"""Validate the authored task's evaluator command on local temporary files only."""
import json
import os
from pathlib import Path
import subprocess
import sys


def test_independent_development_task_evaluator(tmp_path):
    root = Path(__file__).resolve().parents[2]
    task = json.loads((root / 'data/dev_tasks/g0_note.json').read_text())
    command = task['evaluator']['result']['command']
    assert command[:2] == ['python', '-c']
    env = dict(os.environ, HOME=str(tmp_path))
    def evaluate():
        return subprocess.check_output([sys.executable, *command[1:]], env=env, text=True)
    expected = task['evaluator']['expected']['rules']['expected']
    assert evaluate() != expected
    note = tmp_path / 'g1_feasibility_note.txt'
    note.write_text('wrong\n')
    assert evaluate() != expected
    note.write_text('G1 desktop smoke check 2026-10-26.\n')
    assert evaluate() == expected
    reset = task['config'][0]['parameters']['command']
    subprocess.run([sys.executable, *reset[1:]], env=env, check=True)
    assert not note.exists()
    assert evaluate() != expected
