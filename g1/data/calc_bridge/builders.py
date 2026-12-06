"""Low-level helpers for building G1 Stage 5 LibreOffice Calc bridge tasks."""
from __future__ import annotations

import textwrap
from typing import Any

DESKTOP = "/home/user/Desktop"
HOME = "/home/user"
TMP = "/tmp"

NOISE_CALC: dict[str, Any] = {
    "candidates": ["mouse_jitter", "window_resize", "desktop_files", "notification"],
    "max_apply": 2,
}

LO_SAVE_POSTCONFIG: list[dict[str, Any]] = [
    {"type": "activate_window", "parameters": {"window_name": "LibreOffice"}},
    {"type": "sleep", "parameters": {"seconds": 0.5}},
    {"type": "key", "parameters": {"key": "ctrl+s"}},
    {"type": "sleep", "parameters": {"seconds": 1.0}},
    {"type": "key", "parameters": {"key": "alt+f"}},
    {"type": "sleep", "parameters": {"seconds": 0.3}},
    {"type": "key", "parameters": {"key": "s"}},
    {"type": "sleep", "parameters": {"seconds": 1.5}},
]

LO_POSTLAUNCH_SETTLE: list[dict[str, Any]] = [
    {"type": "sleep", "parameters": {"seconds": 6}},
    {"type": "activate_window", "parameters": {"window_name": "LibreOffice"}},
]

LO_NORMALIZE_TAIL = """
import os as _os, subprocess as _sp, tempfile as _tf, shutil as _sh
_soffice = _os.environ.get("G1_SOFFICE_BIN", "soffice")
_td = _tf.mkdtemp()
try:
    _sp.run([_soffice, f"-env:UserInstallation=file://{{_td}}/lo_prof",
             "--headless", "--norestore",
             "--nofirststartwizard", "--convert-to", "xlsx",
             "--outdir", _td, {expected_path!r}],
            capture_output=True, env={{**_os.environ, "DISPLAY": ":1"}}, timeout=120)
    _conv = _os.path.join(_td, _os.path.basename({expected_path!r}))
    if _os.path.exists(_conv):
        _sh.copy(_conv, {expected_path!r})
finally:
    _sh.rmtree(_td, ignore_errors=True)
"""


def exec_step(cmd: str) -> dict[str, Any]:
    return {"type": "execute", "parameters": {"command": cmd, "shell": True}}


def py_step(code: str) -> dict[str, Any]:
    body = textwrap.dedent(code).strip("\n")
    return exec_step(f"python3 << 'PYEOF'\n{body}\nPYEOF")


def cp_oracle(expected_path: str, sink_path: str) -> list[dict[str, Any]]:
    return [exec_step(f"cp '{expected_path}' '{sink_path}'")]


def open_calc_steps(src_path: str) -> list[dict[str, Any]]:
    return [
        {"type": "launch", "parameters": {"command": ["libreoffice", "--calc", src_path]}},
        *LO_POSTLAUNCH_SETTLE,
    ]


def pick_compare_func(rules: list[dict[str, Any]]) -> str:
    if any(r.get("type") == "chart" for r in rules):
        return "compare_calc_chart_type"
    if any(
        r.get("type") == "style" and (r.get("props") or []) == ["number_format"]
        for r in rules
    ):
        return "compare_table_numfmt_tolerant"
    return "compare_table"


def eval_compare_table(
    sink_path: str,
    expected_path: str,
    rules: list[dict[str, Any]],
) -> dict[str, Any]:
    sink_result = {
        "type": "vm_file",
        "path": sink_path,
        "dest": sink_path.rsplit("/", 1)[-1],
    }
    expected_result = {
        "type": "vm_file",
        "path": expected_path,
        "dest": "expected_" + expected_path.rsplit("/", 1)[-1],
    }

    freeze_rules = [r for r in rules if r.get("type") == "freeze"]
    remaining = [r for r in rules if r.get("type") != "freeze"]

    if freeze_rules:
        funcs: list[str] = []
        result_list: list[dict[str, Any]] = []
        expected_list: list[dict[str, Any]] = []
        options_list: list[dict[str, Any]] = []
        for r in freeze_rules:
            cell = r.get("freeze_cell", "A2")
            col = "".join(c for c in cell if c.isalpha()) or "A"
            row = "".join(c for c in cell if c.isdigit()) or "2"
            funcs.append("check_xlsx_freeze_pane")
            result_list.append(sink_result)
            expected_list.append({})
            options_list.append(
                {
                    "expected_first_row": int(row),
                    "expected_first_col_letter": col,
                }
            )
        if remaining:
            funcs.append(pick_compare_func(remaining))
            result_list.append(sink_result)
            expected_list.append(expected_result)
            options_list.append({"rules": remaining})
        return {
            "func": funcs,
            "result": result_list,
            "expected": expected_list,
            "options": options_list,
            "postconfig": LO_SAVE_POSTCONFIG,
        }

    return {
        "func": pick_compare_func(rules),
        "result": sink_result,
        "expected": expected_result,
        "options": {"rules": remaining},
        "postconfig": LO_SAVE_POSTCONFIG,
    }


def eval_compare_csv(result_csv: str, expected_csv: str) -> dict[str, Any]:
    return {
        "func": "compare_csv",
        "result": {
            "type": "vm_file",
            "path": result_csv,
            "dest": result_csv.rsplit("/", 1)[-1],
        },
        "expected": {
            "type": "vm_file",
            "path": expected_csv,
            "dest": "expected_" + expected_csv.rsplit("/", 1)[-1],
        },
        "postconfig": LO_SAVE_POSTCONFIG,
    }


def eval_pdf_pages_and_compare(
    result_pdf: str,
    expected_pdf: str,
    nb_pages: int = 1,
) -> dict[str, Any]:
    return {
        "func": ["check_pdf_pages", "compare_pdfs"],
        "result": [
            {
                "type": "vm_file",
                "path": result_pdf,
                "dest": result_pdf.rsplit("/", 1)[-1],
            },
            {
                "type": "vm_file",
                "path": result_pdf,
                "dest": result_pdf.rsplit("/", 1)[-1],
            },
        ],
        "expected": [
            {"type": "rule", "rules": {"relation": "eq", "ref_value": nb_pages}},
            {
                "type": "vm_file",
                "path": expected_pdf,
                "dest": "expected_" + expected_pdf.rsplit("/", 1)[-1],
            },
        ],
        "postconfig": LO_SAVE_POSTCONFIG,
    }


def make_calc_row(
    *,
    task_id: str,
    bucket: str,
    subskill: str,
    tier: str,
    layout_kind: str,
    row_count: int,
    open_mode: str,
    instruction: str,
    src_py: str,
    gold_py: str,
    src_path: str,
    sink_path: str,
    expected_path: str,
    evaluator: dict[str, Any],
) -> dict[str, Any]:
    config: list[dict[str, Any]] = [
        py_step(src_py),
        py_step(gold_py),
    ]
    if open_mode == "open_in_calc":
        config.extend(open_calc_steps(src_path))
    elif open_mode != "desktop_closed":
        raise ValueError(f"Unknown open_mode: {open_mode!r}")

    return {
        "task_id": task_id,
        "instruction": instruction,
        "metadata": {
            "others": {
                "domain": "libreoffice_calc",
                "source": f"g1_calc_bridge:{bucket}:{tier}",
                "bridge_bucket": bucket,
                "bridge_subskill": subskill,
                "bridge_tier": tier,
                "layout_kind": layout_kind,
                "row_count": row_count,
                "open_mode": open_mode,
                "oracle_actions": cp_oracle(expected_path, sink_path),
                "oracle_after_postconfig": True,
            },
            "config": config,
            "evaluator": evaluator,
            "noise": NOISE_CALC,
        },
    }
