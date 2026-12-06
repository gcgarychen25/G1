#!/usr/bin/env python3
"""End-to-end 4-gate verification for the 96-task Stage 5 Calc bridge suite.

Gates verified across all 96 tasks using real LibreOffice (`soffice --headless`)
and exact pinned OSWorld + CUA-Lite evaluators:
  Gate A: Anti-contamination (0 ID/filename/instruction overlap with eval47 + synth278,
          low 3-gram Jaccard), schema contract, and 8x12 bucket/layout/row balance.
  Gate B: No-op / trivial-pass check (`noop == 0.0` on 96/96 tasks).
  Gate C1: Exact `cp` oracle check (`oracle == 1.0` on 96/96 tasks).
  Gate C2: Independent real-LibreOffice Calc formula/edit simulation
           (`formula_sim == 1.0` on 96/96 tasks).
  Gate D: Plausible wrong-edit negative control (`wrong_edit == 0.0` on 96/96 tasks).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
CUALITE_ROOT = REPO_ROOT / ".upstream" / "cua-lite"
if str(CUALITE_ROOT) not in sys.path:
    sys.path.insert(0, str(CUALITE_ROOT))

from g1.data.calc_bridge.generate import EXPECTED_BUCKETS, generate_all_with_hooks, summarize_suite


def _word_trigrams(text: str) -> set[tuple[str, str, str]]:
    toks = re.findall(r"[a-z0-9]+", text.lower())
    if len(toks) < 3:
        return {tuple(toks)}  # type: ignore[return-value]
    return {(toks[i], toks[i + 1], toks[i + 2]) for i in range(len(toks) - 2)}


def _jaccard(a: set[Any], b: set[Any]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def run_gate_a_static_audit(
    tasks: list[dict[str, Any]],
    ref_json: Path | None,
) -> dict[str, Any]:
    # 1. Schema & balance assertions
    assert len(tasks) == 96, f"Expected 96 tasks, got {len(tasks)}"
    seen_ids: set[str] = set()
    bridge_files: set[str] = set()
    menu_spoilers = 0

    for t in tasks:
        tid = t["task_id"]
        assert tid not in seen_ids, f"Duplicate task_id: {tid}"
        seen_ids.add(tid)
        instr = t["instruction"]
        assert isinstance(instr, str) and len(instr) >= 30, f"Instruction too short: {tid}"
        if re.search(r"\b(click on|menu\s*>|data\s*->|format\s*->|insert\s*->)\b", instr, re.I):
            menu_spoilers += 1

        meta = t["metadata"]
        oth = meta["others"]
        assert oth["domain"] == "libreoffice_calc"
        assert oth["bridge_bucket"] in EXPECTED_BUCKETS
        assert oth["oracle_after_postconfig"] is True
        assert isinstance(oth["oracle_actions"], list) and len(oth["oracle_actions"]) == 1
        assert "postconfig" in meta["evaluator"]

        cfg_txt = json.dumps(meta["config"])
        for fn in re.findall(r"[A-Za-z0-9_\-]+\.(?:xlsx|csv|pdf)", cfg_txt):
            if not fn.startswith("exp_") and fn not in ("staged.xlsx", "staged.csv", "staged.pdf"):
                bridge_files.add(fn.lower())

    assert menu_spoilers == 0, f"Found {menu_spoilers} UI menu spoilers in instructions!"
    assert len(bridge_files) >= 96, f"Expected >=96 unique task filenames, got {len(bridge_files)}"

    overlap_report: dict[str, Any] = {
        "n_unique_task_ids": len(seen_ids),
        "n_unique_source_filenames": len(bridge_files),
        "menu_spoilers": menu_spoilers,
        "ref_checked": False,
    }

    if ref_json and ref_json.is_file():
        ref = json.loads(ref_json.read_text(encoding="utf-8"))
        protected_ids = set(ref.get("eval_task_ids", [])) | set(ref.get("synth_task_ids", []))
        protected_files = {f.lower() for f in ref.get("filenames", [])}
        eval_insts = list((ref.get("instructions") or {}).items())

        id_hits = sorted(seen_ids & protected_ids)
        file_hits = sorted(bridge_files & protected_files)
        assert not id_hits, f"Task ID contamination: {id_hits}"
        assert not file_hits, f"Filename overlap with eval/synth: {file_hits}"

        max_jac = 0.0
        max_pair = ("", "")
        eval_norm = {v.strip().lower() for _, v in eval_insts}
        for t in tasks:
            ins = t["instruction"].strip()
            assert ins.lower() not in eval_norm, f"Exact instruction match: {t['task_id']}"
            tg = _word_trigrams(ins)
            for etid, eins in eval_insts:
                jac = _jaccard(tg, _word_trigrams(eins))
                if jac > max_jac:
                    max_jac = jac
                    max_pair = (t["task_id"], etid)

        # Pairwise internal diversity across the 96 bridge tasks
        pair_jacs: list[float] = []
        tgs = [_word_trigrams(t["instruction"]) for t in tasks]
        for i in range(len(tgs)):
            for j in range(i + 1, len(tgs)):
                pair_jacs.append(_jaccard(tgs[i], tgs[j]))

        overlap_report.update(
            {
                "ref_checked": True,
                "protected_eval_tasks_checked": len(eval_insts),
                "protected_synth_ids_checked": len(ref.get("synth_task_ids", [])),
                "protected_filenames_checked": len(protected_files),
                "id_overlaps": 0,
                "filename_overlaps": 0,
                "exact_instruction_overlaps": 0,
                "max_eval_trigram_jaccard": round(max_jac, 4),
                "max_eval_trigram_pair": list(max_pair),
                "mean_internal_pairwise_trigram_jaccard": round(
                    sum(pair_jacs) / max(1, len(pair_jacs)), 4
                ),
            }
        )
    return overlap_report


def _rewrite_paths(text: str, sandbox: str) -> str:
    # Replace /home/user/Desktop first, then /home/user, then /tmp/exp_
    out = text.replace("/home/user/Desktop", f"{sandbox}/Desktop")
    out = out.replace("/home/user", f"{sandbox}/home")
    out = out.replace("/tmp/exp_", f"{sandbox}/tmp/exp_")
    return out


def _extract_heredoc(step: dict[str, Any]) -> str:
    cmd = step["parameters"]["command"]
    m = re.search(r"python3 << 'PYEOF'\n(.*)\nPYEOF", cmd, re.S)
    if not m:
        raise ValueError(f"Could not extract PYEOF heredoc from: {cmd[:80]}")
    return m.group(1)


def _exec_py_snippet(code: str, sandbox: str, soffice_bin: str) -> None:
    rewritten = _rewrite_paths(code, sandbox)
    env = {**os.environ, "G1_SOFFICE_BIN": soffice_bin}
    proc = subprocess.run(
        [sys.executable, "-c", rewritten],
        capture_output=True,
        text=True,
        env=env,
        timeout=180,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Snippet failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )


def _eval_local(evaluator: dict[str, Any], sandbox: str, osworld_ref_dir: str) -> float:
    if osworld_ref_dir and osworld_ref_dir not in sys.path:
        sys.path.insert(0, osworld_ref_dir)
    from desktop_env.evaluators import metrics as upstream_metrics
    from lite.gym.envs.lite.osworld.src.eval import metrics as custom_metrics

    func = evaluator["func"]
    func_list = func if isinstance(func, list) else [func]
    res_list = evaluator["result"] if isinstance(evaluator["result"], list) else [evaluator["result"]]
    exp_list = evaluator["expected"] if isinstance(evaluator["expected"], list) else [evaluator["expected"]]
    opt_raw = evaluator.get("options", {})
    opt_list = opt_raw if isinstance(opt_raw, list) else [opt_raw]
    opt_list = opt_list + [{}] * (len(func_list) - len(opt_list))

    scores: list[float] = []
    for i, fn_name in enumerate(func_list):
        rcfg = res_list[i]
        rpath = _rewrite_paths(rcfg["path"], sandbox)
        if not os.path.exists(rpath):
            scores.append(0.0)
            continue

        ecfg = exp_list[i] if i < len(exp_list) else {}
        if not ecfg:
            edata = None
        elif ecfg.get("type") == "vm_file":
            edata = _rewrite_paths(ecfg["path"], sandbox)
        elif ecfg.get("type") == "rule":
            edata = ecfg["rules"]
        else:
            raise ValueError(f"Unsupported expected getter: {ecfg}")

        fn = getattr(custom_metrics, fn_name, None) or getattr(upstream_metrics, fn_name, None)
        if fn is None:
            raise RuntimeError(f"Metric function not found: {fn_name}")
        opts = opt_list[i] or {}
        val = fn(rpath, edata, **opts) if edata is not None else fn(rpath, **opts)
        scores.append(float(val))

    if not scores:
        return 0.0
    if any(s == 0.0 for s in scores):
        return 0.0
    return sum(scores) / len(scores)


def _verify_one_task(
    task: dict[str, Any],
    hook: dict[str, str],
    soffice_bin: str,
    osworld_ref_dir: str,
) -> dict[str, Any]:
    tid = task["task_id"]
    cfg = task["metadata"]["config"]
    src_py = _extract_heredoc(cfg[0])
    gold_py = _extract_heredoc(cfg[1])
    ev = task["metadata"]["evaluator"]
    subskill = task["metadata"]["others"]["bridge_subskill"]
    is_freeze = subskill.startswith("freeze_")

    oracle_cmd = task["metadata"]["others"]["oracle_actions"][0]["parameters"]["command"]
    m_cp = re.match(r"cp '([^']+)' '([^']+)'", oracle_cmd)
    assert m_cp, f"Unexpected oracle cmd: {oracle_cmd}"
    exp_orig, sink_orig = m_cp.group(1), m_cp.group(2)

    with tempfile.TemporaryDirectory(prefix=f"g1_ver_{tid[-14:]}_") as sbx:
        for sub in ("Desktop", "home", "tmp"):
            os.makedirs(os.path.join(sbx, sub), exist_ok=True)

        # 1. Build source + gold
        _exec_py_snippet(src_py, sbx, soffice_bin)
        _exec_py_snippet(gold_py, sbx, soffice_bin)

        # 2. Gate B: No-op check (simulate Ctrl+S in Calc on untouched workbook)
        sink_local = _rewrite_paths(sink_orig, sbx)
        if sink_local.endswith(".xlsx") and os.path.exists(sink_local) and not is_freeze:
            with tempfile.TemporaryDirectory() as lo_td:
                subprocess.run(
                    [
                        soffice_bin,
                        f"-env:UserInstallation=file://{lo_td}/lo_prof",
                        "--headless",
                        "--norestore",
                        "--nofirststartwizard",
                        "--convert-to",
                        "xlsx",
                        "--outdir",
                        lo_td,
                        sink_local,
                    ],
                    check=True,
                    capture_output=True,
                    timeout=120,
                )
                conv = os.path.join(lo_td, os.path.basename(sink_local))
                if os.path.exists(conv):
                    shutil.copy(conv, sink_local)
        noop_score = _eval_local(ev, sbx, osworld_ref_dir)

        # 3. Gate C1: cp oracle check
        exp_local = _rewrite_paths(exp_orig, sbx)
        shutil.copy(exp_local, sink_local)
        oracle_score = _eval_local(ev, sbx, osworld_ref_dir)

        # 4. Gate C2: Independent real-LibreOffice Calc formula/edit check
        if os.path.exists(sink_local):
            os.remove(sink_local)
        _exec_py_snippet(src_py, sbx, soffice_bin)
        _exec_py_snippet(hook["formula_sim_py"], sbx, soffice_bin)
        formula_sim_score = _eval_local(ev, sbx, osworld_ref_dir)

        # 5. Gate D: Wrong-edit sensitivity check
        if os.path.exists(sink_local):
            os.remove(sink_local)
        _exec_py_snippet(src_py, sbx, soffice_bin)
        _exec_py_snippet(hook["wrong_edit_py"], sbx, soffice_bin)
        wrong_edit_score = _eval_local(ev, sbx, osworld_ref_dir)

    # Note: compare_pdfs returns rapidfuzz text ratio (e.g. 1.0 when identical, <1.0 or 0.0 when pages fail)
    passed = (
        noop_score == 0.0
        and oracle_score >= 0.999
        and formula_sim_score >= 0.999
        and wrong_edit_score == 0.0
    )
    return {
        "task_id": tid,
        "bucket": task["metadata"]["others"]["bridge_bucket"],
        "subskill": subskill,
        "noop_score": round(noop_score, 4),
        "oracle_score": round(oracle_score, 4),
        "formula_sim_score": round(formula_sim_score, 4),
        "wrong_edit_score": round(wrong_edit_score, 4),
        "passed": passed,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify 96 Stage 5 Calc bridge tasks end-to-end")
    parser.add_argument("--soffice", default="/opt/homebrew/bin/soffice")
    parser.add_argument("--osworld-ref", default="")
    parser.add_argument("--existing-refs-json", type=Path, default=None)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument(
        "--out-report",
        type=Path,
        default=Path("output/stage5-calc-luffy/calc_bridge/g1_calc_bridge_96_verification.json"),
    )
    args = parser.parse_args()

    tasks, hooks = generate_all_with_hooks()
    gate_a = run_gate_a_static_audit(tasks, args.existing_refs_json)
    print("[Gate A] Static anti-contamination & balance audit PASSED:", json.dumps(gate_a))

    results: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = {
            pool.submit(_verify_one_task, t, hooks[t["task_id"]], args.soffice, args.osworld_ref): t["task_id"]
            for t in tasks
        }
        done_cnt = 0
        for fut in as_completed(futs):
            tid = futs[fut]
            res = fut.result()
            results.append(res)
            done_cnt += 1
            if not res["passed"]:
                print(f"[FAIL] {tid}: {res}", flush=True)
            elif done_cnt % 16 == 0 or done_cnt == len(tasks):
                print(f"[Progress] {done_cnt}/{len(tasks)} verified...", flush=True)

    results.sort(key=lambda r: r["task_id"])
    n_pass = sum(1 for r in results if r["passed"])
    n_noop_ok = sum(1 for r in results if r["noop_score"] == 0.0)
    n_oracle_ok = sum(1 for r in results if r["oracle_score"] >= 0.999)
    n_sim_ok = sum(1 for r in results if r["formula_sim_score"] >= 0.999)
    n_wrong_ok = sum(1 for r in results if r["wrong_edit_score"] == 0.0)

    report = {
        "n_tasks": len(tasks),
        "all_passed": n_pass == len(tasks),
        "gate_counts": {
            "gate_a_static_clean": True,
            "gate_b_noop_eq_0": f"{n_noop_ok}/{len(tasks)}",
            "gate_c1_cp_oracle_eq_1": f"{n_oracle_ok}/{len(tasks)}",
            "gate_c2_real_lo_formula_sim_eq_1": f"{n_sim_ok}/{len(tasks)}",
            "gate_d_wrong_edit_eq_0": f"{n_wrong_ok}/{len(tasks)}",
            "all_four_gates_passed": f"{n_pass}/{len(tasks)}",
        },
        "gate_a_details": gate_a,
        "suite_summary": summarize_suite(tasks),
        "failures": [r for r in results if not r["passed"]],
        "per_task": results,
    }
    args.out_report.parent.mkdir(parents=True, exist_ok=True)
    args.out_report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "per_task"}, indent=2))
    if n_pass != len(tasks):
        sys.exit(1)


if __name__ == "__main__":
    main()
