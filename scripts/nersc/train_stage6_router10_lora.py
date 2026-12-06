#!/usr/bin/env python3
"""Train & validate the Stage 6 10-App Multimodal `router10_lora` (safe8 r=64) for Live S-LoRA Routing.

Predicts the exact OSWorld desktop domain from Step-0 `(1920x1080 screenshot + instruction)`
with `enable_thinking=False`:
  - chrome, gimp, libreoffice_calc          -> ep2 (visual click & compound-action grounding)
  - libreoffice_writer                      -> mopd_step_8 (highest Writer accuracy: 59.1% eval115)
  - libreoffice_impress, multi_apps,
    vs_code, os, vlc, thunderbird           -> lo_rl_step_12 (trajectory-normalized RL persistence)

Zero-leakage guarantees:
  1. Trained strictly on Stage-2 train Step-0 pairs (`specialist_office`, `specialist_multiapp`,
     `general_matched_ctrl`), zero overlap with `eval328`, `router_val_300`, and `val_*` parent families.
  2. Evaluates both 10-way domain accuracy AND 3-expert dispatch accuracy on `router_val_300`
     and its strict family-disjoint subset after every epoch.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import io
import json
import math
from pathlib import Path
import random
import re
import shutil
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from g1.contracts import load_config, write_json

DOMAINS_10 = (
    "chrome",
    "gimp",
    "libreoffice_calc",
    "libreoffice_impress",
    "libreoffice_writer",
    "multi_apps",
    "os",
    "thunderbird",
    "vlc",
    "vs_code",
)

DOMAIN_TO_EXPERT = {
    "libreoffice_calc": "ep2",
    "chrome": "ep2",
    "gimp": "ep2",
    "libreoffice_writer": "mopd_step_8",
    "libreoffice_impress": "lo_rl_step_12",
    "multi_apps": "lo_rl_step_12",
    "vs_code": "lo_rl_step_12",
    "os": "lo_rl_step_12",
    "vlc": "lo_rl_step_12",
    "thunderbird": "lo_rl_step_12",
}

EXPERTS_3 = ("ep2", "lo_rl_step_12", "mopd_step_8")

SAFE8_TARGETS = [
    "down_proj", "gate_proj", "k_proj", "o_proj", "out_proj", "q_proj", "up_proj", "v_proj",
]

ROUTER10_PROMPT_TEMPLATE = (
    "You are a desktop task router. Given the user's task instruction and the initial desktop screenshot, "
    "classify the task into EXACTLY ONE of the 10 desktop categories:\n"
    "- multi_apps: Coordinates across TWO OR MORE distinct applications "
    "(e.g., browser + LibreOffice, email + spreadsheet/doc, VS Code + browser/terminal, GIMP + LibreOffice, or moving data across apps).\n"
    "- libreoffice_calc: Purely inside LibreOffice Calc spreadsheets (cells, formulas, sheets, charts, CSV/XLSX).\n"
    "- libreoffice_impress: Purely inside LibreOffice Impress presentations/slides.\n"
    "- libreoffice_writer: Purely inside LibreOffice Writer word-processing documents.\n"
    "- chrome: Purely inside Google Chrome web browser.\n"
    "- gimp: Purely inside GIMP image editor.\n"
    "- vs_code: Purely inside VS Code editor.\n"
    "- thunderbird: Purely inside Thunderbird email client.\n"
    "- vlc: Purely inside VLC media player.\n"
    "- os: Purely OS/system/terminal/file-manager/desktop settings.\n\n"
    "Task instruction: {instruction}\n\n"
    "Respond with ONLY ONE label: chrome, gimp, libreoffice_calc, libreoffice_impress, "
    "libreoffice_writer, multi_apps, os, thunderbird, vlc, or vs_code."
)


def extract_clean_instruction(raw_text: str) -> str:
    txt = re.sub(r"<\|vision_start\|>.*?<\|vision_end\|>", "", raw_text, flags=re.DOTALL).strip()
    m = re.search(r"Instruction:\s*(.*?)(?:\n\nPrevious actions:|\Z)", txt, flags=re.DOTALL)
    return m.group(1).strip() if m else txt


def parse_router10_label(raw_text: str) -> str:
    txt = raw_text.strip().lower()
    txt = re.sub(r"<think>.*?</think>", "", txt, flags=re.DOTALL).strip()
    first = re.split(r"[\s,.:;!?\n]+", txt)[0] if txt else ""
    if first in DOMAINS_10:
        return first
    for d in DOMAINS_10:
        if d in txt:
            return d
    if "multi-app" in txt or "multiapp" in txt or "multi app" in txt:
        return "multi_apps"
    if "calc" in txt or "spreadsheet" in txt:
        return "libreoffice_calc"
    if "impress" in txt or "slide" in txt or "presentation" in txt:
        return "libreoffice_impress"
    if "writer" in txt:
        return "libreoffice_writer"
    if "code" in txt or "vscode" in txt:
        return "vs_code"
    return "os"


def build_router10_prompt_str(instruction: str, has_image: bool = True) -> str:
    """Deterministic Qwen3.5 `enable_thinking=False` chat prompt identical in train and vLLM serve."""
    vision_prefix = "<|vision_start|><|image_pad|><|vision_end|>" if has_image else ""
    user_content = f"{vision_prefix}{ROUTER10_PROMPT_TEMPLATE.format(instruction=instruction)}"
    return (
        f"<|im_start|>user\n{user_content}<|im_end|>\n"
        f"<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )


def _preload_png_bytes(paths: list[str], workers: int = 8) -> dict[str, bytes]:
    unique_paths = sorted(set(paths))

    def _read(p: str) -> tuple[str, bytes]:
        return p, Path(p).read_bytes()

    with ThreadPoolExecutor(max_workers=workers) as pool:
        pairs = list(pool.map(_read, unique_paths))
    return dict(pairs)


def _load_step0_train_pool(
    data_root: Path,
    exclude_tids: set[str],
    exclude_parents: set[str],
    exclude_task_ids: set[str] | None = None,
    exclude_instructions: set[str] | None = None,
) -> list[dict]:
    bad_tasks = exclude_task_ids or set()
    bad_instrs = exclude_instructions or set()
    by_tid: dict[str, dict] = {}
    for bundle in ("specialist_office", "specialist_multiapp", "general_matched_ctrl"):
        bdir = data_root / bundle
        sel = load_config(bdir / "selected-trajectories.json")
        parent_map = {r["trajectory_id"]: r["parent_id"] for r in sel["selected"]}
        task_map = {r["trajectory_id"]: r.get("task_id", "") for r in sel["selected"]}
        with (bdir / "train.jsonl").open("r", encoding="utf-8") as f:
            for line in f:
                if '"trajectory_step_index": 0' not in line and '"trajectory_step_index":0' not in line:
                    continue
                row = json.loads(line)
                if row.get("trajectory_step_index") != 0:
                    continue
                tid = row["trajectory_id"]
                pid = parent_map.get(tid, "")
                tk_id = task_map.get(tid, "")
                dom = row["domain"]
                if dom not in DOMAINS_10:
                    continue
                if tid in exclude_tids or pid in exclude_parents or tk_id in bad_tasks or tid in by_tid:
                    continue
                m = re.search(r"<\|im_start\|>user\n(.*?)<\|im_end\|>", row["prompt"], flags=re.DOTALL)
                raw_user = m.group(1) if m else row["prompt"]
                instr = extract_clean_instruction(raw_user)
                if instr.strip().lower() in bad_instrs:
                    continue
                img_path = (bdir / row["image_paths"][0]).resolve()
                by_tid[tid] = {
                    "trajectory_id": tid,
                    "parent_id": pid,
                    "task_id": tk_id,
                    "domain": dom,
                    "instruction": instr,
                    "image_path": str(img_path),
                }
    return list(by_tid.values())


def _balance_10class_pool(raw_pool: list[dict], seed: int) -> list[dict]:
    rng = random.Random(seed)
    by_dom: dict[str, list[dict]] = {d: [] for d in DOMAINS_10}
    for ex in raw_pool:
        by_dom[ex["domain"]].append(ex)

    targets = {
        "multi_apps": 440,
        "libreoffice_calc": 220,
        "libreoffice_impress": 220,
        "libreoffice_writer": 220,
        "chrome": 140,
        "os": 140,
        "vs_code": 140,
        "vlc": 130,
        "thunderbird": 120,
        "gimp": 72,  # cap repeat <= 4x on 18 unique GIMP train screenshots
    }
    out: list[dict] = []
    for dom in DOMAINS_10:
        pool = list(by_dom[dom])
        if not pool:
            raise RuntimeError(f"Empty training pool for domain={dom}")
        rng.shuffle(pool)
        tgt = min(targets[dom], len(pool) * 4)
        reps: list[dict] = []
        while len(reps) < tgt:
            chunk = list(pool)
            rng.shuffle(chunk)
            reps.extend(chunk)
        out.extend(reps[:tgt])
    return out


def _summarize_conf(conf: dict[str, Counter], classes: tuple[str, ...]) -> dict:
    tot = sum(sum(conf[c].values()) for c in classes)
    ok = sum(conf[c][c] for c in classes)
    per_c = {}
    for c in classes:
        tp = conf[c][c]
        fn = sum(conf[c].values()) - tp
        fp = sum(conf[o][c] for o in classes if o != c)
        p = tp / (tp + fp) if (tp + fp) else 0.0
        r = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * p * r / (p + r) if (p + r) else 0.0
        per_c[c] = {"tp": tp, "fp": fp, "fn": fn, "precision": round(p, 4), "recall": round(r, 4), "f1": round(f1, 4)}
    return {
        "count": tot,
        "correct": ok,
        "accuracy": round(ok / tot, 4) if tot else 0.0,
        "confusion_matrix": {t: {p: conf[t][p] for p in classes} for t in classes},
        "per_class": per_c,
    }


def _evaluate_router10(
    model,
    processor,
    val_rows: list[dict],
    router_dir: Path,
    png_cache: dict[str, bytes],
    train_parents: set[str],
    device,
) -> dict:
    import torch
    from PIL import Image

    model.eval()
    conf_dom_all = {c: Counter() for c in DOMAINS_10}
    conf_dom_fam = {c: Counter() for c in DOMAINS_10}
    conf_exp_all = {e: Counter() for e in EXPERTS_3}
    conf_exp_fam = {e: Counter() for e in EXPERTS_3}
    lat_ms = []
    errors = []

    with torch.no_grad():
        for row in val_rows:
            img_key = str((router_dir / row["step0_image_path"]).resolve())
            clean_instr = extract_clean_instruction(row["user_instruction"])
            chat_prompt = build_router10_prompt_str(clean_instr, has_image=True)
            t0 = time.monotonic()
            im = Image.open(io.BytesIO(png_cache[img_key])).convert("RGB")
            inputs = processor(text=[chat_prompt], images=[im], return_tensors="pt").to(device)
            plen = inputs["input_ids"].shape[-1]
            gen = model.generate(
                **inputs,
                max_new_tokens=16,
                do_sample=False,
                pad_token_id=processor.tokenizer.pad_token_id,
            )
            lat_ms.append((time.monotonic() - t0) * 1000.0)
            raw_out = processor.tokenizer.decode(gen[0][plen:], skip_special_tokens=True)
            pred_dom = parse_router10_label(raw_out)
            true_dom = row["domain"]
            pred_exp = DOMAIN_TO_EXPERT[pred_dom]
            true_exp = DOMAIN_TO_EXPERT[true_dom]

            conf_dom_all[true_dom][pred_dom] += 1
            conf_exp_all[true_exp][pred_exp] += 1
            is_fam = row["parent_id"] not in train_parents
            if is_fam:
                conf_dom_fam[true_dom][pred_dom] += 1
                conf_exp_fam[true_exp][pred_exp] += 1
            if pred_dom != true_dom:
                errors.append({
                    "trajectory_id": row["trajectory_id"],
                    "family_disjoint": is_fam,
                    "true_domain": true_dom,
                    "pred_domain": pred_dom,
                    "true_expert": true_exp,
                    "pred_expert": pred_exp,
                    "same_expert": pred_exp == true_exp,
                    "raw_out": raw_out.strip(),
                    "instruction": clean_instr[:180],
                })
            del inputs, gen

    dom_all = _summarize_conf(conf_dom_all, DOMAINS_10)
    dom_fam = _summarize_conf(conf_dom_fam, DOMAINS_10)
    exp_all = _summarize_conf(conf_exp_all, EXPERTS_3)
    exp_fam = _summarize_conf(conf_exp_fam, EXPERTS_3)
    lat_sorted = sorted(lat_ms)
    return {
        "domain10_val_300": dom_all,
        "domain10_family_disjoint": dom_fam,
        "expert3_dispatch_val_300": exp_all,
        "expert3_dispatch_family_disjoint": exp_fam,
        "passes_90pct_expert_gate": exp_all["accuracy"] >= 0.90 and exp_fam["accuracy"] >= 0.90,
        "latency_ms": {
            "mean": round(sum(lat_ms) / len(lat_ms), 1),
            "p50": round(lat_sorted[len(lat_sorted) // 2], 1),
            "p95": round(lat_sorted[int(0.95 * (len(lat_sorted) - 1))], 1),
        },
        "sample_errors": errors[:30],
    }


def main() -> int:
    import torch
    import torch.nn.functional as F
    from PIL import Image
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForImageTextToText, AutoProcessor, get_cosine_schedule_with_warmup

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--gbs", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    t0 = time.monotonic()
    data_root = Path(args.data_root)
    router_dir = data_root / "router_val_300"
    val_rows = [json.loads(l) for l in (router_dir / "router_eval.jsonl").read_text().splitlines() if l.strip()]
    val_tids = {r["trajectory_id"] for r in val_rows}

    val_parents = set()
    for vbundle in ("val_office", "val_multiapp", "val_nontarget"):
        sel = load_config(data_root / vbundle / "selected-trajectories.json")
        val_parents.update(r["parent_id"] for r in sel["selected"])

    # Strictly exclude all official eval328 task IDs and exact instructions (0 eval contamination)
    eval328_task_ids: set[str] = set()
    eval328_instrs: set[str] = set()
    splits_path = Path(__file__).resolve().parents[2] / "configs/eval/osworld-stage3-splits.json"
    if splits_path.is_file():
        sp = json.loads(splits_path.read_text())
        for k in ("eval64", "test100", "rl_train164"):
            for item in sp.get(k, []):
                if item.get("osworld_id"):
                    eval328_task_ids.add(item["osworld_id"])
                if item.get("task_id"):
                    eval328_task_ids.add(item["task_id"])
                if item.get("instruction"):
                    eval328_instrs.add(item["instruction"].strip().lower())

    raw_pool = _load_step0_train_pool(
        data_root,
        exclude_tids=val_tids,
        exclude_parents=val_parents,
        exclude_task_ids=eval328_task_ids,
        exclude_instructions=eval328_instrs,
    )
    train_examples = _balance_10class_pool(raw_pool, seed=args.seed)
    train_parents = {ex["parent_id"] for ex in train_examples}
    assert not ({ex["trajectory_id"] for ex in train_examples} & val_tids)
    assert not (train_parents & val_parents)
    assert not ({ex["task_id"] for ex in train_examples} & eval328_task_ids)
    assert not ({ex["instruction"].strip().lower() for ex in train_examples} & eval328_instrs)

    all_img_paths = [ex["image_path"] for ex in train_examples] + [
        str((router_dir / r["step0_image_path"]).resolve()) for r in val_rows
    ]
    t_io = time.monotonic()
    png_cache = _preload_png_bytes(all_img_paths, workers=8)
    io_mb = sum(len(b) for b in png_cache.values()) / (1024 * 1024)
    print(
        f"[router10_lora] Preloaded {len(png_cache)} unique PNGs ({io_mb:.1f} MiB) in {time.monotonic()-t_io:.1f}s | "
        f"Raw={dict(sorted(Counter(ex['domain'] for ex in raw_pool).items()))} | "
        f"Balanced={len(train_examples)} ({dict(sorted(Counter(ex['domain'] for ex in train_examples).items()))})",
        flush=True,
    )

    device = torch.device("cuda:0")
    torch.manual_seed(args.seed)
    processor = AutoProcessor.from_pretrained(args.model_path, local_files_only=True, trust_remote_code=False)
    base = AutoModelForImageTextToText.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16,
        local_files_only=True,
        trust_remote_code=False,
        attn_implementation="sdpa",
    ).to(device)
    base.config.use_cache = False

    target_modules = [
        name for name, mod in base.named_modules()
        if "visual" not in name and any(name.endswith("." + t) for t in SAFE8_TARGETS)
        and isinstance(mod, torch.nn.Linear)
    ]
    model = get_peft_model(
        base,
        LoraConfig(
            r=64,
            lora_alpha=128,
            lora_dropout=0.05,
            target_modules=target_modules,
            bias="none",
            task_type="CAUSAL_LM",
        ),
    )
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    rng = random.Random(args.seed)
    steps_per_epoch = math.ceil(len(train_examples) / args.gbs)
    total_steps = steps_per_epoch * args.epochs
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        betas=(0.9, 0.95),
        weight_decay=0.1,
    )
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(4, int(0.10 * total_steps)),
        num_training_steps=total_steps,
    )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    im_end_id = processor.tokenizer.convert_tokens_to_ids("<|im_end|>")
    epoch_reports = []
    best_score = -1.0
    best_ep = 0
    global_step = 0

    for ep in range(1, args.epochs + 1):
        model.train()
        order = list(train_examples)
        rng.shuffle(order)
        ep_loss_sum = 0.0
        optimizer.zero_grad()

        for idx, ex in enumerate(order, 1):
            chat_prompt = build_router10_prompt_str(ex["instruction"], has_image=True)
            target_ids = processor.tokenizer.encode(ex["domain"], add_special_tokens=False) + [im_end_id]
            im = Image.open(io.BytesIO(png_cache[ex["image_path"]])).convert("RGB")
            prefix = processor(text=[chat_prompt], images=[im], return_tensors="pt")
            prefix_ids = prefix["input_ids"][0].tolist()
            full_ids = prefix_ids + target_ids
            batch = dict(prefix)
            batch["input_ids"] = torch.tensor([full_ids], dtype=prefix["input_ids"].dtype)
            for k in ("attention_mask", "token_type_ids", "mm_token_type_ids"):
                if k in batch:
                    fill = 1 if k == "attention_mask" else 0
                    tail = torch.full((1, len(target_ids)), fill, dtype=batch[k].dtype)
                    batch[k] = torch.cat([batch[k], tail], dim=-1)
            batch = {k: v.to(device) for k, v in batch.items()}
            labels = torch.tensor([target_ids], dtype=torch.long, device=device)
            width = len(target_ids) + 1

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(**batch, logits_to_keep=width, use_cache=False).logits[:, :-1]
                loss = F.cross_entropy(logits.float().flatten(0, 1), labels.flatten(), reduction="mean")
            is_boundary = (idx % args.gbs == 0) or (idx == len(order))
            cur_bs = args.gbs if (idx % args.gbs == 0) else (idx % args.gbs)
            (loss / cur_bs).backward()
            ep_loss_sum += float(loss.item())
            del batch, logits, loss, labels

            if is_boundary:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                global_step += 1
                if global_step % 25 == 0 or idx == len(order):
                    print(
                        f"[router10_lora] ep={ep} step={global_step}/{total_steps} "
                        f"avg_loss={ep_loss_sum/idx:.4f} lr={scheduler.get_last_lr()[0]:.2e} "
                        f"elapsed={time.monotonic()-t0:.1f}s",
                        flush=True,
                    )

        ep_ckpt = out_dir / f"epoch-{ep}"
        shutil.rmtree(ep_ckpt, ignore_errors=True)
        model.save_pretrained(ep_ckpt, safe_serialization=True)
        processor.save_pretrained(ep_ckpt)

        print(f"\n=== Evaluating router10_lora Epoch {ep} on router_val_300 ===", flush=True)
        val_res = _evaluate_router10(model, processor, val_rows, router_dir, png_cache, train_parents, device)
        val_res["epoch"] = ep
        val_res["global_step"] = global_step
        val_res["mean_train_loss"] = round(ep_loss_sum / len(order), 5)
        val_res["checkpoint"] = str(ep_ckpt)
        epoch_reports.append(val_res)
        print(
            f"[router10_lora ep={ep}] dom10_300={val_res['domain10_val_300']['accuracy']:.4f} "
            f"| dom10_fam={val_res['domain10_family_disjoint']['accuracy']:.4f} "
            f"| exp3_300={val_res['expert3_dispatch_val_300']['accuracy']:.4f} "
            f"| exp3_fam={val_res['expert3_dispatch_family_disjoint']['accuracy']:.4f}",
            flush=True,
        )
        score = val_res["expert3_dispatch_family_disjoint"]["accuracy"] + 0.5 * val_res["domain10_family_disjoint"]["accuracy"]
        if score > best_score:
            best_score = score
            best_ep = ep
            best_dir = out_dir / "adapter"
            shutil.rmtree(best_dir, ignore_errors=True)
            shutil.copytree(ep_ckpt, best_dir)

    report = {
        "schema_version": 1,
        "router_kind": "supervised_multimodal_router10_lora_safe8_r64",
        "domains_10": list(DOMAINS_10),
        "domain_to_expert": DOMAIN_TO_EXPERT,
        "train_examples": len(train_examples),
        "lora_modules": len(target_modules),
        "lr": args.lr,
        "gbs": args.gbs,
        "epochs": args.epochs,
        "elapsed_seconds": round(time.monotonic() - t0, 1),
        "best_epoch": best_ep,
        "best_adapter": str(out_dir / "adapter"),
        "epoch_reports": epoch_reports,
    }
    write_json(out_dir / "router10-lora-results.json", report)
    print("\n=== STAGE 6 10-APP ROUTER_LORA COMPLETE ===", flush=True)
    print(json.dumps({k: v for k, v in report.items() if k != "epoch_reports"}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
