#!/usr/bin/env python3
"""Train & validate a lightweight multimodal `router_lora` (safe8 r=64) for Step-0 routing.

Triggered because Zero-Shot `Qwen3.5-4B` Base Router scored 75.67% on `router_val_300`
(failing our >=90% gate: 48% multi_apps recall, 79% office recall due to text-only bias).

Trains on strictly Stage-2-train Step-0 `(1920x1080 screenshot + instruction) -> route`
pairs (0 trajectory overlap with `router_val_300`, 0 parent-family overlap with the
family-disjoint validation subset), evaluates BOTH:
  1. Full `router_val_300` (300 unseen trajs, 0 traj overlap)
  2. Strict Family-Disjoint subset (0 `parent_id` overlap with train!)
after Epoch 1 and Epoch 2, and saves the winning `router_lora` adapter for live
multi-LoRA serving inside `vLLM 0.34.0 --enable-lora`.
"""
from __future__ import annotations

import argparse
from collections import Counter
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
from scripts.nersc.stage2_soup_and_router import (
    ROUTER_PROMPT_TEMPLATE,
    extract_clean_instruction,
    parse_router_label,
)

OFFICE_DOMAINS = {"libreoffice_calc", "libreoffice_impress", "libreoffice_writer"}
MULTIAPP_DOMAINS = {"multi_apps"}
SAFE8_TARGETS = [
    "down_proj", "gate_proj", "k_proj", "o_proj", "out_proj", "q_proj", "up_proj", "v_proj",
]


def _route_label(domain: str) -> str:
    if domain in OFFICE_DOMAINS:
        return "office"
    if domain in MULTIAPP_DOMAINS:
        return "multi_apps"
    return "general"


def _load_step0_train_pool(data_root: Path, exclude_tids: set[str], exclude_parents: set[str]) -> list[dict]:
    """Extract unique Step-0 (image + cleaned instruction + route) pairs from Stage 2 train splits."""
    by_tid: dict[str, dict] = {}
    for bundle in ("specialist_office", "specialist_multiapp", "general_matched_ctrl"):
        bdir = data_root / bundle
        sel = load_config(bdir / "selected-trajectories.json")
        parent_map = {r["trajectory_id"]: r["parent_id"] for r in sel["selected"]}
        with (bdir / "train.jsonl").open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                if row.get("trajectory_step_index") != 0:
                    continue
                tid = row["trajectory_id"]
                pid = parent_map.get(tid, "")
                if tid in exclude_tids or pid in exclude_parents or tid in by_tid:
                    continue
                # Extract clean instruction from rendered turn-0 prompt
                m = re.search(r"<\|im_start\|>user\n(.*?)<\|im_end\|>", row["prompt"], flags=re.DOTALL)
                raw_user = m.group(1) if m else row["prompt"]
                instr = extract_clean_instruction(raw_user)
                img_path = (bdir / row["image_paths"][0]).resolve()
                by_tid[tid] = {
                    "trajectory_id": tid,
                    "parent_id": pid,
                    "domain": row["domain"],
                    "true_route": _route_label(row["domain"]),
                    "instruction": instr,
                    "image_path": str(img_path),
                }
    return list(by_tid.values())


def _build_chat_prompt(processor, instruction: str) -> str:
    prompt_text = ROUTER_PROMPT_TEMPLATE.format(instruction=instruction)
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": prompt_text},
            ],
        }
    ]
    return processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def _evaluate_router(model, processor, val_rows: list[dict], router_dir: Path, train_parents: set[str], device) -> dict:
    import torch
    from PIL import Image

    model.eval()
    classes = ("office", "multi_apps", "general")
    conf_all = {c: Counter() for c in classes}
    conf_fam = {c: Counter() for c in classes}
    dom_ok = Counter()
    dom_tot = Counter()
    lat_ms = []
    errors = []

    with torch.no_grad():
        for row in val_rows:
            img_path = router_dir / row["step0_image_path"]
            clean_instr = extract_clean_instruction(row["user_instruction"])
            chat_prompt = _build_chat_prompt(processor, clean_instr)
            t0 = time.monotonic()
            with Image.open(img_path) as im:
                inputs = processor(text=[chat_prompt], images=[im.convert("RGB")], return_tensors="pt").to(device)
            plen = inputs["input_ids"].shape[-1]
            gen = model.generate(
                **inputs,
                max_new_tokens=16,
                do_sample=False,
                pad_token_id=processor.tokenizer.pad_token_id,
            )
            lat_ms.append((time.monotonic() - t0) * 1000.0)
            raw_out = processor.tokenizer.decode(gen[0][plen:], skip_special_tokens=True)
            pred = parse_router_label(raw_out)
            true = row["true_route"]
            conf_all[true][pred] += 1
            is_fam_disjoint = row["parent_id"] not in train_parents
            if is_fam_disjoint:
                conf_fam[true][pred] += 1
            dom_tot[row["domain"]] += 1
            if pred == true:
                dom_ok[row["domain"]] += 1
            else:
                errors.append({
                    "trajectory_id": row["trajectory_id"],
                    "domain": row["domain"],
                    "family_disjoint": is_fam_disjoint,
                    "true": true,
                    "pred": pred,
                    "raw_out": raw_out.strip(),
                    "instruction": clean_instr[:200],
                })
            del inputs, gen

    def summarize(conf):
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

    all_s = summarize(conf_all)
    fam_s = summarize(conf_fam)
    lat_sorted = sorted(lat_ms)
    return {
        "full_router_val_300": all_s,
        "strict_family_disjoint_val": fam_s,
        "passes_90pct_gate": all_s["accuracy"] >= 0.90 and fam_s["accuracy"] >= 0.90,
        "per_domain_accuracy": {
            d: {"correct": dom_ok[d], "total": dom_tot[d], "acc": round(dom_ok[d] / dom_tot[d], 4)}
            for d in sorted(dom_tot)
        },
        "latency_ms": {
            "mean": round(sum(lat_ms) / len(lat_ms), 1),
            "p50": round(lat_sorted[len(lat_sorted) // 2], 1),
        },
        "sample_errors": errors[:25],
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

    # Strictly exclude ALL held-out val parent families too
    val_parents = set()
    for vbundle in ("val_office", "val_multiapp", "val_nontarget"):
        sel = load_config(data_root / vbundle / "selected-trajectories.json")
        val_parents.update(r["parent_id"] for r in sel["selected"])

    raw_pool = _load_step0_train_pool(data_root, exclude_tids=val_tids, exclude_parents=val_parents)
    by_cls: dict[str, list[dict]] = {"office": [], "multi_apps": [], "general": []}
    for ex in raw_pool:
        by_cls[ex["true_route"]].append(ex)

    rng = random.Random(args.seed)
    per_cls = min(len(by_cls["office"]), len(by_cls["multi_apps"]), len(by_cls["general"]))
    # Upsample general gently if smaller so all 3 classes have exact equal balance (cap at 750/class)
    target_per_cls = min(750, max(per_cls, 650))
    train_examples: list[dict] = []
    for cls in ("office", "multi_apps", "general"):
        pool = list(by_cls[cls])
        rng.shuffle(pool)
        if len(pool) >= target_per_cls:
            train_examples.extend(pool[:target_per_cls])
        else:
            reps = list(pool)
            while len(reps) < target_per_cls:
                extra = list(pool)
                rng.shuffle(extra)
                reps.extend(extra)
            train_examples.extend(reps[:target_per_cls])

    train_parents = {ex["parent_id"] for ex in train_examples}
    assert not ({ex["trajectory_id"] for ex in train_examples} & val_tids)
    assert not (train_parents & val_parents)

    print(
        f"[router_lora] Raw unique train pool={Counter(ex['true_route'] for ex in raw_pool)} | "
        f"Balanced train={len(train_examples)} ({target_per_cls}/class) | "
        f"Val={len(val_rows)} (strict family-disjoint={sum(1 for r in val_rows if r['parent_id'] not in train_parents)})",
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

    # Restrict strictly to text backbone safe8 modules (vision frozen, exact vLLM parity!)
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
    best_acc = -1.0
    best_ep = 0
    global_step = 0

    for ep in range(1, args.epochs + 1):
        model.train()
        order = list(train_examples)
        rng.shuffle(order)
        ep_loss_sum = 0.0
        ep_steps = 0
        optimizer.zero_grad()

        for idx, ex in enumerate(order, 1):
            chat_prompt = _build_chat_prompt(processor, ex["instruction"])
            target_ids = processor.tokenizer.encode(ex["true_route"], add_special_tokens=False) + [im_end_id]
            with Image.open(ex["image_path"]) as im:
                prefix = processor(text=[chat_prompt], images=[im.convert("RGB")], return_tensors="pt")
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
                ep_steps += 1
                if global_step % 25 == 0 or idx == len(order):
                    print(
                        f"[router_lora] ep={ep} step={global_step}/{total_steps} "
                        f"avg_loss={ep_loss_sum/idx:.4f} lr={scheduler.get_last_lr()[0]:.2e} "
                        f"elapsed={time.monotonic()-t0:.1f}s",
                        flush=True,
                    )

        ep_ckpt = out_dir / f"epoch-{ep}"
        shutil.rmtree(ep_ckpt, ignore_errors=True)
        model.save_pretrained(ep_ckpt, safe_serialization=True)
        processor.save_pretrained(ep_ckpt)

        print(f"\n=== Evaluating router_lora Epoch {ep} on router_val_300 ===", flush=True)
        val_res = _evaluate_router(model, processor, val_rows, router_dir, train_parents, device)
        val_res["epoch"] = ep
        val_res["global_step"] = global_step
        val_res["mean_train_loss"] = round(ep_loss_sum / len(order), 5)
        val_res["checkpoint"] = str(ep_ckpt)
        epoch_reports.append(val_res)
        print(
            f"[router_lora ep={ep}] full_300={val_res['full_router_val_300']['accuracy']:.4f} "
            f"| family_disjoint={val_res['strict_family_disjoint_val']['accuracy']:.4f} "
            f"| passes_90pct={val_res['passes_90pct_gate']}",
            flush=True,
        )
        score = val_res["strict_family_disjoint_val"]["accuracy"]
        if score > best_acc:
            best_acc = score
            best_ep = ep
            best_dir = out_dir / "adapter"
            shutil.rmtree(best_dir, ignore_errors=True)
            shutil.copytree(ep_ckpt, best_dir)

    report = {
        "schema_version": 1,
        "router_kind": "supervised_multimodal_router_lora_safe8_r64",
        "train_examples": len(train_examples),
        "target_per_class": target_per_cls,
        "lora_modules": len(target_modules),
        "lr": args.lr,
        "gbs": args.gbs,
        "epochs": args.epochs,
        "elapsed_seconds": round(time.monotonic() - t0, 1),
        "best_epoch": best_ep,
        "best_adapter": str(out_dir / "adapter"),
        "epoch_reports": epoch_reports,
    }
    write_json(out_dir / "router-lora-results.json", report)
    print("\n=== SUPERVISED MULTIMODAL ROUTER_LORA COMPLETE ===", flush=True)
    print(json.dumps({k: v for k, v in report.items() if k != "epoch_reports"}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
