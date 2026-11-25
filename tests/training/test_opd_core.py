"""Unit tests for OPD log-space Top-K + Tail JSD_0.5, turn alignment, episode-then-turn updates, and records."""
from __future__ import annotations

import io
import math
from pathlib import Path
from types import SimpleNamespace

from PIL import Image
import pytest
import torch
import torch.nn as nn

from g1.runtime.rollouts.records import (
    EpisodeRecord,
    TurnRecord,
    extract_think_chars,
    load_episode_record,
    save_episode_record,
)
from g1.training.opd.learner import OPDLoRALearner, cosine_warmup_lr
from g1.training.opd.objective import (
    ReverseKLLoss,
    TopKTailJSDLoss,
    aggregate_episode_then_turn,
    pack_teacher_topk,
)
from g1.training.opd.teacher import build_turn_model_inputs, forward_response_logits


def test_pack_teacher_topk_zero_cancellation_and_no_double_count():
    torch.manual_seed(0)
    L, V, K = 6, 64, 8
    logits = torch.randn(L, V) * 2.0
    # Extreme peak on row 0 to stress-test zero cancellation in OTHER.
    logits[0, :] = -15.0
    logits[0, 3] = 20.0
    # Target token in Top-K on even rows, outside Top-K on odd rows.
    top_ids = torch.topk(logits, k=K, dim=-1).indices
    bottom_ids = torch.topk(-logits, k=1, dim=-1).indices.squeeze(-1)
    target_ids = torch.where(torch.arange(L) % 2 == 0, top_ids[:, 0], bottom_ids)

    packed = pack_teacher_topk(logits, target_ids, k=K, tau=1.0)
    assert packed.support_ids.shape == (L, K + 1)
    assert packed.support_valid.shape == (L, K + 1)
    for row in range(L):
        if row % 2 == 0:
            assert not packed.support_valid[row, K].item()
        else:
            assert packed.support_valid[row, K].item()
            assert packed.support_ids[row, K].item() == target_ids[row].item()
        valid_probs = torch.exp(packed.teacher_log_probs[row][packed.support_valid[row]]).sum()
        other_prob = torch.exp(packed.teacher_log_other[row])
        assert torch.isclose(valid_probs + other_prob, torch.tensor(1.0), atol=1e-5)
        assert torch.isfinite(packed.teacher_log_other[row])


def test_jsd_exact_value_bounds_and_non_topk_gradient_flow():
    torch.manual_seed(7)
    L, V, K = 5, 32, 6
    t_logits = torch.randn(L, V)
    target_ids = torch.randint(0, V, (L,))
    targets = pack_teacher_topk(t_logits, target_ids, k=K, tau=1.0)

    loss_fn = TopKTailJSDLoss(beta=0.5)
    # Identity: JSD(p, p) == 0.
    same = loss_fn.compute_turn_loss(t_logits.clone(), targets)
    assert abs(same.mean_jsd) < 1e-6

    # Arbitrary student logits: verify bounded in [0, log 2] & exact match to explicit formula.
    s_logits = torch.randn(L, V, requires_grad=True)
    out = loss_fn.compute_turn_loss(s_logits, targets)
    assert 0.0 <= out.mean_jsd <= math.log(2.0) + 1e-6

    # Independent reference calculation in float64.
    p_full = torch.softmax(t_logits.double(), dim=-1)
    q_full = torch.softmax(s_logits.detach().double(), dim=-1)
    ref_per_tok = []
    for i in range(L):
        s_idx = set(targets.support_ids[i][targets.support_valid[i]].tolist())
        p_b = [p_full[i, j].item() for j in s_idx] + [sum(p_full[i, j].item() for j in range(V) if j not in s_idx)]
        q_b = [q_full[i, j].item() for j in s_idx] + [sum(q_full[i, j].item() for j in range(V) if j not in s_idx)]
        jsd = 0.0
        for p, q in zip(p_b, q_b):
            m = 0.5 * (p + q)
            if p > 0:
                jsd += 0.5 * p * math.log(p / m)
            if q > 0:
                jsd += 0.5 * q * math.log(q / m)
        ref_per_tok.append(jsd)
    assert abs(out.mean_jsd - sum(ref_per_tok) / L) < 1e-5

    # Verify finite gradients flow to BOTH Top-K tokens AND non-Top-K OTHER tokens!
    out.loss.backward()
    assert s_logits.grad is not None
    assert torch.isfinite(s_logits.grad).all()
    for i in range(L):
        s_idx = set(targets.support_ids[i][targets.support_valid[i]].tolist())
        non_s = [j for j in range(V) if j not in s_idx]
        assert s_logits.grad[i, non_s].abs().max().item() > 1e-6

    # Pluggable ReverseKLLoss also produces finite loss & grads.
    s_logits2 = torch.randn(L, V, requires_grad=True)
    rk_out = ReverseKLLoss().compute_turn_loss(s_logits2, targets)
    rk_out.loss.backward()
    assert torch.isfinite(rk_out.loss) and torch.isfinite(s_logits2.grad).all()


def test_episode_then_turn_normalization_and_lr_schedule():
    # Episode 1 has 1 turn (loss 1.0), Episode 2 has 3 turns (losses 0.2, 0.2, 0.2).
    # Episode-then-turn mean must be 0.5 * (1.0 + 0.2) = 0.6 (NOT token/turn-flat (1.0+0.6)/4 = 0.4).
    agg = aggregate_episode_then_turn([
        [torch.tensor(1.0)],
        [torch.tensor(0.2), torch.tensor(0.2), torch.tensor(0.2)],
    ])
    assert abs(agg.item() - 0.6) < 1e-6
    assert abs(cosine_warmup_lr(0, 20, 1.5e-5, warmup_ratio=0.1) - 0.75e-5) < 1e-12
    assert abs(cosine_warmup_lr(1, 20, 1.5e-5, warmup_ratio=0.1) - 1.5e-5) < 1e-12
    assert abs(cosine_warmup_lr(20, 20, 1.5e-5, warmup_ratio=0.1, min_ratio=0.1) - 0.15e-5) < 1e-12


class _TinyProcessor:
    def __call__(self, text, images=None, return_tensors="pt", **_kw):
        ids = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
        out = {"input_ids": ids, "attention_mask": torch.ones_like(ids)}
        if images:
            out["mm_token_type_ids"] = torch.tensor([[0, 1, 1, 0]], dtype=torch.long)
        return out


class _TinyCausalModel(nn.Module):
    def __init__(self, vocab: int = 32, dim: int = 16):
        super().__init__()
        self.base_embed = nn.Embedding(vocab, dim)
        for p in self.base_embed.parameters():
            p.requires_grad_(False)
        self.lora_a = nn.Linear(dim, 4, bias=False)
        self.lora_b = nn.Linear(4, vocab, bias=False)
        nn.init.normal_(self.lora_b.weight, std=0.02)

    def forward(self, input_ids, attention_mask=None, logits_to_keep=None, **_kw):
        h = self.base_embed(input_ids)
        logits = self.lora_b(self.lora_a(h))
        if logits_to_keep is not None:
            logits = logits[:, -logits_to_keep:, :]
        return SimpleNamespace(logits=logits)

    def save_pretrained(self, path: str):
        p = Path(path)
        p.mkdir(parents=True, exist_ok=True)
        torch.save({"lora_a": self.lora_a.state_dict(), "lora_b": self.lora_b.state_dict()}, p / "adapter_model.bin")


def test_turn_input_alignment_and_learner_update_and_record_roundtrip(tmp_path):
    img_path = tmp_path / "shot.png"
    Image.new("RGB", (16, 16), color=(10, 20, 30)).save(img_path)

    turn = TurnRecord(
        turn_index=1,
        prompt_text="<|im_start|>user\n<|image_pad|>Click<|im_end|>\n<|im_start|>assistant\n",
        image_paths=["shot.png"],
        response_text="<think>Look at button</think><tool_call>click</tool_call>",
        output_ids=[5, 6, 7],
        behavior_logprobs=[-3.4, -3.5, -3.6],
        finish_reason="stop",
        think_chars=extract_think_chars("<think>Look at button</think><tool_call>click</tool_call>"),
    )
    assert turn.think_chars == len("Look at button")

    proc = _TinyProcessor()
    inputs, target_ids = build_turn_model_inputs(proc, turn, tmp_path)
    # Prompt has 4 tokens [1,2,3,4], output has 3 tokens [5,6,7].
    # Shifted input_ids must be [1,2,3,4,5,6] (len 6), last 3 positions predict [5,6,7].
    assert inputs["input_ids"].tolist() == [[1, 2, 3, 4, 5, 6]]
    assert inputs["mm_token_type_ids"].tolist() == [[0, 1, 1, 0, 0, 0]]
    assert target_ids.tolist() == [5, 6, 7]

    ep = EpisodeRecord(
        episode_id="ep-1",
        run_id="run-1",
        task_id="t1",
        application="chrome",
        split="dev",
        seed=101,
        policy_version=0,
        lora_path="opd_v0",
        status="completed",
        reward=1.0,
        success=True,
        instruction="Click button",
        turns=[turn],
        episode_dir=str(tmp_path),
    )
    saved = save_episode_record(ep, tmp_path / "episode.json")
    loaded = load_episode_record(saved)
    assert loaded.episode_id == ep.episode_id and loaded.turns[0].output_ids == [5, 6, 7]

    model = _TinyCausalModel()
    logits = forward_response_logits(model, inputs, len(turn.output_ids), "cpu")
    assert logits.shape == (3, 32)

    teacher_logits = torch.randn(3, 32)
    targets = pack_teacher_topk(teacher_logits, target_ids, k=8)

    learner = OPDLoRALearner(
        model_path="unused",
        processor=proc,
        target_modules=["lora_a", "lora_b"],
        output_dir=tmp_path / "run",
        device="cpu",
        lr=1e-2,
        total_updates=4,
        model=model,
    )
    stats = learner.update_on_batch([ep], [[targets]])
    assert stats["policy_version"] == 1
    assert stats["lora_changed"] is True
    assert stats["base_unchanged"] is True
    assert stats["max_logprob_drift"] is not None
    v1_dir = learner.publish_adapter(1)
    assert (v1_dir / "adapter_model.bin").is_file()
    assert (v1_dir / "g1_adapter_meta.json").is_file()


def test_extract_think_chars_qwen35_prompt_prefix_format():
    assert extract_think_chars("<think>hello world</think>action") == 11
    assert extract_think_chars("reasoning from prompt prefix</think>\n<tool_call>") == len("reasoning from prompt prefix")
    assert extract_think_chars("<think>unterminated") == len("unterminated")
    assert extract_think_chars("no think tags") == 0

