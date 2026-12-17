"""Rigorous unit tests for Metaplastic Generative Sleep (MetaSleep) & Wake-Sleep optimizer modes."""

from __future__ import annotations

import random

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from metaplastic import (
    EphemeralDreamBuffer,
    GenerativeSleepEngine,
    MetaAnchorAdamW,
    MetaPlasticAdamW,
    topk_kl_loss,
    wake_dual_loss,
)
from metaplastic.sleep import _kv_generate_batch


def test_wake_dual_loss_equivalence() -> None:
    torch.manual_seed(0)
    B, L, V = 4, 16, 64
    logits = torch.randn(B, L, V, requires_grad=True)
    input_ids = torch.randint(1, V, (B, L))
    cue_lens = [2, 3, 2, 4]
    prompt_lens = [8, 9, 7, 10]
    seq_lens = [14, 16, 12, 15]

    # When alpha_gen == 0, must match standard answer-only cross_entropy exactly
    loss_dual0 = wake_dual_loss(logits, input_ids, cue_lens, prompt_lens, seq_lens, alpha_gen=0.0)
    labels = torch.full_like(input_ids, -100)
    for b in range(B):
        labels[b, prompt_lens[b]:seq_lens[b]] = input_ids[b, prompt_lens[b]:seq_lens[b]]
    loss_ref = F.cross_entropy(logits[:, :-1, :].reshape(-1, V), labels[:, 1:].reshape(-1), ignore_index=-100)
    diff = float((loss_dual0 - loss_ref).abs().item())
    assert diff < 1e-6, f"wake_dual_loss(alpha_gen=0) mismatch: {diff}"

    # When alpha_gen > 0 with separate_means=True, answer-token gradients must be IDENTICAL (0% dilution!)
    logits.grad = None
    loss_ref.backward()
    g_ans_ref = logits.grad.clone()

    logits.grad = None
    loss_dual = wake_dual_loss(logits, input_ids, cue_lens, prompt_lens, seq_lens, alpha_gen=0.25, separate_means=True)
    loss_dual.backward()
    g = logits.grad
    assert g is not None
    # Cue prediction positions (target_pos < cue_len -> shift index < cue_len - 1) must have 0 grad
    for b in range(B):
        assert float(g[b, :cue_lens[b] - 1].abs().max().item()) == 0.0
        assert float(g[b, cue_lens[b] - 1:prompt_lens[b] - 1].abs().sum().item()) > 0.0
        # Zero answer-gradient dilution: answer slice must match pure answer-only CE gradient!
        ans_grad_diff = float((g[b, prompt_lens[b] - 1:seq_lens[b] - 1] - g_ans_ref[b, prompt_lens[b] - 1:seq_lens[b] - 1]).abs().max().item())
        assert ans_grad_diff < 1e-6, f"Answer gradient diluted by prompt loss: diff={ans_grad_diff}"
        if seq_lens[b] < L:
            assert float(g[b, seq_lens[b] - 1:].abs().max().item()) == 0.0


def test_topk_kl_exact_and_gibbs() -> None:
    torch.manual_seed(42)
    B, T, V = 3, 10, 64
    teacher_logits = torch.randn(B, T, V)
    student_logits = torch.randn(B, T, V, requires_grad=True)
    weights = torch.rand(B, T)
    tau = 2.0

    # 1. Exact full-vocab KL equivalence when K == V
    t_logp_full = F.log_softmax(teacher_logits / tau, dim=-1)
    vals, idx = t_logp_full.topk(k=V, dim=-1)
    loss_fast = topk_kl_loss(student_logits, idx, vals, weights, temperature=tau)
    loss_fast.backward()
    grad_fast = student_logits.grad.clone()

    student_ref = student_logits.detach().clone().requires_grad_(True)
    q_logp = F.log_softmax(teacher_logits / tau, dim=-1)
    p_logp = F.log_softmax(student_ref / tau, dim=-1)
    kl_ref = (q_logp.exp() * (q_logp - p_logp)).sum(dim=-1)
    loss_ref = (tau * tau) * (kl_ref * weights).sum() / weights.sum()
    loss_ref.backward()

    ldiff = float((loss_fast - loss_ref).abs().item())
    gdiff = float((grad_fast - student_ref.grad).abs().max().item())
    assert ldiff < 1e-5, f"KL loss diff={ldiff}"
    assert gdiff < 1e-5, f"KL grad diff={gdiff}"

    # 2. Data Processing Inequality + Zero Sharpening Bias when K << V!
    K = 12
    vals_k, idx_k = t_logp_full.topk(k=K, dim=-1)
    vals_k_fp16 = vals_k.half()
    for trial in range(5):
        s_rand = torch.randn(B, T, V) * (trial + 1)
        val = float(topk_kl_loss(s_rand, idx_k, vals_k_fp16, weights, temperature=tau).item())
        assert val >= -1e-6, f"Partition KL non-negativity violation: {val}"

    # 3. Exact zero AND zero gradient when student == teacher EVEN FOR K << V!
    s_eq = teacher_logits.detach().clone().requires_grad_(True)
    zero_val = topk_kl_loss(s_eq, idx_k, vals_k, weights, temperature=tau)
    zero_val.backward()
    zero_grad_max = float(s_eq.grad.abs().max().item())
    assert abs(float(zero_val.item())) < 1e-5, f"Expected 0 KL for identical logits with K<<V, got {float(zero_val.item())}"
    assert zero_grad_max < 1e-5, f"Zero sharpening bias violated: grad_max={zero_grad_max}"


def test_asymmetric_wake_sleep_optimizer() -> None:
    torch.manual_seed(7)
    w_wake = nn.Parameter(torch.randn(32, 32))
    w_sleep = nn.Parameter(w_wake.detach().clone())

    opt_wake = MetaPlasticAdamW([w_wake], lr=1e-2, seed=1, sleep_gate_floor=1.0, sleep_lr_scale=1.0)
    opt_sleep = MetaPlasticAdamW([w_sleep], lr=1e-2, seed=1, sleep_gate_floor=1.0, sleep_lr_scale=1.0)

    # First consolidate synapses identically for 45 wake steps
    for step in range(45):
        g = -w_wake.detach() * 0.5  # strong positive directional utility (-g*w > 0)
        w_wake.grad = g.clone()
        w_sleep.grad = g.clone()
        opt_wake.step(loss=1.0 - 0.01 * step, mode="wake")
        opt_sleep.step(loss=1.0 - 0.01 * step, mode="wake")

    c_before = opt_sleep.state[w_sleep]["c_slow"].clone()
    surprise_before = opt_sleep.last_surprise
    assert float(c_before.max().item()) > 0.40, "Expected synapses to consolidate during wake"

    # Now apply an identical repair gradient: mode="sleep" must NOT be blocked by high consolidation,
    # must NOT perturb surprise, and must NEVER decay c_slow downward!
    repair_g = torch.ones_like(w_wake) * 0.5
    w_wake.grad = repair_g.clone()
    w_sleep.grad = repair_g.clone()
    w_wake_pre = w_wake.detach().clone()
    w_sleep_pre = w_sleep.detach().clone()

    opt_wake.step(loss=10.0, mode="wake")
    opt_sleep.step(loss=10.0, mode="sleep")

    assert opt_sleep.last_surprise == surprise_before, "Sleep step must not distort wake surprise tracker!"
    c_after = opt_sleep.state[w_sleep]["c_slow"]
    assert float((c_after - c_before).min().item()) >= -1e-7, "Sleep must perform upward-only NREM capture!"

    hi_mask = c_before > 0.35
    assert bool(hi_mask.any().item()), "Expected non-empty high-consolidation mask"
    delta_wake_hi = float((w_wake.detach() - w_wake_pre)[hi_mask].abs().mean().item())
    delta_sleep_hi = float((w_sleep.detach() - w_sleep_pre)[hi_mask].abs().mean().item())
    assert delta_sleep_hi > delta_wake_hi, f"Sleep calibration should exceed wake on consolidated weights ({delta_sleep_hi} vs {delta_wake_hi})"

    # Test MetaAnchorAdamW compact mode sleep_step doesn't crash and stays finite
    p_anc = nn.Parameter(torch.randn(16, 16))
    opt_anc = MetaAnchorAdamW([p_anc], lr=1e-2, seed=2, state_mode="compact", state_device="cpu")
    p_anc.grad = torch.randn_like(p_anc)
    opt_anc.step(loss=1.2, mode="wake")
    p_anc.grad = torch.randn_like(p_anc)
    opt_anc.sleep_step(loss=0.4)
    assert torch.isfinite(p_anc).all()


def test_kv_generation_and_sleep_engine_end_to_end() -> None:
    transformers = pytest.importorskip("transformers")
    LlamaConfig = transformers.LlamaConfig
    LlamaForCausalLM = transformers.LlamaForCausalLM

    class ByteTok:
        eos_token_id = 10
        pad_token_id = 0
        bos_token_id = 1

        def encode(self, s: str, add_special_tokens: bool = False) -> list[int]:
            return [min(ord(c), 127) for c in s]

        def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
            return "".join(chr(max(0, min(127, i))) for i in ids if i != self.eos_token_id)

    torch.manual_seed(123)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = ByteTok()
    cfg = LlamaConfig(
        vocab_size=128,
        hidden_size=96,
        intermediate_size=192,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=256,
    )
    model = LlamaForCausalLM(cfg).to(dev)
    model.eval()

    # 1. Verify left-padded KV-cached batched greedy decoding matches single-sequence decoding (RoPE exactness)
    p1 = tok.encode("[T1] A=2 B=3 => ")
    p2 = tok.encode("[T1] A=10 B=20 C=30 => ")
    b_ids, b_lps, _ = _kv_generate_batch(
        model, [p1, p2], max_new_tokens=6, eos_token_id=10, pad_token_id=0,
        device=dev, amp_dtype=torch.float32, temperature=0.0,
    )
    s1_ids, s1_lps, _ = _kv_generate_batch(
        model, [p1], max_new_tokens=6, eos_token_id=10, pad_token_id=0,
        device=dev, amp_dtype=torch.float32, temperature=0.0,
    )
    s2_ids, s2_lps, _ = _kv_generate_batch(
        model, [p2], max_new_tokens=6, eos_token_id=10, pad_token_id=0,
        device=dev, amp_dtype=torch.float32, temperature=0.0,
    )
    assert b_ids[0] == s1_ids[0] and b_ids[1] == s2_ids[0], f"Batched RoPE mismatch: {b_ids} vs {[s1_ids[0], s2_ids[0]]}"
    lp_diff = max(abs(a - b) for a, b in zip(b_lps[0], s1_lps[0]))
    assert lp_diff < 1e-4, f"Logprob RoPE diff too large: {lp_diff}"

    # 2. Briefly train model on tiny synthetic pattern so it legitimately dreams valid `=>` + `<EOS>` sequences
    if hasattr(model, "activation_checkpointing_enable"):
        model.activation_checkpointing_enable(activation_checkpointing_kwargs={"use_reentrant": False})
    else:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False
    model.train()
    opt = MetaPlasticAdamW(model.parameters(), lr=3e-3, seed=1)
    examples = [f"[T1] X={i} Y={i+1} => Z={2*i+1}" for i in range(1, 9)]
    cue_len = len(tok.encode("[T1]"))
    for _ in range(45):
        opt.zero_grad(set_to_none=True)
        seqs, p_lens, s_lens = [], [], []
        for ex in examples:
            p_str, a_str = ex.split(" => ")
            p_ids = tok.encode(p_str + " => ")
            a_ids = tok.encode(a_str) + [tok.eos_token_id]
            seqs.append(p_ids + a_ids)
            p_lens.append(len(p_ids))
            s_lens.append(len(p_ids) + len(a_ids))
        ml = max(s_lens)
        xb = torch.tensor([s + [0] * (ml - len(s)) for s in seqs], dtype=torch.long, device=dev)
        logits = model(input_ids=xb).logits
        loss = wake_dual_loss(logits, xb, [cue_len] * len(seqs), p_lens, s_lens, alpha_gen=0.35)
        loss.backward()
        opt.step(loss=loss, mode="wake")

    # 3. Run GenerativeSleepEngine.dream_and_capture & verify gradient checkpointing restoration + Soft KL step
    engine = GenerativeSleepEngine(
        separator=" => ", alpha_gen=0.35, topk=16, rem_temperature=0.8,
        max_prompt_tokens=32, max_answer_tokens=20, gen_batch_size=16,
    )
    engine.register_cue("[T1]")
    buf, stats = engine.dream_and_capture(
        model, tok, dreams_per_cue=12, general_dreams=4,
        capture_soft_topk=True, use_epistemic_filter=True, seed=1, amp_dtype=torch.float32,
    )
    assert model.training is True, "Must restore model.train() state"
    assert model.config.use_cache is False, "Must restore model.config.use_cache"
    is_ckpt = (
        bool(model.is_activation_checkpointing)
        if hasattr(model, "is_activation_checkpointing")
        else bool(model.is_gradient_checkpointing)
    )
    assert is_ckpt is True, "Must restore activation/gradient checkpointing"
    assert len(buf) > 0, f"Expected non-empty dream buffer, stats={stats}"
    assert buf.memory_bytes() > 0

    batch = buf.sample_batch(4, random.Random(1), device=dev, alpha_gen=0.35)
    opt.zero_grad(set_to_none=True)
    logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
    loss_kl = engine.compute_sleep_loss(logits, batch, mode="soft_kl")
    loss_ce = engine.compute_sleep_loss(logits, batch, mode="hard_ce")
    assert torch.isfinite(loss_kl) and float(loss_kl.item()) < 0.05, f"Self-KL should start near 0, got {float(loss_kl.item())}"
    assert torch.isfinite(loss_ce)
    loss_kl.backward()
    opt.sleep_step(loss=loss_kl)

    buf.clear()
    assert len(buf) == 0 and buf.memory_bytes() == 0
