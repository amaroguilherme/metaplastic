"""Model-agnostic Metaplastic Generative Sleep (MetaSleep) engine for PyTorch Causal LMs.

Provides zero-raw-data, zero-extra-VRAM functional consolidation across continual task streams:
  1. ``wake_dual_loss``: causal joint Wake objective learning both P(answer | prompt) and
     P(prompt | cue) with minimal cue metadata (< 64 bytes total, 0 raw examples stored).
  2. ``GenerativeSleepEngine.dream_and_capture``: decoupled REM/NREM dreaming at task boundaries
     (exploratory high-entropy REM prompt sampling + precise greedy NREM answer completion),
     domain-agnostic information-theoretic epistemic filtering, and single-pass sparse Top-K
     teacher logit capture into a strictly ephemeral CPU buffer (~6 MB, deleted after each task).
  3. ``topk_kl_loss``: exact full-vocabulary Top-K KL functional distillation (strictly >= 0 by
     Gibbs' inequality, compressing teacher storage > 4,000x without allocating a second full-vocab
     log-softmax tensor).
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


# ===========================================================================
# 1. Causal Wake & Sleep Functional Losses
# ===========================================================================

def wake_dual_loss(
    logits: torch.Tensor,
    input_ids: torch.Tensor,
    cue_lens: list[int] | torch.Tensor,
    prompt_lens: list[int] | torch.Tensor,
    seq_lens: list[int] | torch.Tensor,
    alpha_gen: float = 0.20,
    separate_means: bool = True,
) -> torch.Tensor:
    """Dual-objective causal Wake loss: full-strength answer CE + ``alpha_gen`` prompt CE.

    With ``separate_means=True`` (MetaSleep-v2 default), computes:
        ``mean(CE_answer) + alpha_gen * mean(CE_prompt_body)``
    so answer gradients ALWAYS keep exact ``1.0x`` scale regardless of prompt length (preventing
    long-prompt answer dilution). When ``alpha_gen == 0.0``, reduces identically to answer-only CE.
    """
    bsz, seq_len, vocab = logits.shape
    dev = logits.device
    shift_logits = logits[:, :-1, :].float()
    targets = input_ids[:, 1:]
    pos = torch.arange(1, seq_len, device=dev).unsqueeze(0).expand(bsz, -1)

    c_len = torch.as_tensor(cue_lens, device=dev, dtype=torch.long).unsqueeze(1)
    p_len = torch.as_tensor(prompt_lens, device=dev, dtype=torch.long).unsqueeze(1)
    s_len = torch.as_tensor(seq_lens, device=dev, dtype=torch.long).unsqueeze(1)

    ans_mask = ((pos >= p_len) & (pos < s_len)).float()
    prompt_mask = ((pos >= c_len) & (pos < p_len)).float()

    per_tok_ce = F.cross_entropy(
        shift_logits.reshape(-1, vocab),
        targets.reshape(-1),
        reduction="none",
    ).reshape(bsz, seq_len - 1)

    if separate_means:
        ans_loss = (per_tok_ce * ans_mask).sum() / ans_mask.sum().clamp_min(1e-8)
        if alpha_gen > 0.0 and float(prompt_mask.sum().item()) > 0.0:
            prompt_loss = (per_tok_ce * prompt_mask).sum() / prompt_mask.sum().clamp_min(1e-8)
            return ans_loss + float(alpha_gen) * prompt_loss
        return ans_loss

    weights = ans_mask + (float(alpha_gen) * prompt_mask if alpha_gen > 0.0 else 0.0)
    return (per_tok_ce * weights).sum() / weights.sum().clamp_min(1e-8)


def topk_kl_loss(
    student_logits: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_logprobs: torch.Tensor,
    weights: torch.Tensor,
    temperature: float = 2.0,
) -> torch.Tensor:
    """Memory-efficient exact (K+1)-partition full-vocab Top-K KL functional distillation.

    ``topk_logprobs`` stores exact full-vocabulary teacher log-probabilities ``log q(v; tau)`` on
    the Top-K support ``S_K``, while all remaining vocabulary tokens are grouped into an exact
    ``(K+1)``-th tail bucket ``q_tail = max(0, 1 - sum_{v in S_K} q(v))``.

    By the Data Processing Inequality, this partition KL satisfies:
      1. ``0 <= D_KL^(K+1)(q || p) <= D_KL^full(q || p)`` everywhere;
      2. **Zero sharpening bias:** ``D_KL^(K+1)(q || q) == 0`` and ``grad == 0`` identically for ANY
         ``K >= 1``, ANY vocabulary size ``V``, and ANY temperature ``tau > 0``;
      3. Compresses teacher storage by ``V / K`` (>4,700x on 152k-vocab LLMs) without materializing
         a second ``[B, L-1, V]`` log-softmax tensor.
    """
    inv_t = 1.0 / float(temperature)
    q_logp = topk_logprobs.float()
    q_prob = q_logp.exp()
    q_sum = q_prob.sum(dim=-1).clamp(0.0, 1.0)
    q_tail = (1.0 - q_sum).clamp_min(0.0)

    s_scaled = student_logits.float() * inv_t
    s_lse = torch.logsumexp(s_scaled, dim=-1, keepdim=True)
    s_gathered = s_scaled.gather(-1, topk_ids.long())
    s_logp_k = s_gathered - s_lse
    s_sum = s_logp_k.exp().sum(dim=-1).clamp(0.0, 1.0 - 1e-7)
    s_tail = (1.0 - s_sum).clamp_min(1e-7)

    kl_head = (q_prob * (q_logp - s_logp_k)).sum(dim=-1)
    q_tail_safe = q_tail.clamp_min(1e-7)
    kl_tail = torch.where(
        q_tail > 1e-6,
        q_tail * (q_tail_safe.log() - s_tail.log()),
        torch.zeros_like(q_tail),
    )
    kl_tok = (kl_head + kl_tail).clamp_min(0.0)
    w = weights.float()
    return (temperature * temperature) * (kl_tok * w).sum() / w.sum().clamp_min(1e-8)


# ===========================================================================
# 2. Ephemeral Dream Buffer (Strictly Zero Cross-Task Raw Data Storage)
# ===========================================================================

@dataclass
class DreamItem:
    cue: str
    input_ids: torch.Tensor          # [L] int32 on CPU
    cue_len: int
    prompt_len: int
    topk_ids: torch.Tensor | None    # [L-1, K] int32 on CPU (None for hard-CE baseline)
    topk_logprobs: torch.Tensor | None  # [L-1, K] float16 exact full-vocab log q(v; tau) on CPU
    epistemic_score: float           # length-normalized mean answer log-prob
    prompt_text: str = ""
    answer_text: str = ""
    is_general: bool = False


class EphemeralDreamBuffer:
    """Task-scoped ephemeral dream buffer in host RAM; call ``clear()`` after each task."""

    def __init__(self, items: list[DreamItem] | None = None, pad_token_id: int = 0) -> None:
        self.items: list[DreamItem] = list(items or [])
        self.pad_token_id = int(pad_token_id)

    def __len__(self) -> int:
        return len(self.items)

    def clear(self) -> None:
        self.items.clear()

    def memory_bytes(self) -> int:
        total = 0
        for it in self.items:
            total += it.input_ids.numel() * it.input_ids.element_size()
            if it.topk_ids is not None:
                total += it.topk_ids.numel() * it.topk_ids.element_size()
            if it.topk_logprobs is not None:
                total += it.topk_logprobs.numel() * it.topk_logprobs.element_size()
        return total

    def sample_batch(
        self,
        batch_size: int,
        rng: random.Random,
        device: torch.device,
        alpha_gen: float = 0.25,
    ) -> dict[str, Any]:
        """Sample a balanced mini-batch across task cues (reserving at most 1 slot for <BOS> general dreams)."""
        if not self.items:
            raise RuntimeError("Cannot sample from an empty EphemeralDreamBuffer")
        by_task: dict[str, list[DreamItem]] = {}
        gen_items: list[DreamItem] = []
        for it in self.items:
            if it.is_general:
                gen_items.append(it)
            else:
                by_task.setdefault(it.cue, []).append(it)

        chosen: list[DreamItem] = []
        if by_task:
            n_gen = 1 if (gen_items and batch_size >= 4) else 0
            n_task = batch_size - n_gen
            cues = list(by_task.keys())
            rng.shuffle(cues)
            for idx in range(n_task):
                c = cues[idx % len(cues)]
                chosen.append(rng.choice(by_task[c]))
            for _ in range(n_gen):
                chosen.append(rng.choice(gen_items))
        else:
            for _ in range(batch_size):
                chosen.append(rng.choice(gen_items))
        return self.collate(chosen, device=device, alpha_gen=alpha_gen)

    def collate(
        self,
        batch: list[DreamItem],
        device: torch.device,
        alpha_gen: float = 0.25,
    ) -> dict[str, Any]:
        bsz = len(batch)
        max_len = max(int(it.input_ids.numel()) for it in batch)
        input_ids = torch.full((bsz, max_len), self.pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)
        ans_mask = torch.zeros((bsz, max_len - 1), dtype=torch.float32)
        prompt_mask = torch.zeros((bsz, max_len - 1), dtype=torch.float32)
        weights = torch.zeros((bsz, max_len - 1), dtype=torch.float32)

        has_topk = all(it.topk_ids is not None and it.topk_logprobs is not None for it in batch)
        topk = int(batch[0].topk_ids.shape[-1]) if (has_topk and batch[0].topk_ids is not None) else 0
        topk_ids = torch.zeros((bsz, max_len - 1, topk), dtype=torch.long) if has_topk else None
        topk_lp = torch.zeros((bsz, max_len - 1, topk), dtype=torch.float16) if has_topk else None

        for b, it in enumerate(batch):
            seq_l = int(it.input_ids.numel())
            input_ids[b, :seq_l] = it.input_ids.long()
            attention_mask[b, :seq_l] = 1
            if it.is_general:
                # General <BOS> dreams anchor general-language continuation tokens
                ans_mask[b, max(0, it.cue_len - 1):seq_l - 1] = 1.0
                weights[b, max(0, it.cue_len - 1):seq_l - 1] = 1.0
            else:
                # Shifted positions: target index t+1 corresponds to shift index t
                p_start = max(0, it.cue_len - 1)
                a_start = max(0, it.prompt_len - 1)
                if a_start > p_start:
                    prompt_mask[b, p_start:a_start] = 1.0
                    if alpha_gen > 0.0:
                        weights[b, p_start:a_start] = float(alpha_gen)
                if seq_l - 1 > a_start:
                    ans_mask[b, a_start:seq_l - 1] = 1.0
                    weights[b, a_start:seq_l - 1] = 1.0
            if has_topk and topk_ids is not None and topk_lp is not None:
                assert it.topk_ids is not None and it.topk_logprobs is not None
                topk_ids[b, :seq_l - 1] = it.topk_ids.long()
                topk_lp[b, :seq_l - 1] = it.topk_logprobs

        out: dict[str, Any] = {
            "input_ids": input_ids.to(device),
            "attention_mask": attention_mask.to(device),
            "ans_mask": ans_mask.to(device),
            "prompt_mask": prompt_mask.to(device),
            "weights": weights.to(device),
            "has_topk": has_topk,
        }
        if has_topk and topk_ids is not None and topk_lp is not None:
            out["topk_ids"] = topk_ids.to(device)
            out["topk_logprobs"] = topk_lp.to(device)
        return out


# ===========================================================================
# 3. Model-Agnostic KV-Cached Dreaming & Epistemic Filtering
# ===========================================================================

def _ngram_diversity(tokens: list[int], n: int = 3) -> float:
    if len(tokens) < n + 2:
        return 1.0
    grams = [tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)]
    return len(set(grams)) / max(len(grams), 1)


def _sample_next_token(
    logits: torch.Tensor,
    temperature: float,
    top_p: float,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample or greedily pick next token; returns ``(next_ids [B], chosen_logprob [B])``."""
    log_probs = F.log_softmax(logits.float(), dim=-1)
    if temperature <= 0.0:
        next_ids = log_probs.argmax(dim=-1)
        chosen_lp = log_probs.gather(-1, next_ids.unsqueeze(-1)).squeeze(-1)
        return next_ids, chosen_lp

    scaled = logits.float() / float(temperature)
    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(scaled, descending=True, dim=-1)
        sorted_probs = F.softmax(sorted_logits, dim=-1)
        cum_probs = torch.cumsum(sorted_probs, dim=-1)
        remove = cum_probs > top_p
        remove[..., 1:] = remove[..., :-1].clone()
        remove[..., 0] = False
        sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
        probs = F.softmax(sorted_logits, dim=-1)
        sampled_pos = torch.multinomial(probs, num_samples=1, generator=generator)
        next_ids = sorted_idx.gather(-1, sampled_pos).squeeze(-1)
    else:
        probs = F.softmax(scaled, dim=-1)
        next_ids = torch.multinomial(probs, num_samples=1, generator=generator).squeeze(-1)

    chosen_lp = log_probs.gather(-1, next_ids.unsqueeze(-1)).squeeze(-1)
    return next_ids, chosen_lp


def _decode_text(tok: Any, ids: list[int]) -> str:
    if hasattr(tok, "decode"):
        return str(tok.decode(ids, skip_special_tokens=False))
    return "".join(chr(max(0, min(127, i))) for i in ids)


def _kv_generate_batch(
    model: nn.Module,
    prefixes: list[list[int]],
    max_new_tokens: int,
    eos_token_id: int,
    pad_token_id: int,
    device: torch.device,
    amp_dtype: torch.dtype,
    temperature: float = 0.9,
    top_p: float = 0.95,
    stop_tok: Any = None,
    stop_substring: str | None = None,
    generator: torch.Generator | None = None,
) -> tuple[list[list[int]], list[list[float]], list[bool]]:
    """Fast left-padded KV-cached autoregressive generator (RoPE-exact, transformers v4/v5 safe).

    Returns ``(generated_token_lists, per_token_logprobs, stopped_cleanly_flags)``.
    """
    bsz = len(prefixes)
    max_p = max(len(p) for p in prefixes)
    inp = torch.full((bsz, max_p), pad_token_id, dtype=torch.long, device=device)
    attn = torch.zeros((bsz, max_p), dtype=torch.long, device=device)
    for b, p in enumerate(prefixes):
        inp[b, max_p - len(p):] = torch.tensor(p, dtype=torch.long, device=device)
        attn[b, max_p - len(p):] = 1
    pos_ids = (attn.cumsum(dim=-1) - 1).clamp_min(0)

    gen_ids: list[list[int]] = [[] for _ in range(bsz)]
    gen_lps: list[list[float]] = [[] for _ in range(bsz)]
    finished = [False] * bsz
    stopped_cleanly = [False] * bsz
    use_amp = device.type == "cuda"

    past_kv = None
    cur_inp = inp
    cur_pos = pos_ids

    with torch.no_grad():
        for step in range(max_new_tokens):
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                out = model(
                    input_ids=cur_inp,
                    attention_mask=attn,
                    position_ids=cur_pos,
                    past_key_values=past_kv,
                    use_cache=True,
                )
            past_kv = out.past_key_values
            next_logits = out.logits[:, -1, :]
            next_ids, chosen_lps = _sample_next_token(next_logits, temperature=temperature, top_p=top_p, generator=generator)

            next_ids_cpu = next_ids.tolist()
            lps_cpu = chosen_lps.tolist()
            all_done = True
            for b in range(bsz):
                if finished[b]:
                    continue
                tid = int(next_ids_cpu[b])
                lp = float(lps_cpu[b])
                gen_ids[b].append(tid)
                gen_lps[b].append(lp)
                if tid == eos_token_id:
                    finished[b] = True
                    stopped_cleanly[b] = (stop_substring is None)
                elif stop_substring is not None and stop_tok is not None:
                    # Check decoded tail for the universal prompt-answer separator
                    tail = _decode_text(stop_tok, gen_ids[b][-8:])
                    if stop_substring in tail:
                        finished[b] = True
                        stopped_cleanly[b] = True
                if not finished[b]:
                    all_done = False
            if all_done:
                break

            cur_inp = next_ids.unsqueeze(1)
            attn = torch.cat([attn, torch.ones((bsz, 1), dtype=torch.long, device=device)], dim=1)
            cur_pos = cur_pos[:, -1:] + 1

    return gen_ids, gen_lps, stopped_cleanly


class GenerativeSleepEngine:
    """Model-agnostic Wake-Sleep dreaming & sparse functional consolidation controller."""

    def __init__(
        self,
        separator: str = " => ",
        alpha_gen: float = 0.25,
        temperature_kl: float = 2.0,
        topk: int = 32,
        rem_temperature: float = 0.9,
        rem_top_p: float = 0.95,
        epistemic_keep_ratio: float = 0.70,
        max_prompt_tokens: int = 64,
        max_answer_tokens: int = 32,
        gen_batch_size: int = 32,
        capture_batch_size: int = 16,
    ) -> None:
        self.separator = separator
        self.alpha_gen = float(alpha_gen)
        self.temperature_kl = float(temperature_kl)
        self.topk = int(topk)
        self.rem_temperature = float(rem_temperature)
        self.rem_top_p = float(rem_top_p)
        self.epistemic_keep_ratio = float(epistemic_keep_ratio)
        self.max_prompt_tokens = int(max_prompt_tokens)
        self.max_answer_tokens = int(max_answer_tokens)
        self.gen_batch_size = int(gen_batch_size)
        self.capture_batch_size = int(capture_batch_size)
        self.cues: list[str] = []

    def register_cue(self, cue: str) -> None:
        """Record only the minimal task header string (zero raw training examples)."""
        if cue not in self.cues:
            self.cues.append(cue)

    def cue_metadata_bytes(self) -> int:
        return sum(len(c.encode("utf-8")) for c in self.cues)

    def dream_and_capture(
        self,
        model: nn.Module,
        tok: Any,
        cues: list[str] | None = None,
        dreams_per_cue: int = 96,
        general_dreams: int = 0,
        capture_soft_topk: bool = True,
        use_epistemic_filter: bool = True,
        seed: int = 1,
        amp_dtype: torch.dtype = torch.float16,
    ) -> tuple[EphemeralDreamBuffer, dict[str, Any]]:
        """Generate decoupled REM/NREM dreams from current weights and capture Top-K teacher logits.

        Temporarily switches the model to KV-cached eval mode (restoring gradient checkpointing and
        training state safely in a ``finally`` block). Returns ``(buffer, raw_dream_stats)``.
        """
        target_cues = list(self.cues if cues is None else cues)
        dev = next(model.parameters()).device
        eos_id = tok.eos_token_id if getattr(tok, "eos_token_id", None) is not None else 0
        pad_id = tok.pad_token_id if getattr(tok, "pad_token_id", None) is not None else eos_id
        bos_id = getattr(tok, "bos_token_id", None)
        if bos_id is None:
            bos_id = eos_id

        was_training = model.training
        prev_use_cache = getattr(getattr(model, "config", None), "use_cache", False)
        if hasattr(model, "is_activation_checkpointing"):
            was_gc = bool(model.is_activation_checkpointing)
        else:
            was_gc = bool(getattr(model, "is_gradient_checkpointing", False))

        model.eval()
        if was_gc:
            if hasattr(model, "activation_checkpointing_disable"):
                model.activation_checkpointing_disable()
            elif hasattr(model, "gradient_checkpointing_disable"):
                model.gradient_checkpointing_disable()
        if hasattr(model, "config"):
            model.config.use_cache = True

        gen = torch.Generator(device=dev).manual_seed(seed * 31337 + 13)
        # Preserve leading whitespace/newlines (e.g., " =>" won't trigger on inline "p=>q"),
        # while stripping only trailing spaces so BPE space-merging on the answer cannot miss the stop.
        sep_match = self.separator.rstrip(" ")
        trailing_ws = self.separator[len(sep_match):]
        oversample = 1.0 / max(self.epistemic_keep_ratio, 0.25) if use_epistemic_filter else 1.25

        kept_items: list[DreamItem] = []
        stats: dict[str, Any] = {"per_cue": {}, "all_candidates_before_filter": [], "kept_after_filter": []}

        try:
            for cue in target_cues:
                cue_ids = tok.encode(cue, add_special_tokens=False)
                n_attempt = max(dreams_per_cue + 8, int(math.ceil(dreams_per_cue * oversample * 1.15)))
                cand_prompts: list[tuple[str, list[int]]] = []
                seen_prompts: set[str] = set()

                # Phase 1 (REM): Exploratory prompt generation conditioned only on minimal cue
                for start in range(0, n_attempt, self.gen_batch_size):
                    cur_b = min(self.gen_batch_size, n_attempt - start)
                    p_gen, _p_lps, p_ok = _kv_generate_batch(
                        model,
                        prefixes=[cue_ids] * cur_b,
                        max_new_tokens=self.max_prompt_tokens,
                        eos_token_id=eos_id,
                        pad_token_id=pad_id,
                        device=dev,
                        amp_dtype=amp_dtype,
                        temperature=self.rem_temperature,
                        top_p=self.rem_top_p,
                        stop_tok=tok,
                        stop_substring=sep_match,
                        generator=gen,
                    )
                    for ids, ok in zip(p_gen, p_ok):
                        if not ok or len(ids) < 3:
                            continue
                        if _ngram_diversity(ids, n=3) < 0.50:
                            continue
                        full_text = _decode_text(tok, cue_ids + ids)
                        pos = full_text.find(sep_match, len(cue))
                        if pos < len(cue):
                            continue
                        clean_prompt = full_text[:pos + len(sep_match)] + trailing_ws
                        if clean_prompt in seen_prompts:
                            continue
                        p_tok = tok.encode(clean_prompt, add_special_tokens=False)
                        if len(p_tok) <= len(cue_ids) + 2 or len(p_tok) > self.max_prompt_tokens + len(cue_ids) + 4:
                            continue
                        seen_prompts.add(clean_prompt)
                        cand_prompts.append((clean_prompt, p_tok))

                # Phase 2 (NREM): Precise greedy answer completion + epistemic log-prob scoring
                candidates: list[DreamItem] = []
                for start in range(0, len(cand_prompts), self.gen_batch_size):
                    chunk = cand_prompts[start:start + self.gen_batch_size]
                    a_gen, a_lps, a_ok = _kv_generate_batch(
                        model,
                        prefixes=[x[1] for x in chunk],
                        max_new_tokens=self.max_answer_tokens,
                        eos_token_id=eos_id,
                        pad_token_id=pad_id,
                        device=dev,
                        amp_dtype=amp_dtype,
                        temperature=0.0,  # NREM greedy precision!
                        top_p=1.0,
                        stop_tok=None,
                        stop_substring=None,
                        generator=gen,
                    )
                    for (p_text, p_tok), ans_ids, ans_lps, ok in zip(chunk, a_gen, a_lps, a_ok):
                        if len(ans_ids) < 2:
                            continue
                        # Ensure clean EOS termination
                        if not ok:
                            if ans_ids[-1] != eos_id:
                                continue
                        ans_body = ans_ids[:-1] if ans_ids[-1] == eos_id else ans_ids
                        if not ans_body or _ngram_diversity(ans_body, n=3) < 0.50:
                            continue
                        score = float(sum(ans_lps) / max(len(ans_lps), 1))
                        ans_text = _decode_text(tok, ans_body).strip()
                        full_ids = torch.tensor(p_tok + ans_ids, dtype=torch.int32)
                        candidates.append(DreamItem(
                            cue=cue,
                            input_ids=full_ids,
                            cue_len=len(cue_ids),
                            prompt_len=len(p_tok),
                            topk_ids=None,
                            topk_logprobs=None,
                            epistemic_score=score,
                            prompt_text=p_text,
                            answer_text=ans_text,
                            is_general=False,
                        ))

                stats["all_candidates_before_filter"].extend(
                    {"cue": c.cue, "prompt": c.prompt_text, "answer": c.answer_text, "score": round(c.epistemic_score, 4)}
                    for c in candidates
                )

                if use_epistemic_filter and candidates:
                    candidates.sort(key=lambda it: it.epistemic_score, reverse=True)
                    k_keep = min(dreams_per_cue, max(1, int(round(len(candidates) * self.epistemic_keep_ratio))))
                    selected = candidates[:k_keep]
                else:
                    selected = candidates[:dreams_per_cue]

                kept_items.extend(selected)
                stats["kept_after_filter"].extend(
                    {"cue": c.cue, "prompt": c.prompt_text, "answer": c.answer_text, "score": round(c.epistemic_score, 4)}
                    for c in selected
                )
                stats["per_cue"][cue] = {
                    "attempted": n_attempt,
                    "valid_prompts": len(cand_prompts),
                    "completed_candidates": len(candidates),
                    "kept": len(selected),
                    "mean_score_before": round(sum(c.epistemic_score for c in candidates) / max(len(candidates), 1), 4),
                    "mean_score_after": round(sum(c.epistemic_score for c in selected) / max(len(selected), 1), 4),
                }

            # Optional unconditioned <BOS> general-language dreams (0 bytes metadata)
            if general_dreams > 0:
                g_gen, g_lps, _ = _kv_generate_batch(
                    model,
                    prefixes=[[bos_id]] * general_dreams,
                    max_new_tokens=64,
                    eos_token_id=eos_id,
                    pad_token_id=pad_id,
                    device=dev,
                    amp_dtype=amp_dtype,
                    temperature=0.85,
                    top_p=0.95,
                    generator=gen,
                )
                n_gen_kept = 0
                for g_ids, lps in zip(g_gen, g_lps):
                    if len(g_ids) < 12 or _ngram_diversity(g_ids, n=3) < 0.60:
                        continue
                    kept_items.append(DreamItem(
                        cue="<GENERAL_BOS>",
                        input_ids=torch.tensor([bos_id] + g_ids, dtype=torch.int32),
                        cue_len=1,
                        prompt_len=1,
                        topk_ids=None,
                        topk_logprobs=None,
                        epistemic_score=float(sum(lps) / max(len(lps), 1)),
                        is_general=True,
                    ))
                    n_gen_kept += 1
                stats["general_bos_kept"] = n_gen_kept

            # Single-pass Sparse Top-K Teacher Logit Capture (exact full-vocab log q(v; tau) on S_K!)
            if capture_soft_topk and kept_items:
                use_amp = dev.type == "cuda"
                inv_t = 1.0 / float(self.temperature_kl)
                with torch.no_grad():
                    for start in range(0, len(kept_items), self.capture_batch_size):
                        chunk = kept_items[start:start + self.capture_batch_size]
                        max_l = max(int(it.input_ids.numel()) for it in chunk)
                        xb = torch.full((len(chunk), max_l), pad_id, dtype=torch.long, device=dev)
                        am = torch.zeros((len(chunk), max_l), dtype=torch.long, device=dev)
                        for b, it in enumerate(chunk):
                            sl = int(it.input_ids.numel())
                            xb[b, :sl] = it.input_ids.long()
                            am[b, :sl] = 1
                        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                            logits = model(input_ids=xb, attention_mask=am, use_cache=False).logits
                        t_scaled = logits[:, :-1, :].float() * inv_t
                        t_lse = torch.logsumexp(t_scaled, dim=-1, keepdim=True)
                        k_eff = min(self.topk, t_scaled.shape[-1])
                        vals, idx = t_scaled.topk(k=k_eff, dim=-1)
                        logp_k = (vals - t_lse).to(torch.float16).cpu()
                        idx_cpu = idx.to(torch.int32).cpu()
                        for b, it in enumerate(chunk):
                            sl = int(it.input_ids.numel())
                            it.topk_ids = idx_cpu[b, :sl - 1].clone()
                            it.topk_logprobs = logp_k[b, :sl - 1].clone()
        finally:
            if hasattr(model, "config"):
                model.config.use_cache = prev_use_cache
            if was_gc:
                if hasattr(model, "activation_checkpointing_enable"):
                    model.activation_checkpointing_enable(activation_checkpointing_kwargs={"use_reentrant": False})
                elif hasattr(model, "gradient_checkpointing_enable"):
                    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            model.train(was_training)

        buf = EphemeralDreamBuffer(kept_items, pad_token_id=pad_id)
        stats["buffer_items"] = len(buf)
        stats["buffer_mb"] = round(buf.memory_bytes() / (1024 * 1024), 3)
        stats["cue_metadata_bytes"] = self.cue_metadata_bytes()
        return buf, stats

    def compute_sleep_loss(
        self,
        logits: torch.Tensor,
        batch: dict[str, Any],
        mode: str = "soft_kl",
        separate_means: bool = True,
    ) -> torch.Tensor:
        """Compute either Soft (K+1)-Partition Top-K KL (MetaSleep) or Hard CE on a dream batch.

        With ``separate_means=True`` (MetaSleep-v2), computes ``mean_ans + alpha_gen * mean_prompt``
        without allocating a second full-vocab pass (reuses per-token KL/CE tensor once).
        """
        if mode == "soft_kl":
            if not batch.get("has_topk", False):
                raise RuntimeError("Soft KL sleep loss requires Top-K teacher logits in the dream batch")
            if not separate_means or "ans_mask" not in batch:
                return topk_kl_loss(
                    student_logits=logits[:, :-1, :],
                    topk_ids=batch["topk_ids"],
                    topk_logprobs=batch["topk_logprobs"],
                    weights=batch["weights"],
                    temperature=self.temperature_kl,
                )
            # Single-pass separate-mean partition KL (zero extra logsumexp allocation!)
            inv_t = 1.0 / float(self.temperature_kl)
            q_logp = batch["topk_logprobs"].float()
            q_prob = q_logp.exp()
            q_sum = q_prob.sum(dim=-1).clamp(0.0, 1.0)
            q_tail = (1.0 - q_sum).clamp_min(0.0)

            s_scaled = logits[:, :-1, :].float() * inv_t
            s_lse = torch.logsumexp(s_scaled, dim=-1, keepdim=True)
            s_logp_k = s_scaled.gather(-1, batch["topk_ids"].long()) - s_lse
            s_sum = s_logp_k.exp().sum(dim=-1).clamp(0.0, 1.0 - 1e-7)
            s_tail = (1.0 - s_sum).clamp_min(1e-7)

            kl_head = (q_prob * (q_logp - s_logp_k)).sum(dim=-1)
            q_tail_safe = q_tail.clamp_min(1e-7)
            kl_tail = torch.where(
                q_tail > 1e-6,
                q_tail * (q_tail_safe.log() - s_tail.log()),
                torch.zeros_like(q_tail),
            )
            kl_tok = (kl_head + kl_tail).clamp_min(0.0)
            t2 = self.temperature_kl * self.temperature_kl
            am = batch["ans_mask"].float()
            pm = batch["prompt_mask"].float()
            loss_a = t2 * (kl_tok * am).sum() / am.sum().clamp_min(1e-8)
            if self.alpha_gen > 0.0 and float(pm.sum().item()) > 0.0:
                loss_p = t2 * (kl_tok * pm).sum() / pm.sum().clamp_min(1e-8)
                return loss_a + self.alpha_gen * loss_p
            return loss_a

        if mode == "hard_ce":
            bsz, seq_len, vocab = logits.shape
            shift_l = logits[:, :-1, :].float()
            targets = batch["input_ids"][:, 1:]
            per_tok = F.cross_entropy(
                shift_l.reshape(-1, vocab),
                targets.reshape(-1),
                reduction="none",
            ).reshape(bsz, seq_len - 1)
            if not separate_means or "ans_mask" not in batch:
                w = batch["weights"].float()
                return (per_tok * w).sum() / w.sum().clamp_min(1e-8)
            am = batch["ans_mask"].float()
            pm = batch["prompt_mask"].float()
            loss_a = (per_tok * am).sum() / am.sum().clamp_min(1e-8)
            if self.alpha_gen > 0.0 and float(pm.sum().item()) > 0.0:
                loss_p = (per_tok * pm).sum() / pm.sum().clamp_min(1e-8)
                return loss_a + self.alpha_gen * loss_p
            return loss_a
        raise ValueError(f"Unknown sleep loss mode: {mode!r}")
