"""Minimal MetaSleep-v2 example: zero-raw-data Generative Sleep on any Hugging Face Causal LM."""

from __future__ import annotations

import random

import torch

from metaplastic import GenerativeSleepEngine, MetaPlasticAdamW, wake_dual_loss


def encode_batch(tok, pairs: list[tuple[str, str]], cue: str):
    eos = tok.eos_token_id if tok.eos_token_id is not None else 0
    pad = tok.pad_token_id if tok.pad_token_id is not None else eos
    cue_len = len(tok.encode(cue, add_special_tokens=False))
    seqs, c_lens, p_lens, s_lens = [], [], [], []
    for prompt, ans in pairs:
        p_ids = tok.encode(prompt, add_special_tokens=False)
        a_ids = tok.encode(ans, add_special_tokens=False) + [eos]
        seqs.append(p_ids + a_ids)
        c_lens.append(cue_len)
        p_lens.append(len(p_ids))
        s_lens.append(len(p_ids) + len(a_ids))
    ml = max(len(s) for s in seqs)
    xb = torch.tensor([s + [pad] * (ml - len(s)) for s in seqs], dtype=torch.long)
    am = torch.tensor([[1] * len(s) + [0] * (ml - len(s)) for s in seqs], dtype=torch.long)
    return xb, am, c_lens, p_lens, s_lens


def main() -> None:
    from transformers import LlamaConfig, LlamaForCausalLM

    class ByteTok:
        eos_token_id, pad_token_id, bos_token_id = 10, 0, 1
        def encode(self, s: str, add_special_tokens: bool = False) -> list[int]:
            return [min(ord(c), 127) for c in s]
        def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
            return "".join(chr(max(0, min(127, i))) for i in ids if i != self.eos_token_id)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = ByteTok()
    model = LlamaForCausalLM(LlamaConfig(
        vocab_size=128, hidden_size=96, intermediate_size=192,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=256,
    )).to(dev)

    opt = MetaPlasticAdamW(model.parameters(), lr=3e-3, seed=1)
    sleep = GenerativeSleepEngine(separator=" => ", alpha_gen=0.20, temperature_kl=1.5, topk=16)

    task1 = [(f"[ADD] {i} + 1 => ", f"{i + 1}") for i in range(1, 9)]
    task2 = [(f"[MUL] {i} * 2 => ", f"{i * 2}") for i in range(1, 9)]

    # Task 1 Wake
    for _ in range(40):
        opt.zero_grad(set_to_none=True)
        xb, am, cl, pl, sl = encode_batch(tok, task1, "[ADD]")
        loss = wake_dual_loss(model(input_ids=xb.to(dev), attention_mask=am.to(dev)).logits, xb.to(dev), cl, pl, sl, alpha_gen=0.20)
        loss.backward()
        opt.step(loss=loss)
    sleep.register_cue("[ADD]")

    # Task 1 -> Task 2 Boundary: dream from weights (zero stored raw examples!)
    dream_buf, stats = sleep.dream_and_capture(model, tok, dreams_per_cue=12, general_dreams=4, amp_dtype=torch.float32)
    print(f"Dreamed {stats['buffer_items']} ephemeral items ({stats['buffer_mb']} MB, {stats['cue_metadata_bytes']} B cue metadata)")

    # Task 2 Joint Pareto Wake + Sleep
    rng = random.Random(1)
    for _ in range(25):
        opt.zero_grad(set_to_none=True)
        xb, am, cl, pl, sl = encode_batch(tok, task2, "[MUL]")
        lw = wake_dual_loss(model(input_ids=xb.to(dev), attention_mask=am.to(dev)).logits, xb.to(dev), cl, pl, sl, alpha_gen=0.20)
        lw.backward()
        total_loss = float(lw.item())
        if len(dream_buf) > 0:
            db = dream_buf.sample_batch(4, rng, device=dev, alpha_gen=0.20)
            ls = 0.45 * sleep.compute_sleep_loss(model(input_ids=db["input_ids"], attention_mask=db["attention_mask"]).logits, db, mode="soft_kl")
            ls.backward()
            total_loss += float(ls.item())
        opt.step(loss=total_loss)

    dream_buf.clear()  # strictly ephemeral — zero samples retained after Task 2
    print("MetaSleep-v2 demo completed cleanly!")


if __name__ == "__main__":
    main()
