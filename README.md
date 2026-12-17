# `metaplastic`

**Biologically inspired post-Adam metaplasticity (`MetaPlasticAdamW`, `MetaAnchorAdamW`) and zero-raw-data Generative Sleep (`GenerativeSleepEngine` / *MetaSleep*) for continual learning in PyTorch.**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://github.com/amaroguilherme/metaplastic/blob/main/LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![PyTorch 2.1+](https://img.shields.io/badge/PyTorch-2.1+-ee4c2c.svg)](https://pytorch.org/)

Drop-in replacement for `torch.optim.AdamW` with **zero inference overhead**, **zero architecture modifications**, and **zero stored raw training data** — validated across `MLP`, `ResNet`, `Transformer`, `OLMo 2 1B (4T)`, `Qwen3-1.7B`, and the official 8-task multilingual/code/math `TRACE` benchmark.

---

## Installation

```bash
pip install metaplastic
```

Optional extras for Hugging Face LLM generative sleep workflows:

```bash
pip install "metaplastic[llm]"
```

---

## Quickstart

### 1. Drop-In Metaplastic Optimizer (2 Lines — Any PyTorch Model)

Replace `torch.optim.AdamW` with `MetaPlasticAdamW` or `MetaAnchorAdamW` — works seamlessly with `lr_scheduler`, `state_dict()`, `GradScaler`, and Hugging Face `Trainer`:

```python
import torch
from metaplastic import MetaAnchorAdamW, MetaPlasticAdamW

# Drop-in replacement for torch.optim.AdamW(model.parameters(), lr=3e-5)
optimizer = MetaPlasticAdamW(model.parameters(), lr=3e-5)
# Or for maximum anchor stability / vision tasks:
# optimizer = MetaAnchorAdamW(model.parameters(), lr=3e-5)

for x, y in dataloader:
    optimizer.zero_grad(set_to_none=True)
    loss = criterion(model(x), y)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step(loss=loss)  # enables online surprise neuromodulation
```

### 2. Zero-Raw-Data Generative Sleep (*MetaSleep* — Any Hugging Face Causal LM)

Combine `MetaPlasticAdamW` with decoupled REM/NREM dreaming, blind epistemic filtering, and exact `(K+1)`-partition Top-`K` KL distillation (**zero raw examples stored**, `<= 3.8 MB` ephemeral RAM cleared after each task, **zero extra VRAM**):

```python
import random
from metaplastic import GenerativeSleepEngine, MetaPlasticAdamW, wake_dual_loss

optimizer = MetaPlasticAdamW(
    model.parameters(),
    lr=3e-5,
    rejuv_sigma=0.001,
    state_mode="compact",   # fp32 master + bf16 moments/utility/anchors + uint8 consolidation
    state_device="auto",    # VRAM-aware tiering (scales cleanly from 1B to 4B+ on a single GPU)
)
sleep = GenerativeSleepEngine(
    separator=" => ",
    alpha_gen=0.20,         # separate-mean generative prompt objective (0% answer dilution)
    temperature_kl=1.5,     # exact (K+1)-partition KL (zero sharpening bias for K << V)
    topk=32,
)

# Before starting Task t > 0: dream from current weights theta^(t-1) (zero stored raw data)
dream_buf, stats = sleep.dream_and_capture(model, tokenizer, dreams_per_cue=96, general_dreams=16)

for wake_batch in task_dataloader:
    optimizer.zero_grad(set_to_none=True)

    # Joint Pareto Wake + Sleep gradient before Adam normalization & post-Adam gating
    loss_wake = wake_dual_loss(
        model(input_ids=wake_batch.input_ids, attention_mask=wake_batch.attention_mask).logits,
        wake_batch.input_ids,
        wake_batch.cue_lens,
        wake_batch.prompt_lens,
        wake_batch.seq_lens,
        alpha_gen=0.20,
    )
    loss_wake.backward()

    db = dream_buf.sample_batch(batch_size=8, rng=random.Random(1), device=device, alpha_gen=0.20)
    loss_sleep = 0.45 * sleep.compute_sleep_loss(
        model(input_ids=db["input_ids"], attention_mask=db["attention_mask"]).logits,
        db,
        mode="soft_kl",
    )
    loss_sleep.backward()

    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step(loss=loss_wake.item() + loss_sleep.item())

dream_buf.clear()           # strictly ephemeral — zero samples carried across tasks
sleep.register_cue("[MY_TASK]")
```

---

## Core Scientific Mechanisms

1. **Post-Adam Synaptic Gating (Eliminating Scale-Invariance Cancellation):** Multiplying a protection gate `p_i` onto raw gradients *before* Adam cancels out identically in `m1_hat / sqrt(m2_hat)`. Applying `p_i = (1 - c_i)^gamma` *after* Adam normalization restores true synaptic protection (`+21.2 pp` and `5.4×` fewer dormant neurons in ablations).
2. **Directional Taylor Utility + Asymmetric 2-Level Benna–Fusi Cascade:** Tracks first-order loss sensitivity (`-g_i * w_i`), converts layer-normalized utility into a consolidation tag, and consolidates rapidly (`1 - beta_fast`) while decaying `20×` slower (`1 - beta_slow`), preserving a non-saturating plastic reserve and preventing the spectral rank collapse (`erank`) observed in single-level protection methods.
3. **Online Surprise Neuromodulation & Continuous Anchor Bridge:** Dynamically modulates plasticity via online prediction-error surprise (zero task IDs). `MetaAnchorAdamW` interpolates `a_i = (1 - c_i^2) * theta_0 + c_i^2 * w_ref` for horizon-independent bounded weight drift.
4. **Decoupled REM/NREM Dreaming + Blind Epistemic Filtering:** High-entropy REM prompt sampling (`T = 0.9`, `top-p = 0.95`) prevents prompt mode collapse (`100%` unique prompts across 5 recursive generations), while deterministic NREM answer completion (`T = 0`) + length-normalized log-prob filtering boosts dream accuracy by `+8` to `+18.7 pp` with zero external verifier.
5. **Exact `(K+1)`-Partition Top-`K` KL Distillation:** Lumps remaining vocabulary probability outside Top-`K` into an exact `(K+1)`-th tail bucket, achieving `>4,700×` teacher logit compression on 152k-vocab LLMs while guaranteeing `0 <= D_KL^(K+1) <= D_KL^full` and exact zero sharpening bias (`D_KL^(K+1)(q || q) = 0`, `grad = 0`) for any `K << V`.

---

## Key Empirical Highlights

### Zero-Raw-Data Dual-LLM Continual Learning (6 Unseen Formal DSLs, `n = 3` Paired Seeds, 36 Paired Observations)

| Method | Raw Data Stored | OLMo 2 1B EM | OLMo 2 1B NLL | Qwen3-1.7B EM | Qwen3-1.7B NLL | Qwen3 WikiText Drift (↓) |
|---|---:|---:|---:|---:|---:|---:|
| `MetaPlasticAdamW` (no sleep) | `0` | `10.94% ± 1.84` | `2.7938` | `14.93% ± 0.74` | `1.9435` | `+0.2462` |
| `AdamW` + Hard Dreaming (LAMOL) | `0` | `20.92% ± 2.75` | `2.0532` | `43.84% ± 1.33` | `1.6952` | `+0.8563` |
| `AdamW` + Soft Partition KL | `0` | `22.75% ± 0.72` | `1.0569` | `45.79% ± 2.87` | `0.7777` | `+0.7201` |
| **`MetaSleep-v2` (Ours)** | **`0`** | **`30.38% ± 1.48`** (`90.3%` Oracle) | **`0.9777`** | **`49.69% ± 2.49`** (`91.0%` Oracle) | **`0.7652`** | **`+0.0649`** |
| *Oracle Raw Replay (Upper Bound)* | *576* | *`33.64% ± 2.15`* | *`1.4198`* | *`54.60% ± 1.59`* | *`1.2478`* | *`+0.2169`* |

- Pooled 36-pair 95% bootstrap: **`MetaSleep-v2`** statistically beats both LAMOL and `AdamW + Soft KL` on **all four axes simultaneously** (`EM*`, `NLL*`, `WikiText-103*`, and `T6` forward plasticity `*`), and **statistically beats even the 576-sample Real-Data Oracle** in `AvgFinal NLL` (`-0.4623*`) and `WikiText-103` retention (`-0.0917*`).
- **Official 8-Task `TRACE` Benchmark** (zero hyperparameter retuning, `Qwen3-1.7B`, Seed 1): `MetaSleep-v2` reaches **`55.13% OP`** (`BWT = -3.26 pp`, `WikiText = -0.1851`), outperforming `SeqFT/AdamW` (`41.04%`, `+14.09 pp*`), `MetaPlastic` without sleep (`46.01%`, `+9.12 pp*`), `LAMOL` (`49.41%`), `AdamW + Soft KL` (`48.56%`, `+6.57 pp*`), and matching/exceeding the 512-sample Real-Data Oracle (`54.97% OP`, `1.4288` vs `1.1550` NLL).

---

## Development & Testing

```bash
git clone https://github.com/amaroguilherme/metaplastic.git
cd metaplastic
pip install -e ".[dev,llm]"
pytest -v
```

---

## License & Citation

Released under the [MIT License](https://github.com/amaroguilherme/metaplastic/blob/main/LICENSE).

```bibtex
@software{amaro2026metaplastic,
  author  = {Guilherme Amaro},
  title   = {metaplastic: Biologically Inspired Post-Adam Metaplasticity and Zero-Raw-Data Generative Sleep for PyTorch},
  year    = {2026},
  url     = {https://github.com/amaroguilherme/metaplastic}
}
```
