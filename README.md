# `metaplastic`

**Biologically inspired post-Adam metaplasticity (`MetaPlasticAdamW`, `MetaAnchorAdamW`) and zero-raw-data Generative Sleep (`GenerativeSleepEngine` / *MetaSleep*) for continual learning in PyTorch.**

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25496390.svg)](https://doi.org/10.5281/zenodo.25496390)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://github.com/amaroguilherme/metaplastic/blob/main/LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![PyTorch 2.1+](https://img.shields.io/badge/PyTorch-2.1+-ee4c2c.svg)](https://pytorch.org/)

Drop-in replacement for `torch.optim.AdamW` with **zero inference overhead**, **zero architecture modifications**, and **zero stored raw training data** — validated across `414` controlled runs on `MLP`, `ResNet`, `Transformer`, `OLMo 2 1B (4T)`, `Qwen3-1.7B`, `Qwen3-4B`, and the official 8-task multilingual/code/math `TRACE` benchmark.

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
4. **Decoupled REM/NREM Dreaming + Blind Epistemic Filtering:** High-entropy REM prompt sampling (`T = 0.9`, `top-p = 0.95`) prevents prompt mode collapse (`100%` unique prompts across 5 recursive generations), while deterministic NREM answer completion (`T = 0`) + length-normalized log-prob filtering boosts dream accuracy by `+1.4` to `+18.7 pp` across all `15/15` (Generation × Scale) cells with zero external verifier.
5. **Exact `(K+1)`-Partition Top-`K` KL Distillation:** Lumps remaining vocabulary probability outside Top-`K` into an exact `(K+1)`-th tail bucket, achieving `>4,700×` teacher logit compression on 152k-vocab LLMs while guaranteeing `0 <= D_KL^(K+1) <= D_KL^full` and exact zero sharpening bias (`D_KL^(K+1)(q || q) = 0`, `grad = 0`) for any `K << V`.

---

## Key Empirical Highlights

### Zero-Raw-Data 3-Scale LLM Scaling Law (6 Unseen Formal DSLs, `n = 3` Paired Seeds, 54 Paired Observations)

| Scale (`n = 3` seeds) | `MetaPlastic` (no sleep) | `LAMOL` (`AdamW` + Hard) | `AdamW` + Soft KL (No Meta) | **`MetaSleep-v2` (Ours, 0 raw)** | *Oracle (576 raw)* | **WikiText Drift (`AdamW+SoftKL` vs Ours)** |
|---|---:|---:|---:|---:|---:|---:|
| **`OLMo 2 1B`** (`1.07B`) | `10.94% ± 1.84` | `20.92% ± 2.75` | `22.75% ± 0.72` | **`30.38% ± 1.48`** (`90.3%` Ora.) | *`33.64% ± 2.15`* | `+0.7428` vs **`+0.2138`** (`3.5×`) |
| **`Qwen3-1.7B`** (`1.41B`) | `14.93% ± 0.74` | `43.84% ± 1.33` | `45.79% ± 2.87` | **`49.69% ± 2.49`** (`91.0%` Ora.) | *`54.60% ± 1.59`* | `+0.7201` vs **`+0.0649`** (`11.1×`) |
| **`Qwen3-4B`** (`3.63B`) | `14.75% ± 0.15` | `43.36% ± 2.04` | `39.63% ± 3.91` | **`50.56% ± 3.08`** (`95.1%` Ora.) | *`53.17% ± 2.35`* | `+1.3809` vs **`+0.2491`** (`5.5×`) |

- **Positive scaling law for metaplasticity:** Without metaplasticity, `AdamW + Soft KL` *degrades* from `1.7B → 4B` (`45.79% → 39.63%`, `WikiText` `+1.3809`). With **`MetaSleep-v2`**, retention rises monotonically to **`95.1%`** of the 576-sample Real-Data Oracle (statistically tied at `4B`: `-2.60 pp [-7.81; +2.04]`) and beats `AdamW + Soft KL` by **`+10.94 pp*`** at `4B`.
- **Pooled 54-pair 95% bootstrap (all 3 scales):** **`MetaSleep-v2`** statistically beats both LAMOL (`+7.51 pp*`, `-0.899*`, `-0.680 WikiText*`, `+11.89 pp T6*`) and `AdamW + Soft KL` (`+7.49 pp*`, `-0.059*`, `-0.772 WikiText*`, `+13.89 pp T6*`) on **all four axes simultaneously**, and **statistically beats even the 576-sample Real-Data Oracle** in `AvgFinal NLL` (`-0.4239*`) and `WikiText-103` retention (`-0.0639*`).
- **Official 8-Task `TRACE` Benchmark** (zero hyperparameter retuning, `Qwen3-1.7B`, `n = 3` seeds, 24 paired obs): **`MetaSleep-v2`** reaches **`53.55% ± 2.11 OP`** (**`97.6%`** of the 512-sample Real-Data Oracle `54.87% ± 0.60`, statistical tie `-1.32 pp [-3.36; +0.56]`), `BWT = -3.30 pp`, `AvgFinal NLL = 1.1478` (`#1`, `-0.3212*` vs Oracle), and **`WikiText ΔG = -0.1373`** (`#1`, *improving* general English fluency vs `+0.1765` Oracle!), beating `SeqFT` (`+10.53 pp*`), `MetaPlastic` without sleep (`+8.87 pp*`), `LAMOL` (`+5.10 pp*`), and `AdamW + Soft KL` (`+4.55 pp*`).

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
@article{amaro2026metaplastic,
  author  = {Guilherme Amaro},
  title   = {Post-Adam Synaptic Metaplasticity and Zero-Raw-Data Generative Sleep for Continual Learning from MLPs to 4B Language Models},
  year    = {2026},
  doi     = {10.5281/zenodo.25496390},
  url     = {https://doi.org/10.5281/zenodo.25496390}
}
```
