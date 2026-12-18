"""Self-contained unit tests for MetaPlasticAdamW & MetaAnchorAdamW."""

from __future__ import annotations

import copy

import torch
import torch.nn as nn
import torch.nn.functional as F

from metaplastic import MetaAnchorAdamW, MetaPlasticAdamW


def _make_tiny_net(seed: int = 42) -> nn.Module:
    torch.manual_seed(seed)
    return nn.Sequential(
        nn.Linear(16, 32),
        nn.SiLU(),
        nn.Linear(32, 16),
        nn.SiLU(),
        nn.Linear(16, 4),
    )


def test_post_adam_prevents_scale_invariance_cancellation() -> None:
    """Verify post-Adam gating actually attenuates updates on consolidated synapses (unlike pre-Adam)."""
    torch.manual_seed(0)
    w_post = nn.Parameter(torch.randn(32, 32))
    w_pre = nn.Parameter(w_post.detach().clone())

    opt_post = MetaPlasticAdamW([w_post], lr=1e-2, seed=1, post_adam_gating=True, use_rejuv_noise=False, use_anchor=False)
    opt_pre = MetaPlasticAdamW([w_pre], lr=1e-2, seed=1, post_adam_gating=False, use_rejuv_noise=False, use_anchor=False)

    # Consolidate half the synapses with strong positive directional utility (-g * w > 0)
    for step in range(40):
        g = -w_post.detach() * 0.5
        w_post.grad = g.clone()
        w_pre.grad = g.clone()
        opt_post.step(loss=1.0 - 0.01 * step)
        opt_pre.step(loss=1.0 - 0.01 * step)

    c = opt_post.state[w_post]["c_slow"]
    hi = c > 0.35
    lo = c < 0.05
    assert bool(hi.any()) and bool(lo.any())

    # Apply constant opposing gradient: post-Adam must move hi-consolidation synapses LESS than lo-consolidation
    g_test = torch.ones_like(w_post) * 0.3
    w_post_before = w_post.detach().clone()
    w_pre_before = w_pre.detach().clone()
    for _ in range(10):
        w_post.grad = g_test.clone()
        w_pre.grad = g_test.clone()
        opt_post.step(loss=1.0)
        opt_pre.step(loss=1.0)

    ratio_post = float((w_post.detach() - w_post_before)[hi].abs().mean() / (w_post.detach() - w_post_before)[lo].abs().mean())
    ratio_pre = float((w_pre.detach() - w_pre_before)[hi].abs().mean() / (w_pre.detach() - w_pre_before)[lo].abs().mean())
    assert ratio_post < 0.70, f"Post-Adam failed to protect consolidated synapses: ratio={ratio_post:.3f}"
    assert ratio_post < ratio_pre, f"Post-Adam should protect strictly more than pre-Adam ({ratio_post:.3f} vs {ratio_pre:.3f})"


def test_benna_fusi_asymmetric_hysteresis() -> None:
    """Verify consolidation rises rapidly when useful and decays ~20x slower when idle."""
    torch.manual_seed(3)
    w = nn.Parameter(torch.ones(64))
    opt = MetaPlasticAdamW([w], lr=1e-3, seed=1, beta_fast=0.98, beta_slow=0.999)

    for _ in range(30):
        g = torch.zeros_like(w)
        g[:32] = -2.0  # high positive directional utility (-g * w = +2)
        g[32:] = 2.0   # negative utility
        w.grad = g
        opt.step(loss=1.0)
    c_peak = float(opt.state[w]["c_slow"][:32].mean().item())
    assert c_peak > 0.30

    # Zero-utility idle phase: decay should be slow (retaining > 85% of peak over 30 steps)
    for _ in range(30):
        w.grad = torch.zeros_like(w)
        opt.step(loss=1.0)
    c_after = float(opt.state[w]["c_slow"][:32].mean().item())
    assert c_after > 0.85 * c_peak, f"Benna-Fusi decay too fast: {c_peak:.3f} -> {c_after:.3f}"


def test_compact_mode_scheduler_state_dict_and_fp16_safety() -> None:
    """Verify compact offload, fp16 state safety (no m2 underflow), lr_scheduler, observe_loss, and state_dict."""
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    class EdgeNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc = nn.Linear(8, 4)
            self.scalar_gain = nn.Parameter(torch.tensor(1.0))  # 1-element tensor NaN guard
            self.frozen = nn.Parameter(torch.ones(4), requires_grad=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.fc(x) * self.scalar_gain + self.frozen

    dtype = torch.float16 if dev.type == "cuda" else torch.float32
    for mode in ("same", "compact"):
        m = EdgeNet().to(device=dev, dtype=dtype)
        opt = MetaAnchorAdamW(
            m.parameters(),
            lr=5e-3,
            seed=1,
            state_mode=mode,
            state_device=("cpu" if mode == "compact" else "same"),
        )
        sched = torch.optim.lr_scheduler.LinearLR(opt, start_factor=0.2, total_iters=5)

        for step in range(10):
            x = torch.randn(6, 8, device=dev, dtype=dtype)
            y = torch.randint(0, 4, (6,), device=dev)
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(m(x).float(), y)
            loss.backward()
            opt.observe_loss(loss)
            opt.step()
            sched.step()
            for p in m.parameters():
                assert torch.isfinite(p).all(), f"Non-finite parameter in mode={mode} at step {step}"

        assert opt.weight_drift() < 2.0, f"Unexpected fp16 drift explosion in mode={mode}: {opt.weight_drift()}"

        sd = copy.deepcopy(opt.state_dict())
        assert "metaplastic_meta" in sd and sd["metaplastic_meta"]["global_step"] == 10
        opt2 = MetaAnchorAdamW(
            m.parameters(),
            lr=5e-3,
            seed=1,
            state_mode=mode,
            state_device=("cpu" if mode == "compact" else "same"),
        )
        opt2.load_state_dict(sd)
        assert opt2._global_step == 10
        assert abs(opt2.last_surprise - opt.last_surprise) < 1e-8
        assert opt2.mean_consolidation() >= 0.0


def test_ablation_flags() -> None:
    """Verify every surgical ablation toggle executes cleanly without NaN and produces distinct trajectories."""
    configs = [
        dict(post_adam_gating=True),
        dict(post_adam_gating=False),
        dict(utility_mode="abs"),
        dict(use_cascade=False),
        dict(use_surprise=False),
        dict(use_anchor=False),
        dict(use_rejuv_noise=False),
    ]
    base = _make_tiny_net(99)
    finals = []
    for kw in configs:
        m = copy.deepcopy(base)
        opt = MetaPlasticAdamW(m.parameters(), lr=2e-3, seed=1, **kw)
        g = torch.Generator().manual_seed(77)
        for _ in range(15):
            x = torch.randn(16, 16, generator=g)
            y = torch.randint(0, 4, (16,), generator=g)
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(m(x), y)
            loss.backward()
            opt.step(loss=loss)
        vec = torch.cat([p.detach().flatten() for p in m.parameters()])
        assert torch.isfinite(vec).all()
        finals.append(vec)
    for idx in range(1, len(finals)):
        diff = float((finals[0] - finals[idx]).abs().max().item())
        assert diff > 1e-6, f"Ablation config {configs[idx]} had zero effect!"


def test_compact_gpu_vs_pinned_cpu_exact_parity() -> None:
    """Verify compact pinned-CPU offload with GPU-side casts matches on-device compact mode bit-for-bit."""
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if dev.type == "cuda" else torch.float32
    for opt_cls in (MetaPlasticAdamW, MetaAnchorAdamW):
        torch.manual_seed(123)
        w_dev = nn.Parameter(torch.randn(32, 32, device=dev, dtype=dtype))
        w_cpu = nn.Parameter(w_dev.detach().clone())
        opt_dev = opt_cls([w_dev], lr=1e-2, seed=7, state_mode="compact", state_device="same")
        opt_cpu = opt_cls([w_cpu], lr=1e-2, seed=7, state_mode="compact", state_device="cpu")
        for s in range(10):
            g = torch.randn_like(w_dev) * 0.2
            w_dev.grad = g.clone()
            w_cpu.grad = g.clone()
            opt_dev.step(loss=1.5 - 0.05 * s)
            opt_cpu.step(loss=1.5 - 0.05 * s)
        diff = float((w_dev.detach().float() - w_cpu.detach().float()).abs().max().item())
        assert diff == 0.0, f"{opt_cls.__name__} compact offload parity mismatch: {diff}"
