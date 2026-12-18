"""Drop-in PyTorch metaplastic optimizers (MetaPlasticAdamW & MetaAnchorAdamW).

Core design principles (validated across MLPs, ResNets, causal Transformers, and 1B+ LLMs):
1. Post-Adam synaptic modulation: plasticity gates multiply the Adam-normalized update ``g_hat``
   rather than raw gradients ``g`` so Adam's scale-invariance cannot cancel synaptic protection.
2. Directional Taylor utility & Synaptic Tagging (Frey & Morris 1997): measures first-order loss
   sensitivity ``-g * w`` (or non-negative ``max(-g*w, 0) + 0.15*|g*w|``) so conflicting future
   gradients do not silently erase previously consolidated importance.
3. Asymmetric 2-level Benna-Fusi cascade: tagged useful synapses consolidate rapidly while decay is
   10x-20x slower, keeping unused capacity plastic across dozens of sequential tasks.
4. Online surprise neuromodulation: relative prediction error smoothly scales effective plasticity.
5. Continuous anchor bridge (MetaAnchorAdamW): interpolates between initial prior ``theta_0``
   (rejuvenating free capacity) and a frozen-on-consolidation learned scaffold ``w_ref`` (protecting
   acquired memories without eroding them back to initialization).

Supports both standard single-device fp32 state (``state_mode="same"``) and VRAM-aware compact
mixed-precision/offloaded state (``state_mode="compact"``) for full fine-tuning of 1B-7B+ LLMs.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Iterable

import torch
from torch.optim import Optimizer


def _safe_std(t: torch.Tensor, floor: float) -> torch.Tensor | float:
    """Population standard deviation safe for 1-element scalar tensors."""
    if t.numel() <= 1:
        return floor
    return t.std(unbiased=False).clamp_min(floor)


def synaptic_tag(
    u: torch.Tensor,
    sharpness: float = 2.0,
    threshold: float = 0.35,
    cap: float = 0.94,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert per-tensor utility into normalized [0, 1] score and thresholded LTP consolidation tag."""
    if u.numel() <= 1:
        return torch.full_like(u, 0.5), torch.zeros_like(u)
    u_std = u.std(unbiased=False).clamp_min(1e-8)
    u_norm = torch.sigmoid(sharpness * (u - u.mean()) / u_std)
    tag = ((u_norm - threshold) / max(1.0 - threshold, 1e-4)).clamp(0.0, cap)
    return u_norm, tag


class _OnlineSurprise:
    """Bounded online relative prediction-error neuromodulator in [gain_min, gain_max]."""

    def __init__(self, ema_decay: float = 0.97, gain_min: float = 0.35, gain_span: float = 1.50):
        self.ema_decay = ema_decay
        self.gain_min = gain_min
        self.gain_span = gain_span
        self.ema: float | None = None
        self.var: float = 0.05
        self.last_gain: float = 1.0

    def update(self, loss_val: float) -> float:
        if not math.isfinite(loss_val):
            return self.last_gain
        if self.ema is None:
            self.ema = loss_val
            self.last_gain = 1.0
            return 1.0
        diff = loss_val - self.ema
        a = 1.0 - self.ema_decay
        self.var = self.ema_decay * self.var + a * (diff * diff)
        self.ema = self.ema_decay * self.ema + a * loss_val
        z = diff / max(math.sqrt(self.var), 0.05)
        z = max(-20.0, min(20.0, z))
        self.last_gain = self.gain_min + self.gain_span / (1.0 + math.exp(-0.8 * z))
        return self.last_gain

    def state_dict(self) -> dict[str, Any]:
        return {"ema": self.ema, "var": self.var, "last_gain": self.last_gain}

    def load_state_dict(self, d: dict[str, Any]) -> None:
        self.ema = d.get("ema")
        self.var = float(d.get("var", 0.05))
        self.last_gain = float(d.get("last_gain", 1.0))


class BaseMetaPlasticOptimizer(Optimizer):
    """Base drop-in PyTorch optimizer implementing the unified MetaPlastic / MetaAnchor update law.

    Args:
        params: Iterable of parameters or parameter-group dicts.
        lr: Base learning rate.
        betas: Adam momentum coefficients ``(beta1, beta2)``.
        eps: Numerical stability epsilon in Adam denominator.
        beta_fast: Fast EMA decay for synaptic utility and consolidation rise rate ``1 - beta_fast``.
        beta_slow: Slow Benna-Fusi decay rate ``1 - beta_slow`` for consolidation erosion.
        tag_sharpness: Sigmoid steepness converting z-scored utility into synaptic tag.
        tag_threshold: Synaptic tagging & capture threshold in ``[0, 1)``.
        consol_cap: Upper ceiling on per-synapse consolidation state ``c_slow``.
        tag_mix: Weight of instantaneous tag in ``consol = max(tag_mix * tag, c_slow)``.
        gamma: Plasticity shielding exponent ``p = (1 - consol)^gamma``.
        plasticity_floor: Minimum residual plasticity floor preventing total synaptic freeze.
        prior_lambda: Rejuvenation anchor strength pulling unconsolidated synapses toward ``theta_0``.
        memory_lambda: Elastic memory anchor strength pulling consolidated synapses toward ``w_ref``.
            Set to ``0.0`` for ``MetaPlasticAdamW`` (pure prior pull scaled by plasticity).
        w_ref_eta: Tracking rate for the learned memory scaffold ``w_ref``.
        rejuv_sigma: Relative Gaussian rejuvenation noise scale on unconsolidated synapses.
        utility_mode: ``"directional"`` (``-g*w``), ``"nonneg"`` (``max(-g*w, 0) + 0.15*|g*w|``),
            or ``"abs"`` (``|g*w|``, for ablations).
        post_adam_gating: If ``True`` (recommended), modulates Adam-normalized ``g_hat``; if ``False``,
            modulates raw gradients before Adam (for ablation proving Adam scale-invariance cancellation).
        use_cascade: If ``True``, maintains asymmetric 2-level Benna-Fusi state ``c_slow``.
        use_surprise: If ``True``, modulates step size with online prediction-error surprise when loss
            is passed to ``step(loss=...)`` or ``observe_loss(...)``.
        use_anchor: If ``True``, applies prior/memory anchor regularization.
        use_rejuv_noise: If ``True``, applies scale-matched rejuvenation noise on free synapses.
        seed: Optional deterministic RNG seed for rejuvenation noise.
        state_mode: ``"same"`` (fp32 states on parameter device) or ``"compact"`` (fp32 master +
            bf16 moments/utility/anchors + uint8 consolidation for 1B-7B+ LLM full fine-tuning).
        state_device: Target device for compact states (``"auto"``, ``"cpu"``, ``"cuda:1"``, etc.).
            In ``"auto"`` mode on multi-GPU setups where parameters live on ``cuda:0``, automatically
            distributes compact states across ``cuda:1``, ``cuda:0``, and pinned host RAM according to
            available VRAM headroom and executes the fp32 step on ``cuda:1`` to minimize PCIe traffic.
    """

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter] | Iterable[dict[str, Any]],
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.98),
        eps: float = 1e-8,
        beta_fast: float = 0.98,
        beta_slow: float = 0.999,
        tag_sharpness: float = 2.0,
        tag_threshold: float = 0.35,
        consol_cap: float = 0.94,
        tag_mix: float = 0.80,
        gamma: float = 1.0,
        plasticity_floor: float = 0.06,
        prior_lambda: float = 0.02,
        memory_lambda: float = 0.0,
        w_ref_eta: float = 0.04,
        rejuv_sigma: float = 0.003,
        utility_mode: str = "directional",
        post_adam_gating: bool = True,
        use_cascade: bool = True,
        use_surprise: bool = True,
        use_anchor: bool = True,
        use_rejuv_noise: bool = True,
        sleep_gate_floor: float = 1.0,
        sleep_lr_scale: float = 0.5,
        seed: int | None = None,
        state_mode: str = "same",
        state_device: str | None = None,
    ) -> None:
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if utility_mode not in ("directional", "nonneg", "abs"):
            raise ValueError(f"Invalid utility_mode: {utility_mode}")
        if state_mode not in ("same", "compact"):
            raise ValueError(f"Invalid state_mode: {state_mode}")
        if not (0.0 <= sleep_gate_floor <= 1.0):
            raise ValueError(f"Invalid sleep_gate_floor: {sleep_gate_floor}")

        defaults = dict(
            lr=lr,
            betas=betas,
            eps=eps,
            beta_fast=beta_fast,
            beta_slow=beta_slow,
            tag_sharpness=tag_sharpness,
            tag_threshold=tag_threshold,
            consol_cap=consol_cap,
            tag_mix=tag_mix,
            gamma=gamma,
            plasticity_floor=plasticity_floor,
            prior_lambda=prior_lambda,
            memory_lambda=memory_lambda,
            w_ref_eta=w_ref_eta,
            rejuv_sigma=rejuv_sigma,
            utility_mode=utility_mode,
            post_adam_gating=post_adam_gating,
            use_cascade=use_cascade,
            use_surprise=use_surprise,
            use_anchor=use_anchor,
            use_rejuv_noise=use_rejuv_noise,
            sleep_gate_floor=sleep_gate_floor,
            sleep_lr_scale=sleep_lr_scale,
        )
        super().__init__(params, defaults)

        self.state_mode = state_mode
        self.state_device_spec = state_device or ("auto" if state_mode == "compact" else "same")
        self.seed = seed
        self._generators: dict[str, torch.Generator] = {}
        self._surprise = _OnlineSurprise()
        self._pending_loss: float | None = None
        self._global_step: int = 0
        self._placement: dict[str, torch.device] | None = None

        # Snapshot initial anchor theta_0 immediately at construction (matches L2-Init & Stage-1/2 exactly)
        self._init_states()

    def _get_generator(self, dev: torch.device) -> torch.Generator | None:
        if self.seed is None:
            return None
        key = str(dev)
        if key not in self._generators:
            g = torch.Generator(device=dev)
            g.manual_seed(self.seed * 7919 + 17)
            self._generators[key] = g
        return self._generators[key]

    def _plan_compact_placement(self, param_dev: torch.device, total_numel: int, need_wref: bool) -> dict[str, torch.device]:
        """VRAM-aware tier placement for compact LLM states (zero hardcoded model sizes)."""
        spec = self.state_device_spec
        if spec == "same":
            return {k: param_dev for k in ("compute", "master", "moments", "utility", "anchors")}
        if spec == "cpu":
            cpu = torch.device("cpu")
            return {
                "compute": param_dev if param_dev.type == "cuda" else cpu,
                "master": cpu,
                "moments": cpu,
                "utility": cpu,
                "anchors": cpu,
            }

        # Explicit target CUDA device or "auto"
        target_cuda: torch.device | None = None
        if spec == "auto":
            if param_dev.type == "cuda" and torch.cuda.device_count() >= 2 and (param_dev.index or 0) == 0:
                target_cuda = torch.device("cuda:1")
        else:
            cand = torch.device(spec)
            if cand.type == "cuda":
                target_cuda = cand

        bytes_master = total_numel * 4
        bytes_moments = total_numel * 4        # m1 bf16 (2B) + m2 bf16 (2B)
        bytes_util = total_numel * 3           # u bf16 (2B) + c_u8 (1B)
        bytes_anchors = total_numel * (4 if need_wref else 2)  # theta0 bf16 + optional w_ref bf16
        cpu = torch.device("cpu")

        if target_cuda is None:
            # Single-GPU (e.g., L4 24GB / A100 40GB) or CPU fallback: pack tiers into param_dev up to VRAM headroom.
            # Scale-invariant reserve: exact bf16/fp16 gradient buffer (2*total_numel) + 6.5 GB activations/logits.
            if param_dev.type != "cuda":
                return {"compute": cpu, "master": cpu, "moments": cpu, "utility": cpu, "anchors": cpu}
            free_p, _ = torch.cuda.mem_get_info(param_dev)
            headroom_p = (total_numel * 2) + int(4.2 * (1024**3))
            avail_p = max(0, free_p - headroom_p)
            placement: dict[str, torch.device] = {"compute": param_dev}
            for name, nbytes in (
                ("master", bytes_master),
                ("moments", bytes_moments),
                ("utility", bytes_util),
                ("anchors", bytes_anchors),
            ):
                if nbytes <= avail_p:
                    placement[name] = param_dev
                    avail_p -= nbytes
                else:
                    placement[name] = cpu
            return placement

        # Multi-GPU: measure real free VRAM on both GPUs (scale-invariant grad + activation headroom).
        free_s, _ = torch.cuda.mem_get_info(target_cuda)
        free_p, _ = torch.cuda.mem_get_info(param_dev)
        headroom_s = int(2.4 * (1024**3))
        headroom_p = (total_numel * 2) + int(4.5 * (1024**3))
        avail_s = max(0, free_s - headroom_s)
        avail_p = max(0, free_p - headroom_p)

        placement = {"compute": target_cuda}

        # Tier 1: fp32 master + bf16 moments on target_cuda (highest PCIe bandwidth savings!)
        if bytes_master + bytes_moments <= avail_s:
            placement["master"] = target_cuda
            placement["moments"] = target_cuda
            avail_s -= bytes_master + bytes_moments
        else:
            placement["master"] = cpu
            placement["moments"] = cpu

        # Tier 2: utility + uint8 consolidation on target_cuda -> else param_dev -> else cpu
        if bytes_util <= avail_s:
            placement["utility"] = target_cuda
            avail_s -= bytes_util
        elif bytes_util <= avail_p:
            placement["utility"] = param_dev
            avail_p -= bytes_util
        else:
            placement["utility"] = cpu

        # Tier 3: anchors (theta_0, w_ref) on target_cuda -> else param_dev -> else cpu
        if bytes_anchors <= avail_s:
            placement["anchors"] = target_cuda
            avail_s -= bytes_anchors
        elif bytes_anchors <= avail_p:
            placement["anchors"] = param_dev
            avail_p -= bytes_anchors
        else:
            placement["anchors"] = cpu

        return placement

    def _init_states(self) -> None:
        all_params = [p for g in self.param_groups for p in g["params"] if p.requires_grad]
        if not all_params:
            return
        param_dev = all_params[0].device
        total_numel = sum(p.numel() for p in all_params)
        need_wref = any(g["memory_lambda"] > 0.0 for g in self.param_groups)

        if self.state_mode == "compact":
            self._placement = self._plan_compact_placement(param_dev, total_numel, need_wref)
        else:
            self._placement = {k: param_dev for k in ("compute", "master", "moments", "utility", "anchors")}

        pl = self._placement
        for group in self.param_groups:
            use_wref = group["memory_lambda"] > 0.0
            for p in group["params"]:
                if not p.requires_grad:
                    continue
                st = self.state[p]
                if st:
                    continue
                st["step"] = 0
                if self.state_mode == "same":
                    # Always store optimizer states in fp32 even if params are fp16/bf16 so m2=g^2 never underflows!
                    s_dtype = torch.float32
                    if p.dtype != torch.float32:
                        st["master"] = p.detach().to(dtype=s_dtype).clone()
                    st["exp_avg"] = torch.zeros(p.shape, device=p.device, dtype=s_dtype)
                    st["exp_avg_sq"] = torch.zeros(p.shape, device=p.device, dtype=s_dtype)
                    st["u_fast"] = torch.zeros(p.shape, device=p.device, dtype=s_dtype)
                    st["c_slow"] = torch.zeros(p.shape, device=p.device, dtype=s_dtype)
                    st["theta0"] = p.detach().to(dtype=s_dtype).clone()
                    if use_wref:
                        st["w_ref"] = p.detach().to(dtype=s_dtype).clone()
                else:
                    use_pin = param_dev.type == "cuda"

                    def _to_tier(src: torch.Tensor, dev: torch.device, dt: torch.dtype) -> torch.Tensor:
                        # Cast on source GPU BEFORE copying to CPU so only compact bytes cross PCIe!
                        t = src.detach().to(dtype=dt).to(dev).clone()
                        if use_pin and dev.type == "cpu":
                            try:
                                t = t.pin_memory()
                            except RuntimeError:
                                pass
                        return t

                    def _zeros_tier(shape: torch.Size, dev: torch.device, dt: torch.dtype) -> torch.Tensor:
                        if use_pin and dev.type == "cpu":
                            try:
                                return torch.zeros(shape, device=dev, dtype=dt, pin_memory=True)
                            except RuntimeError:
                                pass
                        return torch.zeros(shape, device=dev, dtype=dt)

                    st["master"] = _to_tier(p, pl["master"], torch.float32)
                    st["exp_avg"] = _zeros_tier(p.shape, pl["moments"], torch.bfloat16)
                    st["exp_avg_sq"] = _zeros_tier(p.shape, pl["moments"], torch.bfloat16)
                    st["u_fast"] = _zeros_tier(p.shape, pl["utility"], torch.bfloat16)
                    st["c_u8"] = _zeros_tier(p.shape, pl["utility"], torch.uint8)
                    st["theta0"] = _to_tier(p, pl["anchors"], torch.bfloat16)
                    if use_wref:
                        st["w_ref"] = _to_tier(p, pl["anchors"], torch.bfloat16)

    def observe_loss(self, loss_val: float | torch.Tensor) -> None:
        """Record the scalar loss prior to ``step()`` (convenient with GradScaler or HF Trainer)."""
        self._pending_loss = float(loss_val.item() if isinstance(loss_val, torch.Tensor) else loss_val)

    @property
    def last_surprise(self) -> float:
        return self._surprise.last_gain

    @property
    def placement(self) -> dict[str, torch.device]:
        return dict(self._placement or {})

    @torch.no_grad()
    def mean_consolidation(self) -> float:
        vals: list[float] = []
        for group in self.param_groups:
            for p in group["params"]:
                st = self.state.get(p)
                if not st:
                    continue
                if "c_slow" in st:
                    vals.append(float(st["c_slow"].float().mean().item()))
                elif "c_u8" in st:
                    vals.append(float(st["c_u8"].float().mean().item()) / 255.0)
        return sum(vals) / len(vals) if vals else 0.0

    @torch.no_grad()
    def weight_drift(self) -> float:
        sq = 0.0
        for group in self.param_groups:
            for p in group["params"]:
                st = self.state.get(p)
                if not st or "theta0" not in st:
                    continue
                diff = p.detach().float() - st["theta0"].to(p.device, dtype=torch.float32)
                sq += float((diff * diff).sum().item())
        return math.sqrt(max(sq, 0.0))

    def _compute_utility(self, g: torch.Tensor, w: torch.Tensor, mode: str) -> torch.Tensor:
        if mode == "directional":
            return -g * w
        if mode == "nonneg":
            gw = g * w
            return (-gw).clamp_min(0.0) + 0.15 * gw.abs()
        return (g * w).abs()

    def _apply_update(
        self,
        w: torch.Tensor,
        g: torch.Tensor,
        m1: torch.Tensor,
        m2: torch.Tensor,
        u: torch.Tensor,
        cs: torch.Tensor,
        theta0: torch.Tensor,
        w_ref: torch.Tensor | None,
        step_t: int,
        surprise: float,
        group: dict[str, Any],
        mode: str = "wake",
        sleep_lr_scale: float | None = None,
    ) -> None:
        """In-place fp32 synaptic update law (identical across same-device and compact modes).

        Supports asymmetric Wake-Sleep Metaplasticity:
          - ``mode="wake"``: exact Paper-1 post-Adam synaptic protection ``(1 - consol)^gamma``,
            asymmetric Benna-Fusi cascade, online surprise neuromodulation, and rejuvenation noise.
          - ``mode="sleep"``: NREM functional re-calibration (un-damped or floor-gated repair on
            consolidated circuits), upward-only synaptic capture on reactivated synapses, zero
            rejuvenation noise, and no surprise distortion.
        """
        b1, b2 = group["betas"]
        eps = group["eps"]
        bc1, bc2 = 1.0 - b1**step_t, 1.0 - b2**step_t
        beta_fast = group["beta_fast"]
        beta_slow = group["beta_slow"]
        cap = group["consol_cap"]
        is_sleep = mode == "sleep"

        # 1. Directional Taylor utility + Synaptic Tagging & Capture
        u_inst = self._compute_utility(g, w, group["utility_mode"])
        u.mul_(beta_fast).add_(u_inst, alpha=1.0 - beta_fast)
        _, tag = synaptic_tag(u, sharpness=group["tag_sharpness"], threshold=group["tag_threshold"], cap=cap)

        # 2. Asymmetric 2-level Benna-Fusi consolidation cascade
        if group["use_cascade"]:
            cs.add_(torch.clamp(tag - cs, min=0.0), alpha=1.0 - beta_fast)
            if not is_sleep:
                # Wake allows slow decay of unused synapses; Sleep performs upward-only NREM capture
                cs.sub_(torch.clamp(cs - tag, min=0.0), alpha=1.0 - beta_slow)
            cs.clamp_(0.0, cap)
            consol = torch.maximum(tag * group["tag_mix"], cs)
        else:
            if not is_sleep:
                cs.copy_(tag)
            else:
                cs.copy_(torch.maximum(cs, tag))
            consol = cs if is_sleep else tag

        floor = group["plasticity_floor"]
        free = (1.0 - consol).clamp(floor, 1.0)
        plasticity = free.pow(group["gamma"]).clamp(floor, 1.0) if group["gamma"] != 1.0 else free

        if is_sleep:
            # Asymmetric Sleep gating: allow functional distillation to re-calibrate consolidated synapses
            s_floor = group["sleep_gate_floor"]
            eff_gate = s_floor + (1.0 - s_floor) * plasticity if s_floor < 1.0 else None
        else:
            eff_gate = plasticity

        # 3. Adam moment normalization (post-Adam gating avoids scale-invariance cancellation!)
        if group["post_adam_gating"]:
            m1.mul_(b1).add_(g, alpha=1.0 - b1)
            m2.mul_(b2).addcmul_(g, g, value=1.0 - b2)
            g_hat = (m1 / bc1) / ((m2 / bc2).sqrt() + eps)
            grad_term = g_hat if eff_gate is None else (eff_gate * g_hat)
        else:
            g_mod = g if eff_gate is None else (eff_gate * g)
            m1.mul_(b1).add_(g_mod, alpha=1.0 - b1)
            m2.mul_(b2).addcmul_(g_mod, g_mod, value=1.0 - b2)
            grad_term = (m1 / bc1) / ((m2 / bc2).sqrt() + eps)

        if is_sleep:
            s_scale = group["sleep_lr_scale"] if sleep_lr_scale is None else sleep_lr_scale
            eff_lr = group["lr"] * s_scale
            w.add_(grad_term, alpha=-eff_lr)
            # Keep MetaAnchor w_ref smoothly aligned with sleep-consolidated weights on consolidated traces
            if group["memory_lambda"] > 0.0 and w_ref is not None and group["w_ref_eta"] > 0.0:
                w_ref.lerp_(w, 0.5 * group["w_ref_eta"] * (cs * cs))
            return

        # 4. Anti-spectral-collapse rejuvenation noise strictly on unconsolidated synapses (Wake only)
        gen = self._get_generator(w.device)
        if group["use_rejuv_noise"] and group["rejuv_sigma"] > 0.0:
            p_scale = _safe_std(w, 0.01)
            noise = torch.randn(w.shape, generator=gen, device=w.device, dtype=w.dtype) * (group["rejuv_sigma"] * p_scale)
        else:
            noise = None

        # 5. Anchor regularization: MetaPlastic (prior pull on free synapses) vs MetaAnchor (theta_0 <-> w_ref bridge)
        eff_lr = group["lr"] * (surprise if group["use_surprise"] else 1.0)
        mem_lam = group["memory_lambda"]
        prior_lam = group["prior_lambda"]

        if mem_lam > 0.0 and w_ref is not None:
            # MetaAnchor continuous bridge: w_ref tracks free weights and freezes as c_slow -> 1
            w_ref.lerp_(w, group["w_ref_eta"] * (1.0 - cs).pow(2))
            cs2 = cs * cs
            update = grad_term
            if noise is not None:
                update = update + (plasticity * (1.0 - cs2)) * noise
            if group["use_anchor"]:
                anchor = (1.0 - cs2) * theta0 + cs2 * w_ref
                anchor_pull = (prior_lam * (1.0 - cs2) + mem_lam * cs2) * (w - anchor)
                update = update + anchor_pull
            w.add_(update, alpha=-eff_lr)
        else:
            # MetaPlastic classic: prior rejuvenation scaled by plasticity
            update = grad_term
            if group["use_anchor"] and prior_lam > 0.0:
                update = update + plasticity * (prior_lam * (w - theta0))
            if noise is not None:
                update = update + plasticity * noise
            w.add_(update, alpha=-eff_lr)

    @torch.no_grad()
    def sleep_step(
        self,
        *,
        loss: float | torch.Tensor | None = None,
        sleep_lr_scale: float | None = None,
    ) -> float | None:
        """Convenience alias for ``step(loss=loss, mode='sleep', sleep_lr_scale=sleep_lr_scale)``."""
        return self.step(loss=loss, mode="sleep", sleep_lr_scale=sleep_lr_scale)

    @torch.no_grad()
    def step(
        self,
        closure: Callable[[], float] | None = None,
        *,
        loss: float | torch.Tensor | None = None,
        mode: str = "wake",
        sleep_lr_scale: float | None = None,
    ) -> float | None:
        """Perform a single optimization step.

        Args:
            closure: Optional closure re-evaluating the model and returning the loss.
            loss: Optional scalar loss for online surprise neuromodulation (used in ``mode='wake'``).
                May also be provided beforehand via ``observe_loss(loss)``.
            mode: ``'wake'`` (default, exact Paper-1 metaplastic protection) or ``'sleep'``
                (asymmetric NREM functional re-calibration + upward-only synaptic capture).
            sleep_lr_scale: Optional override for sleep step learning-rate multiplier.
        """
        if mode not in ("wake", "sleep"):
            raise ValueError(f"Invalid step mode: {mode!r} (expected 'wake' or 'sleep')")
        loss_out: float | None = None
        if closure is not None:
            with torch.enable_grad():
                loss_out = closure()

        if loss is not None:
            loss_val = float(loss.item() if isinstance(loss, torch.Tensor) else loss)
        elif self._pending_loss is not None:
            loss_val = self._pending_loss
        elif loss_out is not None:
            loss_val = float(loss_out.item() if isinstance(loss_out, torch.Tensor) else loss_out)
        else:
            loss_val = None
        self._pending_loss = None

        self._global_step += 1
        if mode == "wake":
            surprise = self._surprise.update(loss_val) if loss_val is not None else 1.0
        else:
            surprise = 1.0

        # Ensure any lazily added parameters have initialized state
        if any(p.requires_grad and len(self.state[p]) == 0 for g in self.param_groups for p in g["params"]):
            self._init_states()

        compute_dev = (self._placement or {}).get("compute")

        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                st = self.state[p]
                st["step"] += 1
                step_t = st["step"]

                if self.state_mode == "same":
                    g = p.grad
                    w_ref = st.get("w_ref")
                    if p.dtype == torch.float32:
                        self._apply_update(
                            p, g, st["exp_avg"], st["exp_avg_sq"], st["u_fast"],
                            st["c_slow"], st["theta0"], w_ref, step_t, surprise, group,
                            mode=mode, sleep_lr_scale=sleep_lr_scale,
                        )
                    else:
                        pf = st["master"]
                        self._apply_update(
                            pf, g.float(), st["exp_avg"], st["exp_avg_sq"], st["u_fast"],
                            st["c_slow"], st["theta0"], w_ref, step_t, surprise, group,
                            mode=mode, sleep_lr_scale=sleep_lr_scale,
                        )
                        p.copy_(pf.to(p.dtype))
                else:
                    # Compact offloaded mode: transfer native compact dtypes (bf16/uint8) first,
                    # cast to fp32 ON `compute_dev` (avoiding slow CPU bf16 emulation & 2x PCIe traffic),
                    # and cast back on GPU before async copy into pinned CPU tiers.
                    cdev = compute_dev if compute_dev is not None else p.device
                    nb = cdev.type == "cuda"
                    g = p.grad.to(cdev, non_blocking=nb).float()
                    pf = st["master"].to(cdev, non_blocking=nb).float()
                    m1 = st["exp_avg"].to(cdev, non_blocking=nb).float()
                    m2 = st["exp_avg_sq"].to(cdev, non_blocking=nb).float()
                    u = st["u_fast"].to(cdev, non_blocking=nb).float()
                    cs = st["c_u8"].to(cdev, non_blocking=nb).float() / 255.0
                    t0 = st["theta0"].to(cdev, non_blocking=nb).float()
                    w_ref_s = st.get("w_ref")
                    wr = w_ref_s.to(cdev, non_blocking=nb).float() if w_ref_s is not None else None

                    self._apply_update(
                        pf, g, m1, m2, u, cs, t0, wr, step_t, surprise, group,
                        mode=mode, sleep_lr_scale=sleep_lr_scale,
                    )

                    if pf.data_ptr() != st["master"].data_ptr():
                        st["master"].copy_(pf, non_blocking=nb)
                    st["exp_avg"].copy_(m1.to(torch.bfloat16), non_blocking=nb)
                    st["exp_avg_sq"].copy_(m2.to(torch.bfloat16), non_blocking=nb)
                    st["u_fast"].copy_(u.to(torch.bfloat16), non_blocking=nb)
                    st["c_u8"].copy_((cs * 255.0).round().to(torch.uint8), non_blocking=nb)
                    if w_ref_s is not None and wr is not None:
                        w_ref_s.copy_(wr.to(torch.bfloat16), non_blocking=nb)
                    p.copy_(pf.to(p.dtype), non_blocking=nb)

        if (
            self.state_mode == "compact"
            and compute_dev is not None
            and compute_dev.type == "cuda"
            and any(d.type == "cpu" for k, d in (self._placement or {}).items() if k != "compute")
        ):
            torch.cuda.synchronize(compute_dev)

        return loss_out

    def state_dict(self) -> dict[str, Any]:
        sd = super().state_dict()
        sd["metaplastic_meta"] = {
            "global_step": self._global_step,
            "surprise": self._surprise.state_dict(),
            "state_mode": self.state_mode,
        }
        return sd

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        meta = state_dict.pop("metaplastic_meta", None)
        super().load_state_dict(state_dict)
        if meta:
            self._global_step = int(meta.get("global_step", 0))
            if "surprise" in meta:
                self._surprise.load_state_dict(meta["surprise"])


class MetaPlasticAdamW(BaseMetaPlasticOptimizer):
    """Drop-in MetaPlastic-Engine optimizer (P5 Stage-1 Transformer #1 & Stage-2 LLM EM #1).

    Combines post-Adam directional Taylor utility ``-g*w``, 2-level asymmetric Benna-Fusi
    consolidation, online surprise neuromodulation, and prior-anchored spectral rejuvenation.
    Zero inference cost, zero replay, zero task IDs.
    """

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter] | Iterable[dict[str, Any]],
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.98),
        eps: float = 1e-8,
        beta_fast: float = 0.98,
        beta_slow: float = 0.999,
        tag_sharpness: float = 2.0,
        tag_threshold: float = 0.35,
        consol_cap: float = 0.94,
        tag_mix: float = 0.80,
        gamma: float = 1.0,
        plasticity_floor: float = 0.06,
        prior_lambda: float = 0.02,
        rejuv_sigma: float = 0.003,
        utility_mode: str = "directional",
        post_adam_gating: bool = True,
        use_cascade: bool = True,
        use_surprise: bool = True,
        use_anchor: bool = True,
        use_rejuv_noise: bool = True,
        sleep_gate_floor: float = 1.0,
        sleep_lr_scale: float = 0.5,
        seed: int | None = None,
        state_mode: str = "same",
        state_device: str | None = None,
    ) -> None:
        super().__init__(
            params=params,
            lr=lr,
            betas=betas,
            eps=eps,
            beta_fast=beta_fast,
            beta_slow=beta_slow,
            tag_sharpness=tag_sharpness,
            tag_threshold=tag_threshold,
            consol_cap=consol_cap,
            tag_mix=tag_mix,
            gamma=gamma,
            plasticity_floor=plasticity_floor,
            prior_lambda=prior_lambda,
            memory_lambda=0.0,
            w_ref_eta=0.0,
            rejuv_sigma=rejuv_sigma,
            utility_mode=utility_mode,
            post_adam_gating=post_adam_gating,
            use_cascade=use_cascade,
            use_surprise=use_surprise,
            use_anchor=use_anchor,
            use_rejuv_noise=use_rejuv_noise,
            sleep_gate_floor=sleep_gate_floor,
            sleep_lr_scale=sleep_lr_scale,
            seed=seed,
            state_mode=state_mode,
            state_device=state_device,
        )


class MetaAnchorAdamW(BaseMetaPlasticOptimizer):
    """Drop-in MetaAnchor-Engine optimizer (P5 Stage-1 CNN #1 & Stage-2 LLM NLL/Forgetting #1).

    Extends ``MetaPlasticAdamW`` with non-negative utility tagging and the continuous anchor bridge:
    ``a_i = (1 - c_i^2) * theta_{0,i} + c_i^2 * w_i^{ref}``, simultaneously rejuvenating free
    synapses toward ``theta_0`` while elastically protecting consolidated memories around learned
    ``w_ref`` (zero inference cost, zero replay, zero task IDs).
    """

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter] | Iterable[dict[str, Any]],
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.98),
        eps: float = 1e-8,
        beta_fast: float = 0.98,
        beta_slow: float = 0.999,
        tag_sharpness: float = 2.0,
        tag_threshold: float = 0.40,
        consol_cap: float = 0.96,
        tag_mix: float = 0.75,
        gamma: float = 1.5,
        plasticity_floor: float = 0.01,
        prior_lambda: float = 0.02,
        memory_lambda: float = 0.06,
        w_ref_eta: float = 0.04,
        rejuv_sigma: float = 0.003,
        utility_mode: str = "nonneg",
        post_adam_gating: bool = True,
        use_cascade: bool = True,
        use_surprise: bool = True,
        use_anchor: bool = True,
        use_rejuv_noise: bool = True,
        sleep_gate_floor: float = 1.0,
        sleep_lr_scale: float = 0.5,
        seed: int | None = None,
        state_mode: str = "same",
        state_device: str | None = None,
    ) -> None:
        super().__init__(
            params=params,
            lr=lr,
            betas=betas,
            eps=eps,
            beta_fast=beta_fast,
            beta_slow=beta_slow,
            tag_sharpness=tag_sharpness,
            tag_threshold=tag_threshold,
            consol_cap=consol_cap,
            tag_mix=tag_mix,
            gamma=gamma,
            plasticity_floor=plasticity_floor,
            prior_lambda=prior_lambda,
            memory_lambda=memory_lambda,
            w_ref_eta=w_ref_eta,
            rejuv_sigma=rejuv_sigma,
            utility_mode=utility_mode,
            post_adam_gating=post_adam_gating,
            use_cascade=use_cascade,
            use_surprise=use_surprise,
            use_anchor=use_anchor,
            use_rejuv_noise=use_rejuv_noise,
            sleep_gate_floor=sleep_gate_floor,
            sleep_lr_scale=sleep_lr_scale,
            seed=seed,
            state_mode=state_mode,
            state_device=state_device,
        )
