"""Model-agnostic biologically inspired metaplastic optimizers for PyTorch.

Drop-in replacements for ``torch.optim.AdamW`` with zero inference overhead, zero raw-data replay,
and zero task-ID requirements:

- ``MetaPlasticAdamW``: Post-Adam directional Taylor utility + 2-level asymmetric Benna-Fusi
  consolidation cascade + online surprise neuromodulation + prior-anchored spectral rejuvenation.
- ``MetaAnchorAdamW``: Extends ``MetaPlasticAdamW`` with non-negative utility tagging and a
  continuous anchor bridge ``(1 - c^2) * theta_0 + c^2 * w_ref`` that rejuvenates unconsolidated
  synapses toward ``theta_0`` while elastically anchoring consolidated memories to learned ``w_ref``.
"""

from .optim import BaseMetaPlasticOptimizer, MetaAnchorAdamW, MetaPlasticAdamW
from .sleep import DreamItem, EphemeralDreamBuffer, GenerativeSleepEngine, topk_kl_loss, wake_dual_loss

__all__ = [
    "BaseMetaPlasticOptimizer",
    "MetaPlasticAdamW",
    "MetaAnchorAdamW",
    "DreamItem",
    "EphemeralDreamBuffer",
    "GenerativeSleepEngine",
    "topk_kl_loss",
    "wake_dual_loss",
]
__version__ = "0.2.0"
