"""Minimal 2-line drop-in optimizer example comparing AdamW vs MetaPlasticAdamW on 10 sequential tasks."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from metaplastic import MetaAnchorAdamW, MetaPlasticAdamW


def make_sequential_cluster_tasks(
    n_tasks: int = 10,
    dim: int = 32,
    n_classes: int = 4,
    n_per_class: int = 64,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Build 10 sequential dense-input classification tasks (single head, zero task IDs)."""
    tasks: list[tuple[torch.Tensor, torch.Tensor]] = []
    for t in range(n_tasks):
        g = torch.Generator().manual_seed(1000 + t)
        centers = torch.randn(n_classes, dim, generator=g) * 1.4
        xs, ys = [], []
        for c in range(n_classes):
            xs.append(centers[c] + 0.55 * torch.randn(n_per_class, dim, generator=g))
            ys.append(torch.full((n_per_class,), c, dtype=torch.long))
        tasks.append((torch.cat(xs), torch.cat(ys)))
    return tasks


def run_demo(opt_name: str, tasks: list[tuple[torch.Tensor, torch.Tensor]], seed: int = 1) -> float:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    model = nn.Sequential(
        nn.Linear(32, 128),
        nn.SiLU(),
        nn.Linear(128, 128),
        nn.SiLU(),
        nn.Linear(128, 4),
    ).to(dev)

    if opt_name == "adamw":
        opt = torch.optim.AdamW(model.parameters(), lr=5e-3, weight_decay=0.01)
    elif opt_name == "metaplastic":
        opt = MetaPlasticAdamW(model.parameters(), lr=5e-3, seed=seed)
    else:
        opt = MetaAnchorAdamW(model.parameters(), lr=5e-3, seed=seed)

    for x_cpu, y_cpu in tasks:
        x, y = x_cpu.to(dev), y_cpu.to(dev)
        for _ in range(60):
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(x), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if isinstance(opt, (MetaPlasticAdamW, MetaAnchorAdamW)):
                opt.step(loss=loss)
            else:
                opt.step()

    with torch.no_grad():
        accs = [
            float((model(x.to(dev)).argmax(dim=-1) == y.to(dev)).float().mean().item())
            for x, y in tasks
        ]
    avg = 100.0 * sum(accs) / len(accs)
    old_avg = 100.0 * sum(accs[:-1]) / max(len(accs) - 1, 1)
    print(f"{opt_name:12s} | avg_acc={avg:5.1f}% | old_tasks={old_avg:5.1f}% | last_task={100.0 * accs[-1]:5.1f}%")
    return avg


if __name__ == "__main__":
    tasks = make_sequential_cluster_tasks()
    for name in ("adamw", "metaplastic", "metaanchor"):
        run_demo(name, tasks)
