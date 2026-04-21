"""Generic train / evaluate loop for the LSTM autoencoder.

This module is intentionally framework-agnostic about federated vs local
training — the Flower client (Stage 4) and the centralized baseline
(Stage 8) both call `train_epochs` / `evaluate`.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

log = logging.getLogger(__name__)

RoundCallback = Callable[[int, Dict[str, float]], None]


@dataclass
class TrainReport:
    epoch_losses: List[float] = field(default_factory=list)
    final_loss: float = 0.0
    num_samples: int = 0
    wall_seconds: float = 0.0


def _build_optimizer(model: nn.Module, kind: str, lr: float) -> torch.optim.Optimizer:
    kind = kind.lower()
    if kind == "adam":
        return torch.optim.Adam(model.parameters(), lr=lr)
    if kind == "sgd":
        return torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)
    raise ValueError(f"Unknown optimizer: {kind}")


def train_epochs(
    model: nn.Module,
    loader: DataLoader,
    *,
    epochs: int = 5,
    lr: float = 1e-3,
    optimizer_kind: str = "adam",
    device: Optional[str] = None,
    loss_fn: Optional[nn.Module] = None,
    on_epoch_end: Optional[RoundCallback] = None,
) -> TrainReport:
    """Train the autoencoder for N epochs on the provided loader.

    Returns per-epoch mean loss + total sample count (used by FedAvg for
    weighting client updates).
    """
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.train()

    loss_fn = loss_fn or nn.MSELoss()
    optim = _build_optimizer(model, optimizer_kind, lr)

    report = TrainReport()
    t0 = time.time()

    for epoch in range(epochs):
        running_loss = 0.0
        running_n = 0
        for batch in loader:
            # Tolerate (x,) or (x, labels) batch shapes.
            x = batch[0] if isinstance(batch, (tuple, list)) else batch
            x = x.to(device, non_blocking=True)
            optim.zero_grad(set_to_none=True)
            x_hat = model(x)
            loss = loss_fn(x_hat, x)
            loss.backward()
            optim.step()

            bs = x.size(0)
            running_loss += loss.item() * bs
            running_n += bs

        mean_loss = running_loss / max(running_n, 1)
        report.epoch_losses.append(mean_loss)
        report.num_samples = running_n
        log.info("epoch %d/%d  loss=%.6f  samples=%d", epoch + 1, epochs, mean_loss, running_n)
        if on_epoch_end is not None:
            on_epoch_end(epoch, {"loss": mean_loss, "samples": running_n})

    report.final_loss = report.epoch_losses[-1] if report.epoch_losses else 0.0
    report.wall_seconds = time.time() - t0
    return report


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    *,
    device: Optional[str] = None,
) -> Dict[str, float]:
    """Mean reconstruction MSE over the loader."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    mse_sum = 0.0
    n = 0
    for batch in loader:
        x = batch[0] if isinstance(batch, (tuple, list)) else batch
        x = x.to(device, non_blocking=True)
        x_hat = model(x)
        err = ((x - x_hat) ** 2).mean(dim=(1, 2))
        mse_sum += err.sum().item()
        n += x.size(0)
    return {"mse": mse_sum / max(n, 1), "num_samples": float(n)}


@torch.no_grad()
def reconstruction_errors(
    model: nn.Module,
    loader: DataLoader,
    *,
    device: Optional[str] = None,
) -> np.ndarray:
    """Per-sample reconstruction MSE. Returned as 1-D numpy array (N,)."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    errs: List[np.ndarray] = []
    for batch in loader:
        x = batch[0] if isinstance(batch, (tuple, list)) else batch
        x = x.to(device, non_blocking=True)
        x_hat = model(x)
        e = ((x - x_hat) ** 2).mean(dim=(1, 2)).detach().cpu().numpy()
        errs.append(e)
    return np.concatenate(errs) if errs else np.empty((0,), dtype=np.float32)
