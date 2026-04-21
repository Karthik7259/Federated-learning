"""Opacus wrapper: DP-SGD for the LSTM autoencoder.

Per the project spec:
  - Per-sample gradient clipping L2 = 1.0
  - Gaussian noise calibrated for (epsilon=1.0, delta=1e-5)
  - Fully configurable via YAML (backend/configs/default.yaml -> `privacy:`)

Usage (typical):

    from src.privacy.engine import DPConfig, make_private

    dp_cfg = DPConfig.from_dict(cfg["privacy"])
    model, optim, loader, accountant = make_private(
        model, optim, loader, dp_cfg, epochs=cfg["training"]["local_epochs"]
    )
    # ... train normally ...
    eps = accountant.get_epsilon(delta=dp_cfg.target_delta)

Notes:
- Opacus does not grad-sample plain `nn.LSTM`; `ModuleValidator.fix(...)`
  swaps them for `DPLSTM` before we wrap. Our AE uses separate per-layer
  LSTMs so the replacement is straightforward.
- If `noise_multiplier` is set in config we call `make_private` directly;
  otherwise we call `make_private_with_epsilon` to compute sigma from
  (eps, delta) and the loader's sample rate.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Optional, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

log = logging.getLogger(__name__)


@dataclass
class DPConfig:
    enabled: bool = True
    target_epsilon: float = 1.0
    target_delta: float = 1e-5
    max_grad_norm: float = 1.0
    noise_multiplier: Optional[float] = None   # auto-compute if None

    @classmethod
    def from_dict(cls, d: dict) -> "DPConfig":
        nm = d.get("noise_multiplier")
        return cls(
            enabled=bool(d.get("enabled", True)),
            target_epsilon=float(d.get("target_epsilon", 1.0)),
            target_delta=float(d.get("target_delta", 1e-5)),
            max_grad_norm=float(d.get("max_grad_norm", 1.0)),
            noise_multiplier=None if nm is None else float(nm),
        )


def _replace_lstms(module: nn.Module) -> nn.Module:
    """Walk the module tree and swap `nn.LSTM` for `DPLSTM` in place.

    Opacus 1.4's built-in `ModuleValidator.fix(...)` triggers a torch.load
    path that fails under PyTorch >= 2.6 (default `weights_only=True`).
    We do the replacement manually to stay independent of that code path.
    """
    from opacus.layers import DPLSTM

    for name, child in list(module.named_children()):
        if isinstance(child, nn.LSTM):
            dp = DPLSTM(
                input_size=child.input_size,
                hidden_size=child.hidden_size,
                num_layers=child.num_layers,
                bias=child.bias,
                batch_first=child.batch_first,
                dropout=child.dropout,
                bidirectional=child.bidirectional,
            )
            # Copy learned weights so we don't lose any pre-training.
            dp.load_state_dict(child.state_dict(), strict=False)
            setattr(module, name, dp)
        else:
            _replace_lstms(child)
    return module


def validate_and_fix(model: nn.Module) -> nn.Module:
    """Replace Opacus-incompatible layers (e.g., nn.LSTM -> DPLSTM) and
    verify the result passes Opacus's validator."""
    from opacus.validators import ModuleValidator

    model = _replace_lstms(model)
    errors = ModuleValidator.validate(model, strict=False)
    if errors:
        raise RuntimeError(
            f"Opacus validation failed after LSTM replacement: {errors}"
        )
    return model


def _rebuild_optimizer(old: torch.optim.Optimizer, model: nn.Module) -> torch.optim.Optimizer:
    """Create a fresh optimizer of the same class+hparams bound to `model`'s
    current parameters. Required after `nn.LSTM -> DPLSTM` replacement
    invalidates the old optimizer's parameter references.
    """
    group = old.param_groups[0]
    hparams = {k: v for k, v in group.items() if k != "params"}
    return old.__class__(model.parameters(), **hparams)


def make_private(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    data_loader: DataLoader,
    dp_cfg: DPConfig,
    epochs: int,
) -> Tuple[nn.Module, torch.optim.Optimizer, DataLoader, Any]:
    """Attach a PrivacyEngine to (model, optimizer, data_loader).

    Returns (private_model, private_optimizer, private_loader, accountant).
    The accountant exposes `.get_epsilon(delta=...)` after training.
    """
    from opacus import PrivacyEngine

    if not dp_cfg.enabled:
        raise ValueError("make_private called with DPConfig.enabled=False")

    model = validate_and_fix(model)
    # LSTM layer replacement invalidates the optimizer's parameter refs.
    optimizer = _rebuild_optimizer(optimizer, model)

    engine = PrivacyEngine()

    if dp_cfg.noise_multiplier is not None:
        log.info(
            "Attaching PrivacyEngine: sigma=%.4f max_grad_norm=%.3f (manual)",
            dp_cfg.noise_multiplier, dp_cfg.max_grad_norm,
        )
        priv_model, priv_optim, priv_loader = engine.make_private(
            module=model,
            optimizer=optimizer,
            data_loader=data_loader,
            noise_multiplier=dp_cfg.noise_multiplier,
            max_grad_norm=dp_cfg.max_grad_norm,
        )
    else:
        log.info(
            "Attaching PrivacyEngine: target_eps=%.3f target_delta=%.1e "
            "max_grad_norm=%.3f epochs=%d (auto sigma)",
            dp_cfg.target_epsilon, dp_cfg.target_delta,
            dp_cfg.max_grad_norm, epochs,
        )
        priv_model, priv_optim, priv_loader = engine.make_private_with_epsilon(
            module=model,
            optimizer=optimizer,
            data_loader=data_loader,
            epochs=epochs,
            target_epsilon=dp_cfg.target_epsilon,
            target_delta=dp_cfg.target_delta,
            max_grad_norm=dp_cfg.max_grad_norm,
        )
    return priv_model, priv_optim, priv_loader, engine.accountant


def current_epsilon(accountant: Any, delta: float) -> float:
    """Safe wrapper: some Opacus versions expose `.get_epsilon`, some don't
    attach an accountant if DP was skipped."""
    if accountant is None:
        return float("inf")
    try:
        return float(accountant.get_epsilon(delta=delta))
    except Exception:   # noqa: BLE001
        return float("inf")
