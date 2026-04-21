"""Shared model construction + parameter (de)serialization used by both
the Flower server (for initial parameters) and every Flower client.

Key invariant: **the state_dict schema of the client's model must match
the server's initial parameters and every other client**. If DP is
enabled, we replace every `nn.LSTM` with `opacus.layers.DPLSTM` on both
sides so the key/shape layout is identical across clients.
"""
from __future__ import annotations

from collections import OrderedDict
from typing import List

import numpy as np
import torch
import torch.nn as nn

from ..model.autoencoder import AEConfig, LSTMAutoencoder


def build_model(cfg: dict) -> nn.Module:
    """Instantiate the LSTM autoencoder from a full YAML config dict.

    If `privacy.enabled` is True in the config, swap `nn.LSTM` for
    `DPLSTM` so the state_dict is DP-compatible from the start.
    """
    ae_cfg = AEConfig.from_dict(cfg["model"])
    model = LSTMAutoencoder(ae_cfg)
    if cfg.get("privacy", {}).get("enabled", False):
        # Lazy import so the server image without opacus can still build a
        # model (useful for unit tests). In practice opacus is always present.
        from ..privacy.engine import validate_and_fix
        model = validate_and_fix(model)
    return model


def get_parameters(model: nn.Module) -> List[np.ndarray]:
    """Flower transmits parameters as a list of numpy arrays. Order matches
    `model.state_dict()` iteration order."""
    return [v.detach().cpu().numpy() for _, v in model.state_dict().items()]


def set_parameters(model: nn.Module, parameters: List[np.ndarray]) -> None:
    """Inverse of get_parameters. Uses state_dict key order for alignment."""
    keys = list(model.state_dict().keys())
    if len(keys) != len(parameters):
        raise ValueError(
            f"Parameter count mismatch: model has {len(keys)} tensors, "
            f"got {len(parameters)}"
        )
    new_state = OrderedDict()
    for k, v in zip(keys, parameters):
        new_state[k] = torch.as_tensor(v)
    model.load_state_dict(new_state, strict=True)
