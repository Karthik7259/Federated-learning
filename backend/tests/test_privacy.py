"""Tests for the Opacus DP wrapper.

- DPConfig parses YAML-shaped dicts.
- make_private returns a grad-sample wrapped model, an Opacus optimizer,
  and an accountant that yields a finite epsilon after a step.
- A single training step on DP-wrapped LSTM-AE runs end-to-end and the
  model parameters actually change (i.e., the noise+clip hooks don't
  silently zero gradients).
"""
from __future__ import annotations

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.model.autoencoder import AEConfig, LSTMAutoencoder
from src.privacy.engine import DPConfig, current_epsilon, make_private


@pytest.fixture(scope="module")
def toy_loader():
    torch.manual_seed(0)
    # 128 samples x seq_len=5 x input=8
    x = torch.randn(128, 5, 8)
    ds = TensorDataset(x)
    return DataLoader(ds, batch_size=16, shuffle=True, drop_last=True)


def _toy_model():
    cfg = AEConfig(input_dim=8, lstm_hidden=(16, 8), latent_dim=4, dropout=0.0)
    return LSTMAutoencoder(cfg)


def test_dpconfig_from_dict():
    cfg = DPConfig.from_dict({
        "enabled": True,
        "target_epsilon": 1.0,
        "target_delta": 1e-5,
        "max_grad_norm": 1.0,
        "noise_multiplier": None,
    })
    assert cfg.target_epsilon == 1.0
    assert cfg.target_delta == 1e-5
    assert cfg.max_grad_norm == 1.0
    assert cfg.noise_multiplier is None


def test_make_private_with_manual_sigma(toy_loader):
    torch.manual_seed(0)
    model = _toy_model()
    optim = torch.optim.Adam(model.parameters(), lr=1e-3)
    dp = DPConfig(enabled=True, max_grad_norm=1.0, noise_multiplier=1.1,
                  target_epsilon=1.0, target_delta=1e-5)
    priv_model, priv_optim, priv_loader, acc = make_private(
        model, optim, toy_loader, dp, epochs=1,
    )
    assert acc is not None
    # one training step must not crash
    batch = next(iter(priv_loader))
    x = batch[0]
    priv_optim.zero_grad(set_to_none=True)
    out = priv_model(x)
    ((out - x) ** 2).mean().backward()
    priv_optim.step()
    # accountant should report a finite epsilon after one step
    eps = current_epsilon(acc, dp.target_delta)
    assert eps > 0
    assert eps < float("inf")


def test_make_private_with_target_epsilon(toy_loader):
    """Auto sigma path: noise_multiplier=None -> Opacus computes it."""
    torch.manual_seed(0)
    model = _toy_model()
    optim = torch.optim.SGD(model.parameters(), lr=1e-2)
    dp = DPConfig(enabled=True, max_grad_norm=1.0, noise_multiplier=None,
                  target_epsilon=1.0, target_delta=1e-5)
    priv_model, priv_optim, priv_loader, acc = make_private(
        model, optim, toy_loader, dp, epochs=2,
    )
    # params should change after a step
    before = {k: v.detach().clone() for k, v in priv_model.named_parameters()}
    batch = next(iter(priv_loader))
    x = batch[0]
    priv_optim.zero_grad(set_to_none=True)
    out = priv_model(x)
    ((out - x) ** 2).mean().backward()
    priv_optim.step()
    changed = any(
        not torch.equal(before[k], v) for k, v in priv_model.named_parameters()
    )
    assert changed, "DP-wrapped optimizer did not update parameters"


def test_noise_injection_changes_gradients(toy_loader):
    """Clipping + Gaussian noise -> grads after step differ between two runs
    with the same data but different torch RNG (i.e., noise is stochastic)."""
    def one_step_grads(seed: int) -> torch.Tensor:
        torch.manual_seed(seed)
        model = _toy_model()
        optim = torch.optim.SGD(model.parameters(), lr=0.0)  # no update
        dp = DPConfig(enabled=True, max_grad_norm=1.0, noise_multiplier=2.0)
        priv_model, priv_optim, priv_loader, _ = make_private(
            model, optim, toy_loader, dp, epochs=1,
        )
        batch = next(iter(priv_loader))
        x = batch[0]
        priv_optim.zero_grad(set_to_none=True)
        out = priv_model(x)
        ((out - x) ** 2).mean().backward()
        priv_optim.step()
        # Collect a flat tensor of grads from the first linear layer.
        for name, p in priv_model.named_parameters():
            if "to_latent" in name and "weight" in name and p.grad is not None:
                return p.grad.detach().clone().flatten()
        raise AssertionError("no grad on to_latent.weight")

    g1 = one_step_grads(seed=1)
    g2 = one_step_grads(seed=2)
    assert not torch.allclose(g1, g2), "Gaussian noise should make grads differ across seeds"
