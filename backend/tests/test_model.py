"""Unit tests for the LSTM autoencoder + sequence dataset."""
from __future__ import annotations

import numpy as np
import torch

from src.model.autoencoder import AEConfig, LSTMAutoencoder
from src.model.dataset import make_sequences


def test_make_sequences_shape():
    X = np.arange(100 * 78, dtype=np.float32).reshape(100, 78)
    w = make_sequences(X, seq_len=10, stride=1)
    assert w.shape == (91, 10, 78)
    # Zero-copy view: modifying X must be reflected in w (proves as_strided).
    # as_strided makes writeable=False so just verify values line up.
    np.testing.assert_array_equal(w[0], X[0:10])
    np.testing.assert_array_equal(w[-1], X[-10:])


def test_make_sequences_too_short():
    X = np.zeros((5, 78), dtype=np.float32)
    w = make_sequences(X, seq_len=10)
    assert w.shape == (0, 10, 78)


def test_autoencoder_forward_shape():
    cfg = AEConfig(input_dim=78, lstm_hidden=(128, 64), latent_dim=32, dropout=0.0)
    model = LSTMAutoencoder(cfg)
    x = torch.randn(4, 10, 78)
    y = model(x)
    assert y.shape == x.shape


def test_autoencoder_encode_latent_dim():
    cfg = AEConfig(input_dim=78, lstm_hidden=(128, 64), latent_dim=32, dropout=0.0)
    model = LSTMAutoencoder(cfg)
    z = model.encode(torch.randn(2, 10, 78))
    assert z.shape == (2, 32)


def test_autoencoder_learns_on_tiny_batch():
    """Smoke test: a single batch should fit after a handful of updates."""
    torch.manual_seed(0)
    cfg = AEConfig(input_dim=8, lstm_hidden=(16, 8), latent_dim=4, dropout=0.0)
    model = LSTMAutoencoder(cfg)
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    x = torch.randn(16, 5, 8)

    losses = []
    for _ in range(200):
        opt.zero_grad()
        out = model(x)
        loss = ((out - x) ** 2).mean()
        loss.backward()
        opt.step()
        losses.append(loss.item())

    # 200 steps at lr=1e-2 on a 16-sample fixed batch should comfortably halve.
    assert losses[-1] < losses[0] * 0.5, (
        f"AE failed to fit toy batch: {losses[0]:.4f} -> {losses[-1]:.4f}"
    )


def test_reconstruction_error_per_sample():
    cfg = AEConfig(input_dim=4, lstm_hidden=(8,), latent_dim=2, dropout=0.0)
    model = LSTMAutoencoder(cfg)
    x = torch.randn(3, 5, 4)
    x_hat = model(x)
    err = LSTMAutoencoder.reconstruction_error(x, x_hat)
    assert err.shape == (3,)
    assert torch.all(err >= 0)
