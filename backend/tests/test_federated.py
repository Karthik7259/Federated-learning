"""Tests for FedAvg aggregation correctness + parameter round-tripping."""
from __future__ import annotations

import numpy as np
import torch

from src.federated.model_utils import build_model, get_parameters, set_parameters
from src.model.autoencoder import AEConfig, LSTMAutoencoder


# ---------- parameter (de)serialization ----------------------------------------

def test_get_set_parameters_roundtrip():
    model = LSTMAutoencoder(AEConfig(input_dim=8, lstm_hidden=(16, 8), latent_dim=4))
    params = get_parameters(model)
    # Randomize model weights to ensure set_parameters actually writes.
    with torch.no_grad():
        for p in model.parameters():
            p.add_(torch.randn_like(p))
    # Restore and verify exact recovery.
    set_parameters(model, params)
    for saved, (_, current) in zip(params, model.state_dict().items()):
        np.testing.assert_allclose(saved, current.detach().cpu().numpy(), rtol=0, atol=0)


def test_set_parameters_rejects_wrong_count():
    model = LSTMAutoencoder(AEConfig(input_dim=8, lstm_hidden=(16, 8), latent_dim=4))
    params = get_parameters(model)[:-1]
    try:
        set_parameters(model, params)
    except ValueError as e:
        assert "mismatch" in str(e)
    else:
        raise AssertionError("expected ValueError for wrong param count")


def test_build_model_without_dp_is_plain_lstm():
    cfg = {
        "model": {"input_dim": 8, "lstm_hidden": [16, 8], "latent_dim": 4, "dropout": 0.0},
        "privacy": {"enabled": False},
    }
    m = build_model(cfg)
    # Plain nn.LSTM should be present.
    kinds = {type(mod).__name__ for mod in m.modules()}
    assert "LSTM" in kinds


def test_build_model_with_dp_is_dplstm():
    cfg = {
        "model": {"input_dim": 8, "lstm_hidden": [16, 8], "latent_dim": 4, "dropout": 0.0},
        "privacy": {"enabled": True, "target_epsilon": 1.0, "target_delta": 1e-5,
                    "max_grad_norm": 1.0, "noise_multiplier": None},
    }
    m = build_model(cfg)
    kinds = {type(mod).__name__ for mod in m.modules()}
    assert "DPLSTM" in kinds


# ---------- FedAvg averaging ----------------------------------------------------

def test_fedavg_weighted_average_matches_reference():
    """Flower's FedAvg weights client updates by num_examples. Verify our
    expected math on a synthetic 2-client case."""
    # Two clients, same shapes, different values.
    c1 = [np.array([1.0, 2.0, 3.0]), np.array([[1.0, 0.0], [0.0, 1.0]])]
    c2 = [np.array([3.0, 4.0, 5.0]), np.array([[0.0, 0.0], [0.0, 0.0]])]
    n1, n2 = 100, 300
    # Manual FedAvg:
    w1 = n1 / (n1 + n2)
    w2 = n2 / (n1 + n2)
    expected = [w1 * a + w2 * b for a, b in zip(c1, c2)]

    # Call Flower's aggregate as a black-box sanity check.
    from flwr.server.strategy.aggregate import aggregate

    results = [(c1, n1), (c2, n2)]
    out = aggregate(results)
    for a, b in zip(out, expected):
        np.testing.assert_allclose(a, b, rtol=1e-6)


def test_fedavg_ignores_zero_examples():
    """Client with 0 examples should not corrupt the average."""
    from flwr.server.strategy.aggregate import aggregate

    good = [np.ones(5)]
    zero = [np.zeros(5)]
    out = aggregate([(good, 100), (zero, 0)])
    np.testing.assert_allclose(out[0], good[0], rtol=1e-6)


# ---------- server metric aggregator -------------------------------------------

def test_server_weighted_average_of_metrics():
    from src.federated.server import _weighted_average
    metrics = [
        (100, {"loss": 0.5, "epsilon": 0.8}),
        (300, {"loss": 0.1, "epsilon": 1.2}),
    ]
    agg = _weighted_average(metrics)
    # loss: (100*0.5 + 300*0.1) / 400 = 0.2
    # epsilon: (100*0.8 + 300*1.2) / 400 = 1.1
    assert abs(agg["loss"] - 0.2) < 1e-9
    assert abs(agg["epsilon"] - 1.1) < 1e-9
