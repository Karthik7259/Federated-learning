"""Unit tests for Dirichlet partitioning and label normalization."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data.partition import dirichlet_partition
from src.data.labels import normalize_label, BENIGN


def _toy_df(n_per_class: int = 200, n_classes: int = 4) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    rows = []
    for c in range(n_classes):
        cls = "BENIGN" if c == 0 else f"CLASS_{c}"
        for _ in range(n_per_class):
            rows.append({"f0": rng.random(), "attack_category": cls})
    return pd.DataFrame(rows)


def test_partition_covers_all_rows():
    df = _toy_df()
    splits = dirichlet_partition(df, num_clients=3, alpha=0.5,
                                 rng=np.random.default_rng(1))
    total = sum(len(s) for s in splits)
    assert total == len(df), "every row must land in exactly one client"
    all_idx = np.concatenate(splits)
    assert len(np.unique(all_idx)) == len(all_idx), "no duplicated indices"


def test_partition_num_clients():
    df = _toy_df()
    splits = dirichlet_partition(df, num_clients=5, alpha=0.3,
                                 rng=np.random.default_rng(2))
    assert len(splits) == 5


def test_partition_is_non_iid_for_small_alpha():
    """With small alpha, each class should be concentrated on one/two clients."""
    df = _toy_df(n_per_class=500, n_classes=4)
    num_clients = 3
    splits = dirichlet_partition(df, num_clients=num_clients, alpha=0.05,
                                 rng=np.random.default_rng(3))

    # For every class, build share-per-client vector. One client must hold
    # a dominant share (>0.5) at alpha=0.05.
    for cls in df["attack_category"].unique():
        shares = np.array([
            (df.iloc[idx]["attack_category"] == cls).sum() for idx in splits
        ], dtype=float)
        shares = shares / shares.sum()
        assert shares.max() > 0.5, (
            f"class {cls} should be dominated by one client at alpha=0.05, got {shares}"
        )


def test_partition_is_deterministic_under_seed():
    df = _toy_df()
    a = dirichlet_partition(df, 3, 0.5, rng=np.random.default_rng(7))
    b = dirichlet_partition(df, 3, 0.5, rng=np.random.default_rng(7))
    for x, y in zip(a, b):
        np.testing.assert_array_equal(x, y)


# ------------- labels ----------------------------------------------------------

@pytest.mark.parametrize("raw,expected", [
    ("BENIGN", BENIGN),
    (" DDoS ", "DDoS"),
    ("DoS Hulk", "DoS"),
    ("FTP-Patator", "BruteForce"),
    ("Web Attack \u2013 XSS", "WebAttack"),
    ("PortScan", "PortScan"),
    ("Bot", "Botnet"),
    ("Infiltration", "Infiltration"),
    ("Heartbleed", "Heartbleed"),
])
def test_normalize_label(raw, expected):
    assert normalize_label(raw) == expected
