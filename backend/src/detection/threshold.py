"""Reconstruction-error thresholding for anomaly detection.

The LSTM autoencoder is trained on BENIGN sequences only (Stage 3). At
inference time, a sequence is flagged anomalous when its per-sample
reconstruction MSE exceeds a threshold learned from benign data.

We pick the threshold as the P-th percentile of benign errors on a
held-out split (default P=99, configurable via
`detection.threshold_percentile`). That gives a ~1% false-positive rate
on benign traffic under i.i.d. assumptions.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np


@dataclass
class ThresholdDetector:
    threshold: float
    percentile: float
    num_benign_samples: int

    # -------------------- fit / apply --------------------
    @classmethod
    def fit(cls, benign_errors: np.ndarray, percentile: float = 99.0) -> "ThresholdDetector":
        if benign_errors.ndim != 1:
            raise ValueError(f"benign_errors must be 1-D, got shape {benign_errors.shape}")
        if len(benign_errors) == 0:
            raise ValueError("Cannot fit threshold on empty benign_errors")
        if not (0.0 < percentile < 100.0):
            raise ValueError(f"percentile must be in (0, 100), got {percentile}")
        thresh = float(np.percentile(benign_errors, percentile))
        return cls(
            threshold=thresh,
            percentile=float(percentile),
            num_benign_samples=int(len(benign_errors)),
        )

    def predict(self, errors: np.ndarray) -> np.ndarray:
        """Return a boolean array: True where `errors > threshold`."""
        return errors > self.threshold

    # -------------------- persistence --------------------
    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps({
            "threshold": self.threshold,
            "percentile": self.percentile,
            "num_benign_samples": self.num_benign_samples,
        }, indent=2))

    @classmethod
    def load(cls, path: str | Path) -> "ThresholdDetector":
        d = json.loads(Path(path).read_text())
        return cls(
            threshold=float(d["threshold"]),
            percentile=float(d["percentile"]),
            num_benign_samples=int(d["num_benign_samples"]),
        )


def false_positive_rate(benign_errors: np.ndarray, threshold: float) -> float:
    """Fraction of benign samples above the threshold (= FPR on benign)."""
    if len(benign_errors) == 0:
        return 0.0
    return float(np.mean(benign_errors > threshold))


def true_positive_rate(attack_errors: np.ndarray, threshold: float) -> float:
    """Fraction of attack samples correctly flagged (recall on attacks)."""
    if len(attack_errors) == 0:
        return 0.0
    return float(np.mean(attack_errors > threshold))
