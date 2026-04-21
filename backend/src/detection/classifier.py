"""Random Forest classifier head for attack-type categorization.

After the autoencoder flags a sequence as anomalous (Stage 6 threshold),
the RF decides *which* attack category it is: DDoS, BruteForce, PortScan,
Botnet, WebAttack, Infiltration, DoS, or Heartbleed.

Features the RF sees per sequence:
    [ z_0 ... z_{latent-1},    # 32-dim AE latent
      recon_error ]             # 1-dim per-sample MSE
-> concat = (latent_dim + 1) dims.

This keeps the head lightweight and uses features the AE already produces.
"""
from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import numpy as np
from sklearn.ensemble import RandomForestClassifier


@dataclass
class AttackClassifier:
    """RF wrapper that owns the label encoder and persists with the model."""

    rf: RandomForestClassifier
    classes_: List[str]

    # -------------------- fit --------------------
    @classmethod
    def fit(
        cls,
        features: np.ndarray,
        labels: np.ndarray,
        *,
        n_estimators: int = 200,
        max_depth: Optional[int] = None,
        n_jobs: int = -1,
        random_state: int = 42,
    ) -> "AttackClassifier":
        if features.ndim != 2:
            raise ValueError(f"features must be 2-D, got {features.shape}")
        if len(features) != len(labels):
            raise ValueError("features and labels must have the same length")
        labels = np.asarray(labels)
        classes = sorted(set(labels.tolist()))
        if len(classes) < 2:
            raise ValueError(
                f"Need >= 2 distinct classes to train RF head, got {classes}"
            )
        rf = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            n_jobs=n_jobs,
            random_state=random_state,
            class_weight="balanced",
        )
        rf.fit(features, labels)
        return cls(rf=rf, classes_=list(rf.classes_))

    # -------------------- predict --------------------
    def predict(self, features: np.ndarray) -> np.ndarray:
        return self.rf.predict(features)

    def predict_with_confidence(self, features: np.ndarray):
        """Returns (labels, max_probability) — the dashboard uses the probability
        as the 'confidence' field on alerts."""
        probas = self.rf.predict_proba(features)
        idx = probas.argmax(axis=1)
        labels = self.rf.classes_[idx]
        conf = probas[np.arange(len(idx)), idx]
        return labels, conf

    # -------------------- persistence --------------------
    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({"rf": self.rf, "classes_": self.classes_}, f)

    @classmethod
    def load(cls, path: str | Path) -> "AttackClassifier":
        with open(path, "rb") as f:
            d = pickle.load(f)
        return cls(rf=d["rf"], classes_=d["classes_"])


# ------------------ feature assembly ------------------------------------------

def build_head_features(latents: np.ndarray, errors: np.ndarray) -> np.ndarray:
    """Assemble the (N, latent_dim + 1) feature matrix the RF consumes.

    `latents` : (N, latent_dim)
    `errors`  : (N,) per-sample reconstruction MSE
    """
    if latents.ndim != 2:
        raise ValueError(f"latents must be 2-D, got {latents.shape}")
    if errors.ndim != 1 or len(errors) != len(latents):
        raise ValueError("errors must be 1-D with len == len(latents)")
    return np.concatenate([latents, errors.reshape(-1, 1)], axis=1).astype(np.float32)
