"""End-to-end detection pipeline: AE -> threshold -> RF classifier.

Inference path for one sequence:

    x -> encode -> z
    x -> decode -> x_hat
    e = MSE(x, x_hat)
    if e <= threshold:  decision = "BENIGN"
    else:               decision = rf.predict([z ++ e])    # attack category

Also provides a `fit_from_partition` helper that, given a trained AE and a
labeled parquet partition, fits the threshold on benign errors and the RF
on the attack portion.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from ..data.labels import BENIGN
from ..model.dataset import FlowSequenceDataset, collate_with_labels
from .classifier import AttackClassifier, build_head_features
from .threshold import ThresholdDetector, false_positive_rate, true_positive_rate

log = logging.getLogger(__name__)


# ---------- AE feature extraction ---------------------------------------------

@torch.no_grad()
def extract_ae_features(
    model: nn.Module,
    loader: DataLoader,
    *,
    device: Optional[str] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run the AE over `loader` and return (latents, errors, labels).

    The loader is expected to yield (sequences, labels) tuples via
    `collate_with_labels`.
    """
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    # Unwrap GradSampleModule if needed so `encode` is reachable.
    base = getattr(model, "_module", model)
    base.to(device)
    base.eval()

    latents: List[np.ndarray] = []
    errors: List[np.ndarray] = []
    labels: List[np.ndarray] = []
    for batch in loader:
        if isinstance(batch, (tuple, list)) and len(batch) == 2:
            x, y = batch
        else:
            x, y = batch, None
        x = x.to(device, non_blocking=True)
        z = base.encode(x)
        x_hat = base.decode(z, seq_len=x.size(1))
        e = ((x - x_hat) ** 2).mean(dim=(1, 2))

        latents.append(z.detach().cpu().numpy())
        errors.append(e.detach().cpu().numpy())
        if y is not None:
            labels.append(np.asarray(y))

    lat = np.concatenate(latents) if latents else np.zeros((0, 0), dtype=np.float32)
    err = np.concatenate(errors) if errors else np.zeros((0,), dtype=np.float32)
    lab = np.concatenate(labels) if labels else np.zeros((0,), dtype=object)
    return lat, err, lab


# ---------- pipeline ----------------------------------------------------------

@dataclass
class DetectionPipeline:
    """Combines a trained AE, a benign-percentile threshold, and an RF head."""

    threshold: ThresholdDetector
    classifier: AttackClassifier

    # ----------------------- fit -----------------------
    @classmethod
    def fit_from_features(
        cls,
        latents: np.ndarray,
        errors: np.ndarray,
        labels: np.ndarray,
        *,
        percentile: float = 99.0,
        rf_n_estimators: int = 200,
        rf_max_depth: Optional[int] = None,
        rf_n_jobs: int = -1,
        random_state: int = 42,
    ) -> "DetectionPipeline":
        benign_mask = (labels == BENIGN)
        attack_mask = ~benign_mask

        benign_errors = errors[benign_mask]
        if len(benign_errors) == 0:
            raise ValueError("No BENIGN samples found — cannot fit threshold.")
        threshold = ThresholdDetector.fit(benign_errors, percentile=percentile)

        # Fit RF only on attack-labeled sequences so it learns to discriminate
        # *between* attack categories, not attack-vs-benign (the AE does that).
        attack_feats = build_head_features(latents[attack_mask], errors[attack_mask])
        attack_labels = labels[attack_mask]
        if len(attack_feats) == 0:
            raise ValueError("No attack samples found — cannot fit RF classifier.")
        rf = AttackClassifier.fit(
            attack_feats, attack_labels,
            n_estimators=rf_n_estimators, max_depth=rf_max_depth,
            n_jobs=rf_n_jobs, random_state=random_state,
        )

        log.info(
            "fit_from_features: threshold=%.6f (p=%.2f)  classes=%s  "
            "benign_n=%d  attack_n=%d",
            threshold.threshold, threshold.percentile,
            rf.classes_, len(benign_errors), len(attack_feats),
        )
        return cls(threshold=threshold, classifier=rf)

    # ----------------------- inference -----------------------
    def predict(
        self, latents: np.ndarray, errors: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Run the full pipeline.

        Returns (decisions, confidences), both length N.
        `decisions[i]` is "BENIGN" or one of the RF's attack classes.
        `confidences[i]` is the RF's max-class probability for flagged
        samples, and 1.0 for BENIGN decisions.
        """
        flagged = self.threshold.predict(errors)
        decisions = np.full(len(errors), BENIGN, dtype=object)
        confidences = np.ones(len(errors), dtype=np.float32)

        if np.any(flagged):
            feats = build_head_features(latents[flagged], errors[flagged])
            cats, conf = self.classifier.predict_with_confidence(feats)
            decisions[flagged] = cats
            confidences[flagged] = conf

        return decisions, confidences

    # ----------------------- metrics -----------------------
    def evaluate(
        self, latents: np.ndarray, errors: np.ndarray, labels: np.ndarray,
    ) -> dict:
        benign_mask = (labels == BENIGN)
        attack_mask = ~benign_mask

        fpr = false_positive_rate(errors[benign_mask], self.threshold.threshold)
        tpr = true_positive_rate(errors[attack_mask], self.threshold.threshold)

        # Attack-category accuracy on *correctly-flagged* attack samples.
        decisions, _ = self.predict(latents, errors)
        if np.any(attack_mask):
            attack_decisions = decisions[attack_mask]
            attack_labels_ = labels[attack_mask]
            overall_cat_acc = float(np.mean(attack_decisions == attack_labels_))

            # Of attacks that cleared the threshold, how many did the RF
            # categorize correctly? This isolates the classifier head's own
            # quality from the AE's detection sensitivity.
            flagged_attacks = self.threshold.predict(errors[attack_mask])
            if np.any(flagged_attacks):
                rf_only_acc = float(np.mean(
                    attack_decisions[flagged_attacks] == attack_labels_[flagged_attacks]
                ))
            else:
                rf_only_acc = 0.0
        else:
            overall_cat_acc = 0.0
            rf_only_acc = 0.0

        return {
            "threshold": self.threshold.threshold,
            "threshold_percentile": self.threshold.percentile,
            "benign_fpr": fpr,
            "attack_tpr": tpr,
            "attack_category_accuracy": overall_cat_acc,       # end-to-end
            "rf_accuracy_on_flagged_attacks": rf_only_acc,     # RF head only
            "num_benign": int(benign_mask.sum()),
            "num_attack": int(attack_mask.sum()),
            "rf_classes": list(self.classifier.classes_),
        }

    # ----------------------- persistence -----------------------
    def save(self, out_dir: str | Path) -> None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        self.threshold.save(out / "threshold.json")
        self.classifier.save(out / "rf_classifier.pkl")

    @classmethod
    def load(cls, in_dir: str | Path) -> "DetectionPipeline":
        d = Path(in_dir)
        return cls(
            threshold=ThresholdDetector.load(d / "threshold.json"),
            classifier=AttackClassifier.load(d / "rf_classifier.pkl"),
        )
