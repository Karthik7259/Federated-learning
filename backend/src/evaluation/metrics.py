"""Per-attack-category metrics used by the evaluation pipeline + dashboard.

Computes F1 / precision / recall / FPR per attack category, plus overall
accuracy. Expects `y_true` and `y_pred` to be coarse category strings
(BENIGN, DDoS, DoS, PortScan, ...).

We define per-attack metrics in a one-vs-rest style for *each non-BENIGN
class*, and the global FPR on benign traffic.
"""
from __future__ import annotations

from typing import Any, Dict, Iterable, List, Tuple

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix

from ..data.labels import BENIGN


def _per_class_prf_fpr(
    y_true: np.ndarray, y_pred: np.ndarray, cls: str,
) -> Dict[str, float]:
    """Treat `cls` as the positive class, everything else as negative."""
    pos_true = (y_true == cls)
    pos_pred = (y_pred == cls)

    tp = int(np.sum(pos_true & pos_pred))
    fp = int(np.sum(~pos_true & pos_pred))
    fn = int(np.sum(pos_true & ~pos_pred))
    tn = int(np.sum(~pos_true & ~pos_pred))

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall    = tp / (tp + fn) if (tp + fn) else 0.0
    f1        = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    fpr       = fp / (fp + tn) if (fp + tn) else 0.0

    return {
        "f1": float(f1),
        "precision": float(precision),
        "recall": float(recall),
        "fpr": float(fpr),
        "support": int(pos_true.sum()),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }


def compute_per_attack_metrics(
    y_true: Iterable[str], y_pred: Iterable[str],
    *,
    attack_categories: List[str] | None = None,
) -> Dict[str, Any]:
    """Returns a dict of per-category metrics + aggregates.

    {
      "per_attack": {
          "DDoS":     {"f1": ..., "precision": ..., "recall": ..., "fpr": ...},
          "PortScan": {...},
          ...
      },
      "accuracy": ...,
      "benign_fpr": ...,
      "macro_f1": ...,
      "num_samples": ...,
      "num_benign": ...,
      "num_attack": ...,
    }
    """
    y_true = np.asarray(list(y_true))
    y_pred = np.asarray(list(y_pred))
    assert len(y_true) == len(y_pred), "y_true and y_pred must align"

    # Default: every non-benign label present in ground truth.
    if attack_categories is None:
        attack_categories = sorted(set(y_true.tolist()) - {BENIGN})

    per_attack: Dict[str, Dict[str, float]] = {}
    f1s: List[float] = []
    for cls in attack_categories:
        m = _per_class_prf_fpr(y_true, y_pred, cls)
        per_attack[cls] = m
        if m["support"] > 0:
            f1s.append(m["f1"])

    benign_mask = (y_true == BENIGN)
    if np.any(benign_mask):
        benign_fpr = float(np.mean(y_pred[benign_mask] != BENIGN))
    else:
        benign_fpr = 0.0

    return {
        "per_attack": per_attack,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "benign_fpr": benign_fpr,
        "macro_f1": float(np.mean(f1s)) if f1s else 0.0,
        "num_samples": int(len(y_true)),
        "num_benign": int(benign_mask.sum()),
        "num_attack": int((~benign_mask).sum()),
    }


def flatten_for_table(
    metrics_by_mode: Dict[str, Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Pivot `{mode: {per_attack: {attack: {f1, p, r, fpr}}}}` into the row
    shape the React MetricsTable expects.
    """
    all_attacks: set[str] = set()
    for m in metrics_by_mode.values():
        all_attacks.update(m.get("per_attack", {}).keys())

    rows: List[Dict[str, Any]] = []
    for attack in sorted(all_attacks):
        row: Dict[str, Any] = {"attack": attack}
        for mode, payload in metrics_by_mode.items():
            attack_m = payload.get("per_attack", {}).get(attack)
            if attack_m:
                row[mode] = {
                    "f1": attack_m["f1"],
                    "precision": attack_m["precision"],
                    "recall": attack_m["recall"],
                    "fpr": attack_m["fpr"],
                }
        rows.append(row)
    return rows
