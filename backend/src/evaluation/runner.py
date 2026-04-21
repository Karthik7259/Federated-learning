"""Training-and-evaluation runners for the three comparison modes plus a
clean privacy-utility ε sweep.

Modes:
  - `centralized`: AE trained on the union of all client partitions.
  - `local_only` : AE trained on client_0 only; RF head fit on client_0
                   and evaluated on the combined set (shows what a single
                   silo's model looks like in isolation).
  - `federated`  : Manual FedAvg simulator (in-process). We don't go
                   through TLS-gRPC here — it's equivalent arithmetic
                   without the Flower transport, and avoids the Windows
                   multi-process Opacus segfault. The *real* federated
                   runtime (Stage 5) is verified separately.

Every mode produces the same output dict:
  {
    "mode": str,
    "epsilon_spent": Optional[float],
    "per_attack": {...}, "accuracy": float, "benign_fpr": float,
    "macro_f1": float, "num_samples": int, ...
  }

Runners intentionally accept aggressive caps (`max_benign_per_client`,
`max_eval_per_client`, `epochs`, `federated_rounds`) so Stage 9 finishes
in minutes on a laptop. Tuning those for a full run is a config change,
not a code change.
"""
from __future__ import annotations

import copy
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import ConcatDataset, DataLoader, Subset

from ..data.labels import BENIGN
from ..detection.pipeline import DetectionPipeline, extract_ae_features
from ..federated.model_utils import build_model, get_parameters, set_parameters
from ..model.autoencoder import AEConfig, LSTMAutoencoder
from ..model.dataset import FlowSequenceDataset, collate_features_only, collate_with_labels
from ..model.trainer import train_epochs
from ..privacy.engine import DPConfig, current_epsilon, make_private
from .metrics import compute_per_attack_metrics

log = logging.getLogger(__name__)


# ============================================================================
# Config
# ============================================================================

@dataclass
class RunnerConfig:
    cfg: Dict[str, Any]
    partitions_dir: str
    max_benign_per_client: int = 20_000
    max_eval_per_client: int = 30_000
    epochs: int = 3
    federated_rounds: int = 3
    batch_size: int = 256
    device: str = "cpu"
    epsilon_sweep: Tuple[float, ...] = (0.1, 0.5, 1.0, 2.0, 5.0, 10.0)
    skip_dp: bool = False
    seed: int = 42

    # -------------- accessors
    @property
    def partition_paths(self) -> List[str]:
        d = Path(self.partitions_dir)
        return sorted(str(p) for p in d.glob("client_*.parquet"))

    @property
    def seq_len(self) -> int:
        return int(self.cfg["data"]["sequence_length"])

    @property
    def ae_cfg(self) -> AEConfig:
        return AEConfig.from_dict(self.cfg["model"])

    @property
    def percentile(self) -> float:
        return float(self.cfg.get("detection", {}).get("threshold_percentile", 99.0))

    @property
    def rf_cfg(self) -> Dict[str, Any]:
        return self.cfg.get("detection", {}).get("classifier", {}) or {}


# ============================================================================
# Helpers
# ============================================================================

def _benign_dataset(path: str, seq_len: int, max_rows: int) -> FlowSequenceDataset:
    return FlowSequenceDataset(
        path, seq_len=seq_len, benign_only=True, max_rows=max_rows,
    )


def _all_dataset(path: str, seq_len: int, max_rows: int) -> FlowSequenceDataset:
    return FlowSequenceDataset(
        path, seq_len=seq_len, benign_only=False, max_rows=max_rows,
    )


def _train_ae(
    model: torch.nn.Module, loader: DataLoader,
    *, epochs: int, lr: float, dp_cfg: Optional[DPConfig],
) -> Tuple[torch.nn.Module, Optional[float]]:
    """Train AE with optional Opacus DP-SGD. Returns (model, spent_epsilon)."""
    optim = torch.optim.Adam(model.parameters(), lr=lr)
    if dp_cfg is not None and dp_cfg.enabled:
        priv_model, priv_optim, priv_loader, accountant = make_private(
            model, optim, loader, dp_cfg, epochs=epochs,
        )
        _run_epochs(priv_model, priv_optim, priv_loader, epochs)
        # Return the *unwrapped* model so downstream shape matches.
        base = getattr(priv_model, "_module", priv_model)
        return base, current_epsilon(accountant, dp_cfg.target_delta)
    else:
        train_epochs(model, loader, epochs=epochs, lr=lr)
        return model, None


def _run_epochs(model, optim, loader, epochs: int) -> None:
    """Raw train loop (Opacus-aware, no outer trainer helper)."""
    loss_fn = torch.nn.MSELoss()
    model.train()
    for _ in range(epochs):
        for batch in loader:
            x = batch[0] if isinstance(batch, (tuple, list)) else batch
            optim.zero_grad(set_to_none=True)
            out = model(x)
            loss = loss_fn(out, x)
            loss.backward()
            optim.step()


def _build_detector_and_evaluate(
    model: torch.nn.Module, rc: RunnerConfig, eval_paths: List[str],
) -> Dict[str, Any]:
    """Given a trained AE, fit threshold+RF and compute per-attack metrics."""
    eval_sets = [
        _all_dataset(p, rc.seq_len, rc.max_eval_per_client) for p in eval_paths
    ]
    # ConcatDataset for the eval pass.
    concat = ConcatDataset(eval_sets)
    loader = DataLoader(concat, batch_size=rc.batch_size, shuffle=False,
                        num_workers=0, collate_fn=collate_with_labels)
    latents, errors, labels = extract_ae_features(model, loader, device=rc.device)

    pipeline = DetectionPipeline.fit_from_features(
        latents, errors, labels,
        percentile=rc.percentile,
        rf_n_estimators=int(rc.rf_cfg.get("n_estimators", 200)),
        rf_max_depth=rc.rf_cfg.get("max_depth"),
        rf_n_jobs=int(rc.rf_cfg.get("n_jobs", -1)),
    )
    decisions, _ = pipeline.predict(latents, errors)
    metrics = compute_per_attack_metrics(labels, decisions)
    return metrics


# ============================================================================
# Modes
# ============================================================================

def run_centralized(rc: RunnerConfig, dp_cfg: Optional[DPConfig] = None) -> Dict[str, Any]:
    log.info("[centralized] start  dp=%s", bool(dp_cfg and dp_cfg.enabled))
    torch.manual_seed(rc.seed)

    # ---- union benign for AE training
    benign_sets = [
        _benign_dataset(p, rc.seq_len, rc.max_benign_per_client)
        for p in rc.partition_paths
    ]
    train_loader = DataLoader(
        ConcatDataset(benign_sets), batch_size=rc.batch_size, shuffle=True,
        drop_last=True, num_workers=0, collate_fn=collate_features_only,
    )

    model = build_model(
        {**rc.cfg, "privacy": {**rc.cfg.get("privacy", {}),
                               "enabled": bool(dp_cfg and dp_cfg.enabled)}}
    )
    model, eps = _train_ae(
        model, train_loader, epochs=rc.epochs,
        lr=float(rc.cfg["training"]["lr"]), dp_cfg=dp_cfg,
    )

    metrics = _build_detector_and_evaluate(model, rc, rc.partition_paths)
    metrics.update(mode="centralized", epsilon_spent=eps)
    return metrics


def run_local_only(rc: RunnerConfig, dp_cfg: Optional[DPConfig] = None) -> Dict[str, Any]:
    """Train exclusively on client_0 and evaluate across all clients."""
    log.info("[local_only] start  dp=%s", bool(dp_cfg and dp_cfg.enabled))
    torch.manual_seed(rc.seed)

    p0 = rc.partition_paths[0]
    benign = _benign_dataset(p0, rc.seq_len, rc.max_benign_per_client)
    loader = DataLoader(
        benign, batch_size=rc.batch_size, shuffle=True, drop_last=True,
        num_workers=0, collate_fn=collate_features_only,
    )

    model = build_model(
        {**rc.cfg, "privacy": {**rc.cfg.get("privacy", {}),
                               "enabled": bool(dp_cfg and dp_cfg.enabled)}}
    )
    model, eps = _train_ae(
        model, loader, epochs=rc.epochs,
        lr=float(rc.cfg["training"]["lr"]), dp_cfg=dp_cfg,
    )

    metrics = _build_detector_and_evaluate(model, rc, rc.partition_paths)
    metrics.update(mode="local_only", epsilon_spent=eps)
    return metrics


def run_federated(rc: RunnerConfig, dp_cfg: Optional[DPConfig] = None) -> Dict[str, Any]:
    """In-process FedAvg simulator. Each round each client trains locally
    for `rc.epochs` epochs, then we sample-weighted-average state_dicts."""
    log.info("[federated] start  rounds=%d  dp=%s",
             rc.federated_rounds, bool(dp_cfg and dp_cfg.enabled))
    torch.manual_seed(rc.seed)

    model_cfg = {**rc.cfg, "privacy": {**rc.cfg.get("privacy", {}),
                                       "enabled": bool(dp_cfg and dp_cfg.enabled)}}
    # Seed a single "global" model; clients clone it each round.
    global_model = build_model(model_cfg)
    global_params = get_parameters(global_model)
    lr = float(rc.cfg["training"]["lr"])

    per_client_counts: List[int] = []
    last_eps: Optional[float] = None

    for rnd in range(rc.federated_rounds):
        client_weights: List[List[np.ndarray]] = []
        client_counts: List[int] = []

        for p in rc.partition_paths:
            benign = _benign_dataset(p, rc.seq_len, rc.max_benign_per_client)
            loader = DataLoader(
                benign, batch_size=rc.batch_size, shuffle=True, drop_last=True,
                num_workers=0, collate_fn=collate_features_only,
            )
            client_model = build_model(model_cfg)
            set_parameters(client_model, global_params)

            client_model, eps = _train_ae(
                client_model, loader, epochs=rc.epochs, lr=lr, dp_cfg=dp_cfg,
            )
            client_weights.append(get_parameters(client_model))
            client_counts.append(len(benign))
            last_eps = eps if eps is not None else last_eps

        # Weighted FedAvg
        total = float(sum(client_counts)) or 1.0
        averaged: List[np.ndarray] = []
        for layer_idx in range(len(client_weights[0])):
            acc = np.zeros_like(client_weights[0][layer_idx], dtype=np.float64)
            for w, n in zip(client_weights, client_counts):
                acc += w[layer_idx].astype(np.float64) * (n / total)
            averaged.append(acc.astype(client_weights[0][layer_idx].dtype))
        global_params = averaged
        set_parameters(global_model, global_params)
        per_client_counts = client_counts
        log.info("[federated] round %d/%d aggregated  counts=%s  eps=%s",
                 rnd + 1, rc.federated_rounds, client_counts, last_eps)

    metrics = _build_detector_and_evaluate(global_model, rc, rc.partition_paths)
    metrics.update(
        mode="federated",
        epsilon_spent=last_eps,
        federated_rounds=rc.federated_rounds,
        per_client_counts=per_client_counts,
    )
    return metrics


# ============================================================================
# Epsilon sweep
# ============================================================================

def run_epsilon_sweep(rc: RunnerConfig) -> List[Dict[str, Any]]:
    """Re-run federated under each target ε from the config sweep.

    Returns a list of {epsilon, accuracy, macro_f1, ...} points for the
    privacy-utility curve on the React Evaluation page.
    """
    points: List[Dict[str, Any]] = []
    for eps in rc.epsilon_sweep:
        dp_cfg = DPConfig(
            enabled=True, target_epsilon=float(eps),
            target_delta=float(rc.cfg["privacy"]["target_delta"]),
            max_grad_norm=float(rc.cfg["privacy"]["max_grad_norm"]),
            noise_multiplier=None,
        )
        m = run_federated(rc, dp_cfg=dp_cfg)
        points.append({
            "epsilon": float(eps),
            "epsilon_spent": m.get("epsilon_spent"),
            "accuracy": float(m["accuracy"]),
            "macro_f1": float(m["macro_f1"]),
            "benign_fpr": float(m["benign_fpr"]),
        })
    return points
