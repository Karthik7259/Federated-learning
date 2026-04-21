"""CLI: train the full detection pipeline (AE -> threshold -> RF head)
on one client partition. This is the Stage 6 sanity check and also the
real pipeline that the federated evaluation path will invoke once
training completes.

Workflow:
  1. Train / load the LSTM autoencoder on BENIGN sequences from the partition.
  2. Run all sequences (benign + attack) through the AE to get
     (latents, reconstruction_errors, attack_category_labels).
  3. Fit the threshold on benign errors (P=99 by default).
  4. Fit the Random Forest on attack-labeled samples.
  5. Evaluate on the same split and print benign FPR, attack TPR,
     and per-category accuracy.

Usage:
    PYTHONPATH=backend python -m src.detection.train_detector \\
        --config backend/configs/default.yaml \\
        --partition data/partitions/client_0.parquet \\
        --max-benign 80000 --ae-epochs 2
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, Subset

from ..model.autoencoder import AEConfig, LSTMAutoencoder
from ..model.dataset import FlowSequenceDataset, collate_features_only, collate_with_labels
from ..model.trainer import train_epochs
from .pipeline import DetectionPipeline, extract_ae_features


def _cap(ds: FlowSequenceDataset, max_n: int | None) -> FlowSequenceDataset | Subset:
    if max_n is None or len(ds) <= max_n:
        return ds
    return Subset(ds, list(range(max_n)))


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Stage 6: train threshold + RF detector.")
    p.add_argument("--config", default="backend/configs/default.yaml")
    p.add_argument("--partition", default="data/partitions/client_0.parquet")
    p.add_argument("--ae-epochs", type=int, default=None,
                   help="Epochs of pre-training the AE on benign. Defaults to config training.local_epochs.")
    p.add_argument("--max-benign", type=int, default=80_000,
                   help="Cap benign sequences for the AE training set.")
    p.add_argument("--max-eval", type=int, default=120_000,
                   help="Cap the all-labels set used for threshold+RF fitting & evaluation.")
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--out-dir", default="backend/src/detection/artifacts")
    p.add_argument("--percentile", type=float, default=None,
                   help="Override detection.threshold_percentile.")
    args = p.parse_args(argv)

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s %(message)s")
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    torch.manual_seed(int(cfg.get("seed", 42)))

    ae_cfg = AEConfig.from_dict(cfg["model"])
    seq_len = int(cfg["data"]["sequence_length"])
    batch_size = int(args.batch_size or cfg["training"]["batch_size"])
    ae_epochs = int(args.ae_epochs or cfg["training"]["local_epochs"])
    lr = float(cfg["training"]["lr"])

    det_cfg = cfg.get("detection", {})
    percentile = float(args.percentile or det_cfg.get("threshold_percentile", 99.0))
    rf_cfg = det_cfg.get("classifier", {}) or {}
    rf_n_estimators = int(rf_cfg.get("n_estimators", 200))
    rf_max_depth = rf_cfg.get("max_depth")
    rf_n_jobs = int(rf_cfg.get("n_jobs", -1))

    # ---------------- 1. Train AE on benign (optional)
    benign_ds = FlowSequenceDataset(args.partition, seq_len=seq_len, benign_only=True)
    benign_ds_capped = _cap(benign_ds, args.max_benign)
    print(f"[stats] benign sequences (capped): {len(benign_ds_capped)}")

    model = LSTMAutoencoder(ae_cfg)
    benign_loader = DataLoader(
        benign_ds_capped, batch_size=batch_size, shuffle=True,
        drop_last=True, num_workers=0, collate_fn=collate_features_only,
    )
    report = train_epochs(model, benign_loader, epochs=ae_epochs, lr=lr)
    print(f"[ae]   epoch losses: {[f'{x:.5f}' for x in report.epoch_losses]}")

    # ---------------- 2. Extract features over benign+attack
    all_ds = FlowSequenceDataset(args.partition, seq_len=seq_len, benign_only=False)
    all_ds_capped = _cap(all_ds, args.max_eval)
    all_loader = DataLoader(
        all_ds_capped, batch_size=batch_size, shuffle=False,
        num_workers=0, collate_fn=collate_with_labels,
    )
    latents, errors, labels = extract_ae_features(model, all_loader)
    print(f"[feat] latents={latents.shape}  errors={errors.shape}  "
          f"labels={len(labels)}  classes={sorted(set(labels))}")

    # ---------------- 3+4. Fit threshold + RF
    pipeline = DetectionPipeline.fit_from_features(
        latents, errors, labels,
        percentile=percentile,
        rf_n_estimators=rf_n_estimators,
        rf_max_depth=rf_max_depth,
        rf_n_jobs=rf_n_jobs,
    )

    # ---------------- 5. Evaluate
    metrics = pipeline.evaluate(latents, errors, labels)
    print("\n=== detector metrics ===")
    for k, v in metrics.items():
        print(f"  {k}: {v}")

    # ---------------- 6. Persist
    pipeline.save(args.out_dir)
    print(f"\n[saved] threshold + RF -> {args.out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
