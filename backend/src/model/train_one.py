"""Standalone sanity-check: train the LSTM autoencoder on a single client
partition. Used in Stage 3 to verify the model converges before we plug
it into Opacus + Flower.

Usage:
    PYTHONPATH=backend python -m src.model.train_one \\
        --config backend/configs/default.yaml \\
        --partition data/partitions/client_0.parquet \\
        --max-rows 50000 --epochs 3
"""
from __future__ import annotations

import argparse
import logging
import sys

import torch
import yaml
from torch.utils.data import DataLoader

from .autoencoder import AEConfig, LSTMAutoencoder
from .dataset import FlowSequenceDataset, collate_features_only
from .trainer import evaluate, train_epochs


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Standalone LSTM-AE sanity check.")
    p.add_argument("--config", default="backend/configs/default.yaml")
    p.add_argument("--partition", default="data/partitions/client_0.parquet")
    p.add_argument("--epochs", type=int, default=None,
                   help="Overrides training.local_epochs for this run.")
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--max-rows", type=int, default=50_000,
                   help="Cap the number of benign flows for a fast sanity run.")
    args = p.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s"
    )

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    seed = int(cfg.get("seed", 42))
    torch.manual_seed(seed)

    ae_cfg = AEConfig.from_dict(cfg["model"])
    seq_len = int(cfg["data"]["sequence_length"])
    batch_size = int(args.batch_size or cfg["training"]["batch_size"])
    epochs = int(args.epochs or cfg["training"]["local_epochs"])
    lr = float(cfg["training"]["lr"])
    optimizer_kind = cfg["training"]["optimizer"]

    ds = FlowSequenceDataset(
        args.partition,
        seq_len=seq_len,
        benign_only=True,
        max_rows=args.max_rows,
    )
    print(f"[stats] {ds.stats}")
    if len(ds) == 0:
        print("Empty dataset — cannot train.", file=sys.stderr)
        return 2

    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=0,
        collate_fn=collate_features_only,
    )

    model = LSTMAutoencoder(ae_cfg)
    print(model)

    report = train_epochs(
        model, loader, epochs=epochs, lr=lr, optimizer_kind=optimizer_kind
    )
    print(f"\n[train] epoch losses: {[f'{x:.5f}' for x in report.epoch_losses]}")
    print(f"[train] wall: {report.wall_seconds:.1f}s  samples/epoch: {report.num_samples}")

    # Sanity: final eval on the same loader (expect ~ same as last epoch loss).
    metrics = evaluate(model, loader)
    print(f"[eval]  mse={metrics['mse']:.6f}  n={int(metrics['num_samples'])}")

    # Expect monotonic decrease (allowing tiny jitter). Don't fail hard, just print.
    losses = report.epoch_losses
    if len(losses) >= 2 and losses[-1] >= losses[0]:
        print("[warn] loss did not decrease over training run", file=sys.stderr)
    else:
        print("[ok] loss decreased — AE is learning")
    return 0


if __name__ == "__main__":
    sys.exit(main())
