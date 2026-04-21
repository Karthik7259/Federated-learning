"""Standalone DP sanity check: train the LSTM-AE on one partition with
Opacus (ε=1.0, δ=1e-5, clip=1.0). Used in Stage 4 to verify that the
privacy engine hooks in cleanly and reports a bounded epsilon.

Usage:
    PYTHONPATH=backend python -m src.model.train_one_dp \\
        --config backend/configs/default.yaml \\
        --partition data/partitions/client_0.parquet \\
        --max-rows 20000 --epochs 2
"""
from __future__ import annotations

import argparse
import logging
import sys

import torch
import yaml
from torch.utils.data import DataLoader

from ..privacy.engine import DPConfig, current_epsilon, make_private
from .autoencoder import AEConfig, LSTMAutoencoder
from .dataset import FlowSequenceDataset, collate_features_only
from .trainer import train_epochs


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Train LSTM-AE with Opacus DP-SGD on one partition.")
    p.add_argument("--config", default="backend/configs/default.yaml")
    p.add_argument("--partition", default="data/partitions/client_0.parquet")
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--max-rows", type=int, default=20_000)
    args = p.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s"
    )

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    torch.manual_seed(int(cfg.get("seed", 42)))

    ae_cfg = AEConfig.from_dict(cfg["model"])
    dp_cfg = DPConfig.from_dict(cfg["privacy"])
    seq_len = int(cfg["data"]["sequence_length"])
    batch_size = int(args.batch_size or cfg["training"]["batch_size"])
    epochs = int(args.epochs or cfg["training"]["local_epochs"])
    lr = float(cfg["training"]["lr"])

    # ---------------- data
    ds = FlowSequenceDataset(
        args.partition,
        seq_len=seq_len,
        benign_only=True,
        max_rows=args.max_rows,
    )
    print(f"[stats] {ds.stats}")
    if len(ds) < batch_size:
        print(f"Not enough sequences ({len(ds)}) for batch_size={batch_size}.", file=sys.stderr)
        return 2

    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=0,
        collate_fn=collate_features_only,
    )

    # ---------------- model + optim + DP wrapping
    model = LSTMAutoencoder(ae_cfg)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    if not dp_cfg.enabled:
        print("[info] DP disabled in config — training without privacy.")
        report = train_epochs(model, loader, epochs=epochs, lr=lr)
        print(f"[train] losses: {[f'{x:.5f}' for x in report.epoch_losses]}")
        return 0

    print(f"[dp] target_eps={dp_cfg.target_epsilon}  delta={dp_cfg.target_delta}  "
          f"clip={dp_cfg.max_grad_norm}")
    priv_model, priv_optim, priv_loader, accountant = make_private(
        model, optimizer, loader, dp_cfg, epochs=epochs,
    )

    # ---------------- train
    device = "cuda" if torch.cuda.is_available() else "cpu"
    priv_model.to(device)
    priv_model.train()
    loss_fn = torch.nn.MSELoss()

    for epoch in range(epochs):
        total, n = 0.0, 0
        for batch in priv_loader:
            x = batch[0] if isinstance(batch, (tuple, list)) else batch
            x = x.to(device)
            priv_optim.zero_grad(set_to_none=True)
            x_hat = priv_model(x)
            loss = loss_fn(x_hat, x)
            loss.backward()
            priv_optim.step()
            total += loss.item() * x.size(0)
            n += x.size(0)
        mean = total / max(n, 1)
        eps = current_epsilon(accountant, dp_cfg.target_delta)
        print(f"[epoch {epoch+1}/{epochs}]  loss={mean:.6f}  n={n}  eps={eps:.3f}")

    # Final privacy spend.
    final_eps = current_epsilon(accountant, dp_cfg.target_delta)
    print(f"\n[dp] spent privacy: epsilon={final_eps:.3f}  delta={dp_cfg.target_delta}")
    if final_eps <= dp_cfg.target_epsilon * 1.05:
        print(f"[ok] within target epsilon ({dp_cfg.target_epsilon})")
    else:
        print(f"[warn] exceeded target epsilon ({dp_cfg.target_epsilon})", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
