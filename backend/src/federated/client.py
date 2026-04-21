"""Flower client wrapping DP-SGD training of the LSTM autoencoder.

Per-round lifecycle:

  1. Server sends global parameters   -> set_parameters(model, params)
  2. fit(): attach a fresh Opacus PrivacyEngine, train for local_epochs,
     return (updated_params, num_samples, metrics={loss, epsilon}).
  3. evaluate(): compute reconstruction MSE on a held-out split and
     return (loss, num_samples, metrics={mse}).

The PrivacyEngine is re-created each round; per-round privacy budget is
reported back in `metrics["epsilon"]`.

Usage:
    PYTHONPATH=backend python -m src.federated.client \\
        --id 0 --config backend/configs/default.yaml
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import flwr as fl
import numpy as np
import torch
import yaml
from flwr.common import NDArrays, Scalar
from torch.utils.data import DataLoader, random_split

from ..model.dataset import FlowSequenceDataset, collate_features_only
from ..model.trainer import evaluate as eval_loop
from ..privacy.engine import DPConfig, current_epsilon, make_private
from .model_utils import build_model, get_parameters, set_parameters

log = logging.getLogger(__name__)


class LSTMAEFlowerClient(fl.client.NumPyClient):
    def __init__(self, client_id: int, cfg: dict):
        self.client_id = client_id
        self.cfg = cfg

        torch.manual_seed(int(cfg.get("seed", 42)) + client_id)

        # Partition path resolved from config.
        parts_dir = cfg["data"]["partitions_dir"]
        self.partition_path = os.path.join(parts_dir, f"client_{client_id}.parquet")

        seq_len = int(cfg["data"]["sequence_length"])
        self.seq_len = seq_len
        self.batch_size = int(cfg["training"]["batch_size"])
        self.local_epochs = int(cfg["training"]["local_epochs"])
        self.lr = float(cfg["training"]["lr"])

        # ---- BENIGN-only training dataset + held-out eval split ----
        # Optional cap for smoke tests / low-memory runs (configs/smoke.yaml).
        max_rows = cfg.get("smoke", {}).get("max_rows_per_client")
        ds_train = FlowSequenceDataset(
            self.partition_path, seq_len=seq_len, benign_only=True,
            max_rows=max_rows,
        )
        test_frac = float(cfg["data"].get("test_size", 0.2))
        n_total = len(ds_train)
        if n_total == 0:
            raise RuntimeError(f"client_{client_id}: empty partition at {self.partition_path}")
        n_eval = max(1, int(n_total * test_frac))
        n_train = n_total - n_eval
        gen = torch.Generator().manual_seed(42 + client_id)
        self.train_ds, self.eval_ds = random_split(ds_train, [n_train, n_eval], generator=gen)

        self.dp_cfg = DPConfig.from_dict(cfg["privacy"])
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        # Build model once; parameters are overwritten each round via set_parameters.
        self.model = build_model(cfg)

        log.info(
            "client_%d: partition=%s train=%d eval=%d dp=%s",
            client_id, self.partition_path, n_train, n_eval, self.dp_cfg.enabled,
        )

    # ---------- Flower API --------------------------------------------
    def get_parameters(self, config: Dict[str, Scalar]) -> NDArrays:
        return get_parameters(self.model)

    def _make_train_loader(self) -> DataLoader:
        return DataLoader(
            self.train_ds,
            batch_size=self.batch_size,
            shuffle=True,
            drop_last=True,
            num_workers=0,
            collate_fn=collate_features_only,
        )

    def _make_eval_loader(self) -> DataLoader:
        return DataLoader(
            self.eval_ds,
            batch_size=self.batch_size,
            shuffle=False,
            drop_last=False,
            num_workers=0,
            collate_fn=collate_features_only,
        )

    def fit(
        self, parameters: NDArrays, config: Dict[str, Scalar]
    ) -> Tuple[NDArrays, int, Dict[str, Scalar]]:
        set_parameters(self.model, parameters)
        self.model.to(self.device)
        self.model.train()

        optim = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        loader = self._make_train_loader()

        # Attach Opacus fresh each round (per-round privacy accounting).
        if self.dp_cfg.enabled:
            priv_model, priv_optim, priv_loader, accountant = make_private(
                self.model, optim, loader, self.dp_cfg, epochs=self.local_epochs,
            )
        else:
            priv_model, priv_optim, priv_loader, accountant = (
                self.model, optim, loader, None,
            )

        loss_fn = torch.nn.MSELoss()
        n_seen = 0
        losses: List[float] = []
        for epoch in range(self.local_epochs):
            epoch_loss = 0.0
            epoch_n = 0
            for batch in priv_loader:
                x = batch[0] if isinstance(batch, (tuple, list)) else batch
                x = x.to(self.device)
                priv_optim.zero_grad(set_to_none=True)
                out = priv_model(x)
                loss = loss_fn(out, x)
                loss.backward()
                priv_optim.step()
                epoch_loss += loss.item() * x.size(0)
                epoch_n += x.size(0)
            mean = epoch_loss / max(epoch_n, 1)
            losses.append(mean)
            n_seen = epoch_n
            log.info("client_%d fit: epoch=%d loss=%.6f n=%d",
                     self.client_id, epoch + 1, mean, epoch_n)

        eps = current_epsilon(accountant, self.dp_cfg.target_delta) \
            if self.dp_cfg.enabled else 0.0

        # Return parameters from the *unwrapped* model so the state_dict
        # keys match what every other client / the server produced.
        # GradSampleModule wraps in `_module`; unwrap if present.
        base = getattr(priv_model, "_module", priv_model)
        params = get_parameters(base)
        metrics = {
            "loss": float(losses[-1] if losses else 0.0),
            "epsilon": float(eps),
            "local_epochs": int(self.local_epochs),
            "client_id": int(self.client_id),
        }
        return params, n_seen, metrics

    def evaluate(
        self, parameters: NDArrays, config: Dict[str, Scalar]
    ) -> Tuple[float, int, Dict[str, Scalar]]:
        set_parameters(self.model, parameters)
        loader = self._make_eval_loader()
        metrics = eval_loop(self.model, loader, device=self.device)
        loss = float(metrics["mse"])
        return loss, int(metrics["num_samples"]), {
            "mse": loss,
            "client_id": int(self.client_id),
        }


# ---------- CLI -----------------------------------------------------------------

def _load_ca_cert(cfg: dict) -> bytes | None:
    tls = cfg["server"].get("tls", {}) or {}
    if not tls.get("enabled", True):
        return None
    return Path(tls["ca_cert"]).read_bytes()


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Flower client for LSTM-AE federated IDS.")
    p.add_argument("--id", type=int, required=True, help="Client index (0-based).")
    p.add_argument("--config", default="backend/configs/default.yaml")
    p.add_argument("--server", default=None,
                   help="Override server address (default: from config).")
    args = p.parse_args(argv)

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s %(message)s")
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    host = cfg["server"]["host"]
    port = int(cfg["server"]["port"])
    # Clients dial a routable address; 0.0.0.0 is only a bind address.
    if host in ("0.0.0.0", "::"):
        host = "localhost"
    address = args.server or f"{host}:{port}"
    root_certs = _load_ca_cert(cfg)

    client = LSTMAEFlowerClient(client_id=args.id, cfg=cfg)
    log.info("client_%d connecting to %s (tls=%s)", args.id, address, bool(root_certs))
    fl.client.start_numpy_client(
        server_address=address,
        client=client,
        root_certificates=root_certs,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
