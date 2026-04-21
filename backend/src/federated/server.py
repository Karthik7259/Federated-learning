"""Flower server with FedAvg over TLS-gRPC.

- Strategy: `fl.server.strategy.FedAvg`
- Rounds: `federated.rounds` from YAML (default 50)
- All clients required each round (fraction_fit = fraction_evaluate = 1.0
  and min_fit/min_evaluate = num_clients) per project constraints.
- Initial parameters come from a locally-instantiated model so every
  client starts from the same weights.

Usage:
    PYTHONPATH=backend python -m src.federated.server \\
        --config backend/configs/default.yaml
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path
from typing import List, Optional, Tuple

import flwr as fl
import yaml
from flwr.common import Metrics, Parameters, Scalar, ndarrays_to_parameters

from .model_utils import build_model, get_parameters

log = logging.getLogger(__name__)


# ---------- aggregation helpers -----------------------------------------------

def _weighted_average(metrics: List[Tuple[int, Metrics]]) -> Metrics:
    """Sample-count weighted average of client-side metrics for a round."""
    if not metrics:
        return {}
    total = sum(num for num, _ in metrics)
    if total == 0:
        return {}
    agg: dict[str, float] = {}
    # Collect all keys present in any client's metrics.
    keys = {k for _, m in metrics for k in m.keys()}
    for k in keys:
        vals = [(num, float(m[k])) for num, m in metrics if k in m]
        agg_total = sum(num for num, _ in vals)
        if agg_total == 0:
            continue
        agg[k] = sum(num * v for num, v in vals) / agg_total
    return agg


# ---------- round-level logging hook -------------------------------------------

class RoundLogger(fl.server.strategy.FedAvg):
    """FedAvg + per-round JSONL logging so the Flask API can tail it."""

    def __init__(self, *args, log_path: Optional[str] = None, **kwargs):
        super().__init__(*args, **kwargs)
        self._log_path = log_path
        if log_path:
            Path(log_path).parent.mkdir(parents=True, exist_ok=True)

    def _emit(self, record: dict) -> None:
        if not self._log_path:
            return
        with open(self._log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")

    def aggregate_fit(self, server_round, results, failures):
        aggregated, metrics = super().aggregate_fit(server_round, results, failures)
        per_client = []
        for client_proxy, fit_res in results:
            per_client.append({
                "client": client_proxy.cid,
                "num_examples": fit_res.num_examples,
                "metrics": {k: float(v) for k, v in (fit_res.metrics or {}).items()},
            })
        self._emit({
            "phase": "fit",
            "round": server_round,
            "aggregated_metrics": metrics,
            "clients": per_client,
        })
        return aggregated, metrics

    def aggregate_evaluate(self, server_round, results, failures):
        loss, metrics = super().aggregate_evaluate(server_round, results, failures)
        per_client = []
        for client_proxy, eval_res in results:
            per_client.append({
                "client": client_proxy.cid,
                "num_examples": eval_res.num_examples,
                "loss": float(eval_res.loss),
                "metrics": {k: float(v) for k, v in (eval_res.metrics or {}).items()},
            })
        self._emit({
            "phase": "evaluate",
            "round": server_round,
            "aggregated_loss": float(loss) if loss is not None else None,
            "aggregated_metrics": metrics,
            "clients": per_client,
        })
        return loss, metrics


# ---------- entrypoint ---------------------------------------------------------

def build_strategy(cfg: dict) -> Tuple[RoundLogger, Parameters]:
    n = int(cfg["federated"]["min_available_clients"])
    frac_fit = float(cfg["federated"]["fraction_fit"])
    frac_eval = float(cfg["federated"]["fraction_evaluate"])

    # Initial parameters: server instantiates one model so every client
    # starts from identical weights.
    model = build_model(cfg)
    initial = ndarrays_to_parameters(get_parameters(model))

    log_path = cfg.get("federated", {}).get("log_path", "backend/logs/rounds.jsonl")

    strat = RoundLogger(
        fraction_fit=frac_fit,
        fraction_evaluate=frac_eval,
        min_fit_clients=int(cfg["federated"]["min_fit_clients"]),
        min_evaluate_clients=n,
        min_available_clients=n,
        initial_parameters=initial,
        fit_metrics_aggregation_fn=_weighted_average,
        evaluate_metrics_aggregation_fn=_weighted_average,
        log_path=log_path,
    )
    return strat, initial


def _load_certificates(cfg: dict):
    tls = cfg["server"].get("tls", {}) or {}
    if not tls.get("enabled", True):
        return None
    ca = Path(tls["ca_cert"]).read_bytes()
    cert = Path(tls["server_cert"]).read_bytes()
    key = Path(tls["server_key"]).read_bytes()
    return (ca, cert, key)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Flower FedAvg server with TLS.")
    p.add_argument("--config", default="backend/configs/default.yaml")
    args = p.parse_args(argv)

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s %(message)s")
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    strategy, _ = build_strategy(cfg)

    host = cfg["server"]["host"]
    port = int(cfg["server"]["port"])
    address = f"{host}:{port}"
    certificates = _load_certificates(cfg)
    rounds = int(cfg["federated"]["rounds"])

    log.info(
        "Starting Flower server on %s (tls=%s) for %d rounds",
        address, bool(certificates), rounds,
    )
    fl.server.start_server(
        server_address=address,
        config=fl.server.ServerConfig(num_rounds=rounds),
        strategy=strategy,
        certificates=certificates,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
