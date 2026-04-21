"""Non-IID client partitioning via Dirichlet(alpha).

For each class c, we draw a probability vector p_c ~ Dir(alpha) over the N
clients, then split c's rows across clients in those proportions. This is
the standard FedAvg non-IID simulation used in McMahan et al. follow-ups.

- Small alpha (e.g. 0.1) -> very skewed per-client class distribution.
- Large alpha (e.g. 100) -> near-IID.
Default in this project: alpha=0.5 (moderate non-IID).

CLI:
    python -m src.data.partition --config backend/configs/default.yaml
"""
from __future__ import annotations

import argparse
import logging
import os
import pickle
import sys
from typing import Dict, List

import numpy as np
import pandas as pd
import yaml

from .loader import load_cicids2017, print_download_instructions
from .scaler import fit_minmax

log = logging.getLogger(__name__)


# ------------- partitioning ----------------------------------------------------

def dirichlet_partition(
    df: pd.DataFrame,
    num_clients: int,
    alpha: float,
    class_column: str = "attack_category",
    rng: np.random.Generator | None = None,
) -> List[np.ndarray]:
    """Return a list of N arrays of row indices — one per client.

    Each class's rows are split across clients in proportions drawn from
    Dir(alpha). Rows within a client are shuffled.
    """
    rng = rng or np.random.default_rng(42)
    classes = df[class_column].unique()

    client_indices: List[List[int]] = [[] for _ in range(num_clients)]

    for cls in classes:
        cls_idx = df.index[df[class_column] == cls].to_numpy().copy()
        rng.shuffle(cls_idx)
        if len(cls_idx) == 0:
            continue

        # Proportions across clients for this class.
        proportions = rng.dirichlet([alpha] * num_clients)
        # Turn proportions into cut points.
        cuts = (np.cumsum(proportions) * len(cls_idx)).astype(int)[:-1]
        splits = np.split(cls_idx, cuts)
        for i, chunk in enumerate(splits):
            client_indices[i].extend(chunk.tolist())

    # Shuffle within each client and return as ndarrays.
    out: List[np.ndarray] = []
    for i in range(num_clients):
        arr = np.array(client_indices[i], dtype=np.int64)
        rng.shuffle(arr)
        out.append(arr)
    return out


# ------------- persistence -----------------------------------------------------

def write_partitions(
    df: pd.DataFrame,
    feature_cols: List[str],
    client_indices: List[np.ndarray],
    out_dir: str,
) -> Dict[str, Dict]:
    """Write per-client parquet files and return a manifest dict."""
    os.makedirs(out_dir, exist_ok=True)
    manifest: Dict[str, Dict] = {}
    keep_cols = feature_cols + ["label", "attack_category"]

    for i, idx in enumerate(client_indices):
        client_df = df.iloc[idx][keep_cols].reset_index(drop=True)
        path = os.path.join(out_dir, f"client_{i}.parquet")
        client_df.to_parquet(path, index=False)

        class_counts = client_df["attack_category"].value_counts().to_dict()
        manifest[f"client_{i}"] = {
            "path": path,
            "num_rows": int(len(client_df)),
            "class_counts": {str(k): int(v) for k, v in class_counts.items()},
        }
        log.info(
            "client_%d -> %s  rows=%d  classes=%s",
            i, path, len(client_df), class_counts,
        )
    return manifest


def save_scaler(scaler, out_dir: str) -> str:
    path = os.path.join(out_dir, "scaler.pkl")
    with open(path, "wb") as f:
        pickle.dump(scaler, f)
    return path


# ------------- CLI -------------------------------------------------------------

def _load_config(path: str) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Partition CICIDS-2017 across federated clients.")
    parser.add_argument("--config", default="backend/configs/default.yaml")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    cfg = _load_config(args.config)

    seed         = int(cfg.get("seed", 42))
    raw_dir      = cfg["data"]["raw_dir"]
    out_dir      = cfg["data"]["partitions_dir"]
    num_clients  = int(cfg["data"]["num_clients"])
    alpha        = float(cfg["data"]["dirichlet_alpha"])
    num_features = int(cfg["data"]["num_features"])

    # Load + clean.
    try:
        result = load_cicids2017(raw_dir=raw_dir, num_features=num_features)
    except FileNotFoundError:
        print_download_instructions(raw_dir)
        return 2

    # Scale.
    scaled = fit_minmax(result.df, result.feature_columns)

    # Partition.
    rng = np.random.default_rng(seed)
    indices = dirichlet_partition(
        scaled.df,
        num_clients=num_clients,
        alpha=alpha,
        rng=rng,
    )

    # Persist.
    manifest = write_partitions(
        scaled.df, scaled.feature_columns, indices, out_dir
    )
    scaler_path = save_scaler(scaled.scaler, out_dir)
    log.info("Saved scaler -> %s", scaler_path)

    # Manifest summary.
    manifest_path = os.path.join(out_dir, "manifest.yaml")
    with open(manifest_path, "w") as f:
        yaml.safe_dump(
            {
                "num_clients": num_clients,
                "dirichlet_alpha": alpha,
                "feature_columns": scaled.feature_columns,
                "clients": manifest,
            },
            f,
            sort_keys=False,
        )
    log.info("Wrote manifest -> %s", manifest_path)

    print("\n=== Partition summary ===")
    for k, v in manifest.items():
        print(f"{k}: {v['num_rows']:>8d} rows  | classes: {v['class_counts']}")
    print(f"\nArtifacts in: {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
