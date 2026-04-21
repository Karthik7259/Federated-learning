"""PyTorch datasets for CICIDS-2017 flow sequences.

Each client's parquet file holds row-per-flow tabular data. The LSTM
autoencoder consumes *windows* of `seq_len` consecutive flows, so we
lift the rows into overlapping sequences.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from torch.utils.data import Dataset

from ..data.labels import BENIGN


# ---------- helpers ------------------------------------------------------------

def _load_partition(
    path: str,
    feature_columns: Optional[List[str]] = None,
    max_rows: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Read a client parquet. Returns (features[N,F], categories[N], feat_cols).

    When `max_rows` is set, only the first `max_rows` rows are decoded from
    the file — the rest of the parquet is never materialized. This keeps
    smoke / low-memory runs from OOMing on large partitions.
    """
    if max_rows is None:
        df = pd.read_parquet(path)
    else:
        pf = pq.ParquetFile(path)
        remaining = int(max_rows)
        batches = []
        batch_size = max(1, min(65536, remaining))
        for batch in pf.iter_batches(batch_size=batch_size):
            if remaining <= 0:
                break
            if batch.num_rows > remaining:
                batch = batch.slice(0, remaining)
            batches.append(batch)
            remaining -= batch.num_rows
        if batches:
            table = pa.Table.from_batches(batches, schema=pf.schema_arrow)
        else:
            table = pf.schema_arrow.empty_table()
        df = table.to_pandas()

    if feature_columns is None:
        feature_columns = [c for c in df.columns if c not in ("label", "attack_category")]
    X = df[feature_columns].to_numpy(dtype=np.float32, copy=False)
    y = df["attack_category"].to_numpy()
    return X, y, feature_columns


def make_sequences(X: np.ndarray, seq_len: int, stride: int = 1) -> np.ndarray:
    """Slide a window of length `seq_len` over row axis.

    Returns (num_windows, seq_len, num_features). Uses stride tricks to
    avoid copying until the consumer batches out of the dataset.
    """
    n, f = X.shape
    if n < seq_len:
        return np.empty((0, seq_len, f), dtype=X.dtype)
    num = (n - seq_len) // stride + 1
    # As-strided for zero-copy windows.
    stride_bytes = X.strides
    windows = np.lib.stride_tricks.as_strided(
        X,
        shape=(num, seq_len, f),
        strides=(stride_bytes[0] * stride, stride_bytes[0], stride_bytes[1]),
        writeable=False,
    )
    return windows


# ---------- datasets -----------------------------------------------------------

@dataclass
class PartitionStats:
    path: str
    num_rows: int
    num_features: int
    num_sequences: int
    num_benign_sequences: int


class FlowSequenceDataset(Dataset):
    """Sequences of consecutive flows. Supports filtering to BENIGN-only
    (for autoencoder training) or keeping all classes (for evaluation)."""

    def __init__(
        self,
        partition_path: str,
        seq_len: int = 10,
        stride: int = 1,
        benign_only: bool = True,
        feature_columns: Optional[List[str]] = None,
        max_rows: Optional[int] = None,
    ):
        X, y, self.feature_columns = _load_partition(
            partition_path, feature_columns, max_rows=max_rows
        )

        if benign_only:
            mask = (y == BENIGN)
            X = X[mask]
            y = y[mask]

        self._X = X
        self._y = y
        self.seq_len = seq_len
        self.stride = stride
        self._windows = make_sequences(X, seq_len=seq_len, stride=stride)
        # The label associated with a window is the label of its LAST flow.
        if len(self._windows) == 0:
            self._labels = np.empty((0,), dtype=object)
        else:
            last_idx = np.arange(len(self._windows)) * stride + (seq_len - 1)
            self._labels = y[last_idx]

        self.stats = PartitionStats(
            path=partition_path,
            num_rows=int(len(X)),
            num_features=int(X.shape[1]) if X.size else 0,
            num_sequences=int(len(self._windows)),
            num_benign_sequences=int(np.sum(self._labels == BENIGN)) if len(self._labels) else 0,
        )

    # ------------------------------------------------------------------
    def __len__(self) -> int:
        return len(self._windows)

    def __getitem__(self, idx: int):
        x = torch.from_numpy(np.ascontiguousarray(self._windows[idx]))  # (T, F)
        label = self._labels[idx]
        return x, label

    # ------------------------------------------------------------------
    @property
    def labels(self) -> np.ndarray:
        return self._labels

    @property
    def windows(self) -> np.ndarray:
        return self._windows


def collate_features_only(batch):
    """DataLoader collate that drops labels; useful for AE training."""
    xs = torch.stack([b[0] for b in batch], dim=0)
    return xs


def collate_with_labels(batch):
    xs = torch.stack([b[0] for b in batch], dim=0)
    labels = np.array([b[1] for b in batch])
    return xs, labels
