"""CICIDS-2017 CSV loader and cleaner.

Responsibilities:
- Find the 8 daily CSVs in `data/`.
- Harmonize CIC's quirky column naming (leading spaces, casing).
- Drop rows with NaN / Inf in feature columns.
- Keep exactly the 78 numeric flow features + a normalized `label` column.
- Produce a single concatenated DataFrame with the `attack_category` added.
"""
from __future__ import annotations

import glob
import logging
import os
import sys
from dataclasses import dataclass
from typing import Iterable, List, Optional

import numpy as np
import pandas as pd

from .labels import BENIGN, normalize_label

log = logging.getLogger(__name__)


@dataclass
class LoadResult:
    df: pd.DataFrame                 # cleaned dataframe: 78 feature cols + 'label' + 'attack_category'
    feature_columns: List[str]       # 78 feature names (original casing preserved)


def _discover_csvs(raw_dir: str) -> List[str]:
    patterns = [
        os.path.join(raw_dir, "*.pcap_ISCX.csv"),
        os.path.join(raw_dir, "*_ISCX.csv"),
        os.path.join(raw_dir, "*.csv"),
    ]
    files: List[str] = []
    for p in patterns:
        files.extend(glob.glob(p))
    # De-duplicate while preserving order.
    seen = set()
    uniq: List[str] = []
    for f in files:
        key = os.path.abspath(f).lower()
        if key not in seen:
            seen.add(key)
            uniq.append(f)
    return sorted(uniq)


def print_download_instructions(raw_dir: str) -> None:
    """Print the CICIDS-2017 download instructions and exit the caller."""
    msg = f"""
[Federated IDS] No CICIDS-2017 CSVs found in: {raw_dir}

Expected 8 CSVs, flat in that directory:
  Monday-WorkingHours.pcap_ISCX.csv
  Tuesday-WorkingHours.pcap_ISCX.csv
  Wednesday-workingHours.pcap_ISCX.csv
  Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv
  Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv
  Friday-WorkingHours-Morning.pcap_ISCX.csv
  Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv
  Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv

Download from:
  https://www.unb.ca/cic/datasets/ids-2017.html
  (IDS datasets -> CIC-IDS 2017 -> CSVs -> MachineLearningCSV.zip)

Or the Kaggle mirror:
  https://www.kaggle.com/datasets/cicdataset/cicids2017

Unzip and place the 8 CSVs directly in `{raw_dir}/`.
"""
    print(msg, file=sys.stderr)


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    # CIC ships columns with leading spaces (e.g. ' Label', ' Flow Duration').
    df = df.rename(columns=lambda c: c.strip())
    return df


def _coerce_numeric(df: pd.DataFrame, feature_cols: List[str]) -> pd.DataFrame:
    # Some CIC cells contain 'Infinity' / 'NaN' / ' ' as strings — coerce to float.
    for c in feature_cols:
        if df[c].dtype == object:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    # Replace +/- inf produced by CIC's flow-rate features.
    df[feature_cols] = df[feature_cols].replace([np.inf, -np.inf], np.nan)
    return df


def _resolve_feature_columns(df: pd.DataFrame, num_features: int) -> List[str]:
    """Pick the numeric feature columns, excluding the label.

    CIC exports 78 numeric features + 1 Label column. After stripping spaces,
    the label column is exactly `Label`.
    """
    cols = [c for c in df.columns if c != "Label"]
    if len(cols) != num_features:
        log.warning(
            "Expected %d feature columns but got %d. Using all non-Label columns.",
            num_features,
            len(cols),
        )
    return cols


def load_cicids2017(
    raw_dir: str,
    num_features: int = 78,
    csv_files: Optional[Iterable[str]] = None,
) -> LoadResult:
    """Load and clean all CICIDS-2017 CSVs in `raw_dir` into one DataFrame.

    Raises FileNotFoundError if no CSVs are present — callers are expected to
    surface download instructions to the user in that case.
    """
    files = list(csv_files) if csv_files else _discover_csvs(raw_dir)
    if not files:
        raise FileNotFoundError(f"No CICIDS-2017 CSVs found in {raw_dir}")

    log.info("Loading %d CSV files from %s", len(files), raw_dir)
    frames: List[pd.DataFrame] = []
    for f in files:
        log.info("  -> %s", os.path.basename(f))
        # CIC ships CSVs with stray bytes inside 'Web Attack' labels
        # (already-corrupted U+FFFD sequences). Read as utf-8 with replacement
        # so those bytes collapse into a single U+FFFD char that the label
        # normalizer knows about.
        df = pd.read_csv(f, low_memory=False, encoding="utf-8",
                         encoding_errors="replace")
        df = _normalize_columns(df)
        if "Label" not in df.columns:
            raise ValueError(f"{f}: no 'Label' column after normalization")
        frames.append(df)

    df = pd.concat(frames, ignore_index=True, copy=False)
    feature_cols = _resolve_feature_columns(df, num_features)

    # Clean.
    df = _coerce_numeric(df, feature_cols)
    before = len(df)
    df = df.dropna(subset=feature_cols)
    log.info("Dropped %d rows with NaN/Inf features (%.2f%%)",
             before - len(df), 100 * (before - len(df)) / max(before, 1))

    # Normalize labels.
    df["Label"] = df["Label"].astype(str).str.strip()
    df["attack_category"] = df["Label"].map(normalize_label)
    df.rename(columns={"Label": "label"}, inplace=True)

    # Deterministic row order before downstream partitioning.
    df = df.reset_index(drop=True)

    log.info("Loaded %d flows | benign=%d attacks=%d",
             len(df),
             int((df["attack_category"] == BENIGN).sum()),
             int((df["attack_category"] != BENIGN).sum()))

    return LoadResult(df=df, feature_columns=feature_cols)
