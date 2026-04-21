"""Min-Max scaling for CICIDS-2017 features.

Scaler is fit on the *global* dataset before partitioning so that every
client uses the same feature range. This matches the assumption in the
federated setting that preprocessing is pre-agreed.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import List

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

log = logging.getLogger(__name__)


@dataclass
class ScaleResult:
    df: pd.DataFrame           # scaled dataframe (features in [0,1]); non-feature cols untouched
    scaler: MinMaxScaler       # fitted scaler (for persistence)
    feature_columns: List[str]


def fit_minmax(df: pd.DataFrame, feature_cols: List[str]) -> ScaleResult:
    scaler = MinMaxScaler(feature_range=(0.0, 1.0))
    # float32 to halve memory vs float64; CICIDS has ~2.8M rows.
    mat = df[feature_cols].to_numpy(dtype=np.float32, copy=False)
    scaled = scaler.fit_transform(mat).astype(np.float32, copy=False)

    out = df.copy()
    out[feature_cols] = scaled
    log.info("Fit MinMax on %d rows x %d features", *mat.shape)
    return ScaleResult(df=out, scaler=scaler, feature_columns=feature_cols)
