"""
Data loading utilities.

Supports .parquet, .csv, and .npy/.npz formats.
Adjust `load_dataset` once the exact file layout is known.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Tuple

import numpy as np
from numpy.typing import NDArray

try:
    import pandas as pd
except ImportError:
    pd = None  # type: ignore


def load_dataset(path: str | Path) -> Tuple[NDArray, NDArray | None]:
    """
    Load a competition dataset file and return (sequences, targets).

    Expected on‑disk layouts (pick whichever you have):

    1. **Parquet / CSV** with columns
       ``[seq_id, timestep, f0 … f31, t0, t1]``
       → will be reshaped into (N, T, 32) and (N, 2).

    2. **NumPy .npz**  with keys ``X`` (N, T, F) and optionally ``y`` (N, 2).

    3. **NumPy .npy** – single array interpreted as X.

    Parameters
    ----------
    path : path to the data file

    Returns
    -------
    X : ndarray, shape (N, T, F)
    y : ndarray, shape (N, n_targets) or None (test set)
    """
    path = Path(path)
    ext = path.suffix.lower()

    if ext in (".npz",):
        data = np.load(path)
        X = data["X"]
        y = data["y"] if "y" in data else None
        return X, y

    if ext in (".npy",):
        X = np.load(path)
        return X, None

    if ext in (".parquet", ".csv"):
        if pd is None:
            raise ImportError("pandas is required to read parquet/csv")
        df = pd.read_parquet(path) if ext == ".parquet" else pd.read_csv(path)

        # Auto‑detect column layout
        feature_cols = sorted([c for c in df.columns if c.startswith("f")])
        target_cols = sorted([c for c in df.columns if c.startswith("t")])
        seq_col = "seq_id" if "seq_id" in df.columns else None

        if not feature_cols:
            # Fallback: assume all numeric columns except targets and seq_id
            exclude = set(target_cols)
            if seq_col:
                exclude.add(seq_col)
            feature_cols = [c for c in df.columns if c not in exclude]

        if seq_col is None:
            # Treat the whole file as one sequence
            X = df[feature_cols].values[np.newaxis, :, :]
            y = df[target_cols].values[np.newaxis, :, :] if target_cols else None
        else:
            groups = df.groupby(seq_col, sort=True)
            X_list, y_list = [], []
            for _, g in groups:
                X_list.append(g[feature_cols].values)
                if target_cols:
                    y_list.append(g[target_cols].values)
            X = np.stack(X_list)
            y = np.stack(y_list) if y_list else None

        return X.astype(np.float32), y.astype(np.float32) if y is not None else None

    raise ValueError(f"Unsupported file extension: {ext}")


def temporal_train_val_split(
    X: NDArray,
    y: NDArray,
    train_ratio: float = 0.8,
) -> Tuple[NDArray, NDArray, NDArray, NDArray]:
    """
    Split sequences temporally (first 80 % train, last 20 % val).
    Preserves temporal ordering – no shuffling.
    """
    n = len(X)
    split = int(n * train_ratio)
    return X[:split], X[split:], y[:split], y[split:]


def time_series_kfold(
    X: NDArray,
    y: NDArray,
    n_splits: int = 5,
):
    """
    Generator that yields (train_idx, val_idx) for expanding‑window
    time‑series cross‑validation.
    """
    n = len(X)
    fold_size = n // (n_splits + 1)
    for i in range(1, n_splits + 1):
        train_end = fold_size * (i + 1)
        val_end = min(train_end + fold_size, n)
        if train_end >= n:
            break
        yield np.arange(0, train_end), np.arange(train_end, val_end)
