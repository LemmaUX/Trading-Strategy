"""
Feature engineering for Limit Order Book (LOB) sequences.

Each sequence has shape (seq_len, n_features) – typically (99, 32).
We produce a flat feature vector per sequence suitable for tree‑based
models, as well as normalised 3‑D tensors for neural networks.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy import stats as sp_stats


# ─────────────────────────────────────────────────────────────────────
# Temporal statistics helpers
# ─────────────────────────────────────────────────────────────────────

def _linear_slope(x: NDArray) -> float:
    """OLS slope of x against its integer index – vectorised per column."""
    n = len(x)
    t = np.arange(n, dtype=np.float64)
    t_mean = t.mean()
    x_mean = x.mean(axis=0)
    numerator = ((t - t_mean)[:, None] * (x - x_mean)).sum(axis=0)
    denominator = ((t - t_mean) ** 2).sum()
    return numerator / (denominator + 1e-12)


def _ewm_mean(x: NDArray, span: int) -> NDArray:
    """Exponentially weighted moving average (last value) per column."""
    alpha = 2.0 / (span + 1)
    weights = (1 - alpha) ** np.arange(len(x))[::-1]
    weights /= weights.sum()
    return (weights[:, None] * x).sum(axis=0)


# ─────────────────────────────────────────────────────────────────────
# Core feature‑engineering functions
# ─────────────────────────────────────────────────────────────────────

def temporal_statistics(seq: NDArray) -> NDArray:
    """
    Compute summary statistics over the time axis of a single sequence.

    Parameters
    ----------
    seq : ndarray, shape (T, F)

    Returns
    -------
    feats : ndarray, shape (F * n_stats,)
    """
    parts: list[NDArray] = [
        seq.mean(axis=0),
        seq.std(axis=0, ddof=0),
        seq.min(axis=0),
        seq.max(axis=0),
        sp_stats.skew(seq, axis=0, nan_policy="omit"),
        sp_stats.kurtosis(seq, axis=0, nan_policy="omit"),
        _linear_slope(seq),
    ]
    return np.concatenate(parts).astype(np.float32)


def rolling_features(seq: NDArray, windows: list[int] | None = None) -> NDArray:
    """
    Rolling‑window statistics (mean, std) over the last *w* states.

    Parameters
    ----------
    seq : ndarray, shape (T, F)
    windows : list of window sizes

    Returns
    -------
    feats : ndarray, shape (F * 2 * len(windows),)
    """
    if windows is None:
        windows = [5, 10, 20, 50]
    parts: list[NDArray] = []
    for w in windows:
        tail = seq[-w:]
        parts.append(tail.mean(axis=0))
        parts.append(tail.std(axis=0, ddof=0))
    return np.concatenate(parts).astype(np.float32)


def lob_derived_features(seq: NDArray) -> NDArray:
    """
    Heuristic LOB features assuming the 32 columns encode 8 price levels
    with [ask_price, ask_vol, bid_price, bid_vol] per level.

    If the actual layout differs, these features will still be numeric
    combinations of the raw columns and won't crash – just may not be
    maximally informative.  Adjust the index mapping once the true
    schema is known.

    Parameters
    ----------
    seq : ndarray, shape (T, 32)

    Returns
    -------
    feats : ndarray, shape (n_derived,)
    """
    F = seq.shape[1]
    last = seq[-1]
    parts: list[float] = []

    if F >= 4:
        # Assume first level: col0=ask_p, col1=ask_v, col2=bid_p, col3=bid_v
        ask_p = seq[:, 0]
        bid_p = seq[:, 2]
        ask_v = seq[:, 1]
        bid_v = seq[:, 3]

        mid = (ask_p + bid_p) / 2.0
        spread = ask_p - bid_p

        # Last‑state derived
        parts.append(float(mid[-1]))
        parts.append(float(spread[-1]))
        parts.append(float((bid_v[-1] - ask_v[-1]) / (bid_v[-1] + ask_v[-1] + 1e-12)))  # book imbalance

        # Temporal mid‑price features
        parts.append(float(mid[-1] - mid[0]))             # momentum full
        parts.append(float(mid[-1] - mid[-5:].mean()))     # short‑term momentum
        parts.append(float(np.std(mid)))                   # volatility
        parts.append(float(np.std(spread)))                # spread volatility
        parts.append(float(_linear_slope(mid.reshape(-1, 1))[0]))  # mid trend

        # OFI – Order Flow Imbalance (simplified)
        d_bid_p = np.diff(bid_p)
        d_ask_p = np.diff(ask_p)
        d_bid_v = np.diff(bid_v)
        d_ask_v = np.diff(ask_v)
        ofi = np.where(d_bid_p > 0, bid_v[1:], np.where(d_bid_p < 0, -bid_v[1:], d_bid_v)) \
            - np.where(d_ask_p < 0, ask_v[1:], np.where(d_ask_p > 0, -ask_v[1:], d_ask_v))
        parts.append(float(ofi.sum()))
        parts.append(float(ofi[-10:].sum()))

    # Generic cross‑feature ratios for all 32 features
    half = F // 2
    if half > 0:
        ratio = last[:half] / (last[half:] + 1e-12)
        parts.extend(ratio.tolist())

    return np.array(parts, dtype=np.float32)


def diff_features(seq: NDArray) -> NDArray:
    """
    First‑order differences (returns) of each feature at recent lags.

    Returns
    -------
    feats : ndarray, shape (F * n_lags,)
    """
    lags = [1, 2, 5, 10]
    parts: list[NDArray] = []
    for lag in lags:
        if lag < len(seq):
            parts.append(seq[-1] - seq[-1 - lag])
    return np.concatenate(parts).astype(np.float32) if parts else np.array([], dtype=np.float32)


def ewm_features(seq: NDArray) -> NDArray:
    """Exponentially weighted means at different spans."""
    spans = [5, 10, 20]
    parts: list[NDArray] = []
    for s in spans:
        parts.append(_ewm_mean(seq, span=s))
    return np.concatenate(parts).astype(np.float32)


# ─────────────────────────────────────────────────────────────────────
# High‑level API
# ─────────────────────────────────────────────────────────────────────

def build_flat_features(seq: NDArray,
                        windows: list[int] | None = None,
                        include_raw_last: bool = True) -> NDArray:
    """
    Build a single flat feature vector from one LOB sequence.

    Parameters
    ----------
    seq : ndarray, shape (T, F)
    windows : rolling‑window sizes
    include_raw_last : whether to prepend the raw last‑state features

    Returns
    -------
    feats : ndarray, shape (D,)
    """
    parts: list[NDArray] = []
    if include_raw_last:
        parts.append(seq[-1].astype(np.float32))
    parts.append(temporal_statistics(seq))
    parts.append(rolling_features(seq, windows))
    parts.append(lob_derived_features(seq))
    parts.append(diff_features(seq))
    parts.append(ewm_features(seq))
    return np.concatenate(parts)


def build_flat_features_batch(sequences: NDArray,
                              windows: list[int] | None = None,
                              include_raw_last: bool = True) -> NDArray:
    """
    Vectorised wrapper – processes a batch of sequences.

    Parameters
    ----------
    sequences : ndarray, shape (N, T, F)

    Returns
    -------
    X : ndarray, shape (N, D)
    """
    rows = [build_flat_features(seq, windows, include_raw_last) for seq in sequences]
    return np.stack(rows)


def normalize_sequence(seq: NDArray, eps: float = 1e-8) -> NDArray:
    """Z‑score normalise each feature column independently."""
    mu = seq.mean(axis=0)
    sigma = seq.std(axis=0, ddof=0)
    return ((seq - mu) / (sigma + eps)).astype(np.float32)


def prepare_tensor_batch(sequences: NDArray, normalize: bool = True) -> NDArray:
    """
    Prepare sequences for the neural network.

    Parameters
    ----------
    sequences : ndarray, shape (N, T, F)
    normalize : apply per‑sequence z‑score normalisation

    Returns
    -------
    tensor : ndarray, shape (N, 1, T, F)  –  channel‑first for Conv2D
    """
    if normalize:
        normed = np.stack([normalize_sequence(s) for s in sequences])
    else:
        normed = sequences.astype(np.float32)
    return normed[:, np.newaxis, :, :]  # add channel dim
