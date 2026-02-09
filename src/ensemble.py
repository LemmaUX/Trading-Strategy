"""
Ensemble methods – combine LightGBM and DeepLOB predictions.

Supports:
  1. Weighted average (weights tuned on validation)
  2. Stacking with a linear meta‑model (Ridge)
"""

from __future__ import annotations

import logging
from typing import Dict, Tuple

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import minimize
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────
# Weighted average ensemble
# ─────────────────────────────────────────────────────────────────────

def optimize_weights(
    preds: Dict[str, NDArray],
    y_true: NDArray,
) -> Dict[str, float]:
    """
    Find the blending weights that maximise mean R² on validation data.

    Parameters
    ----------
    preds  : {"lgbm": (N,2), "deep": (N,2), …}
    y_true : (N, 2)

    Returns
    -------
    weights : {"lgbm": w1, "deep": w2, …}  (sum = 1)
    """
    names = list(preds.keys())
    arrays = [preds[n] for n in names]
    k = len(names)

    def neg_r2(w):
        w = np.array(w)
        w = w / w.sum()  # enforce sum‑to‑one
        blended = sum(wi * arr for wi, arr in zip(w, arrays))
        r2_0 = r2_score(y_true[:, 0], blended[:, 0])
        r2_1 = r2_score(y_true[:, 1], blended[:, 1])
        return -0.5 * (r2_0 + r2_1)

    x0 = np.ones(k) / k
    bounds = [(0.0, 1.0)] * k
    result = minimize(neg_r2, x0, method="L-BFGS-B", bounds=bounds)
    w_opt = result.x / result.x.sum()
    weights = {n: float(w) for n, w in zip(names, w_opt)}

    logger.info("Optimised ensemble weights: %s  (R²=%.6f)", weights, -result.fun)
    return weights


def weighted_average(
    preds: Dict[str, NDArray],
    weights: Dict[str, float],
) -> NDArray:
    """Blend predictions using pre‑computed weights."""
    total_w = sum(weights.values())
    out = sum(weights[n] / total_w * preds[n] for n in preds)
    return np.asarray(out, dtype=np.float32)


# ─────────────────────────────────────────────────────────────────────
# Stacking meta‑model
# ─────────────────────────────────────────────────────────────────────

class StackingEnsemble:
    """
    Level‑2 meta‑learner that takes base‑model predictions as features
    and fits a Ridge regression per target.
    """

    def __init__(self, alpha: float = 1.0):
        self.meta_t0 = Ridge(alpha=alpha)
        self.meta_t1 = Ridge(alpha=alpha)

    def _stack(self, preds: Dict[str, NDArray]) -> NDArray:
        """Horizontally stack base predictions → (N, 2*k)."""
        return np.hstack(list(preds.values()))

    def fit(self, preds: Dict[str, NDArray], y_true: NDArray) -> "StackingEnsemble":
        X = self._stack(preds)
        self.meta_t0.fit(X, y_true[:, 0])
        self.meta_t1.fit(X, y_true[:, 1])
        return self

    def predict(self, preds: Dict[str, NDArray]) -> NDArray:
        X = self._stack(preds)
        p0 = self.meta_t0.predict(X)
        p1 = self.meta_t1.predict(X)
        return np.column_stack([p0, p1]).astype(np.float32)

    def evaluate(self, preds: Dict[str, NDArray], y_true: NDArray) -> Dict[str, float]:
        out = self.predict(preds)
        r2_0 = r2_score(y_true[:, 0], out[:, 0])
        r2_1 = r2_score(y_true[:, 1], out[:, 1])
        return {"r2_t0": r2_0, "r2_t1": r2_1, "r2_mean": (r2_0 + r2_1) / 2}
