"""
LightGBM‑based LOB predictor with Optuna hyper‑parameter tuning.

Predicts two continuous targets (t0, t1) from engineered flat features.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import joblib
import numpy as np
from numpy.typing import NDArray
from sklearn.metrics import r2_score
from sklearn.multioutput import MultiOutputRegressor

import lightgbm as lgb

from src.features import build_flat_features_batch

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────
# Default hyper‑parameters (override via config.yaml or Optuna)
# ─────────────────────────────────────────────────────────────────────

DEFAULT_PARAMS: Dict[str, Any] = dict(
    n_estimators=2000,
    learning_rate=0.01,
    max_depth=8,
    num_leaves=63,
    feature_fraction=0.7,
    bagging_fraction=0.8,
    bagging_freq=5,
    reg_alpha=0.1,
    reg_lambda=1.0,
    min_child_samples=50,
    verbose=-1,
    n_jobs=-1,
)


# ─────────────────────────────────────────────────────────────────────
# Model wrapper
# ─────────────────────────────────────────────────────────────────────

class LightGBMPredictor:
    """Train and predict with LightGBM for multi‑target regression."""

    def __init__(self, params: Dict[str, Any] | None = None):
        self.params = {**DEFAULT_PARAMS, **(params or {})}
        self.model: MultiOutputRegressor | None = None

    # ── training ────────────────────────────────────────────────────

    def fit(
        self,
        X_train: NDArray,
        y_train: NDArray,
        X_val: NDArray | None = None,
        y_val: NDArray | None = None,
        early_stopping_rounds: int = 100,
    ) -> "LightGBMPredictor":
        """
        Parameters
        ----------
        X_train, y_train : flat feature matrices, shape (N, D) and (N, 2)
        X_val, y_val     : optional validation set for early stopping
        """
        base = lgb.LGBMRegressor(**self.params)
        self.model = MultiOutputRegressor(base)

        fit_params: Dict[str, Any] = {}
        if X_val is not None and y_val is not None:
            # LightGBM callback‑based early stopping
            callbacks = [lgb.early_stopping(early_stopping_rounds, verbose=True),
                         lgb.log_evaluation(period=200)]
            # MultiOutputRegressor passes per‑estimator fit_params
            # via the estimator__ prefix
            fit_params["estimator__eval_set"] = [(X_val, None)]  # placeholder
            # We handle early stopping manually per target below

        if X_val is not None and y_val is not None:
            self._fit_per_target(X_train, y_train, X_val, y_val,
                                 early_stopping_rounds)
        else:
            self.model.fit(X_train, y_train)

        return self

    def _fit_per_target(
        self,
        X_tr: NDArray, y_tr: NDArray,
        X_va: NDArray, y_va: NDArray,
        es_rounds: int,
    ):
        """Fit one LGBMRegressor per target with proper eval_set."""
        estimators = []
        for i in range(y_tr.shape[1]):
            est = lgb.LGBMRegressor(**self.params)
            est.fit(
                X_tr, y_tr[:, i],
                eval_set=[(X_va, y_va[:, i])],
                callbacks=[
                    lgb.early_stopping(es_rounds, verbose=False),
                    lgb.log_evaluation(period=200),
                ],
            )
            estimators.append(est)
            logger.info("Target %d  best_iter=%d  best_score=%.6f",
                        i, est.best_iteration_, est.best_score_["valid_0"]["l2"])
        # Wrap in MultiOutputRegressor‑like interface
        self.model = _MultiWrapper(estimators)

    # ── inference ───────────────────────────────────────────────────

    def predict(self, X: NDArray) -> NDArray:
        """Return predictions, shape (N, 2)."""
        assert self.model is not None, "Model not trained yet"
        preds = self.model.predict(X)
        return np.asarray(preds, dtype=np.float32)

    # ── evaluation ──────────────────────────────────────────────────

    def evaluate(self, X: NDArray, y: NDArray) -> Dict[str, float]:
        preds = self.predict(X)
        r2_t0 = r2_score(y[:, 0], preds[:, 0])
        r2_t1 = r2_score(y[:, 1], preds[:, 1])
        mean_r2 = (r2_t0 + r2_t1) / 2.0
        return {"r2_t0": r2_t0, "r2_t1": r2_t1, "r2_mean": mean_r2}

    # ── persistence ─────────────────────────────────────────────────

    def save(self, path: str | Path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.model, path)
        logger.info("LightGBM model saved → %s", path)

    def load(self, path: str | Path) -> "LightGBMPredictor":
        self.model = joblib.load(path)
        return self

    # ── feature importance ──────────────────────────────────────────

    def feature_importance(self, importance_type: str = "gain") -> NDArray:
        """Return averaged feature importances across targets."""
        if isinstance(self.model, _MultiWrapper):
            imps = [e.feature_importances_ for e in self.model.estimators]
        else:
            imps = [e.feature_importances_ for e in self.model.estimators_]
        return np.mean(imps, axis=0)


class _MultiWrapper:
    """Lightweight multi‑output wrapper that mimics sklearn API."""

    def __init__(self, estimators: list):
        self.estimators = estimators

    def predict(self, X: NDArray) -> NDArray:
        preds = np.column_stack([e.predict(X) for e in self.estimators])
        return preds


# ─────────────────────────────────────────────────────────────────────
# Optuna hyper‑parameter search
# ─────────────────────────────────────────────────────────────────────

def optuna_objective(
    trial,
    X_train: NDArray, y_train: NDArray,
    X_val: NDArray, y_val: NDArray,
) -> float:
    """Single Optuna trial → returns negative mean R²."""
    params = dict(
        n_estimators=2000,
        learning_rate=trial.suggest_float("learning_rate", 0.005, 0.1, log=True),
        max_depth=trial.suggest_int("max_depth", 4, 12),
        num_leaves=trial.suggest_int("num_leaves", 15, 127),
        feature_fraction=trial.suggest_float("feature_fraction", 0.4, 1.0),
        bagging_fraction=trial.suggest_float("bagging_fraction", 0.5, 1.0),
        bagging_freq=trial.suggest_int("bagging_freq", 1, 10),
        reg_alpha=trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
        reg_lambda=trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
        min_child_samples=trial.suggest_int("min_child_samples", 10, 200),
        verbose=-1,
        n_jobs=-1,
    )
    model = LightGBMPredictor(params)
    model.fit(X_train, y_train, X_val, y_val, early_stopping_rounds=50)
    metrics = model.evaluate(X_val, y_val)
    return metrics["r2_mean"]


def run_optuna_search(
    X_train: NDArray, y_train: NDArray,
    X_val: NDArray, y_val: NDArray,
    n_trials: int = 100,
) -> Dict[str, Any]:
    """Run Optuna study and return best params."""
    import optuna

    study = optuna.create_study(direction="maximize")
    study.optimize(
        lambda trial: optuna_objective(trial, X_train, y_train, X_val, y_val),
        n_trials=n_trials,
        show_progress_bar=True,
    )
    logger.info("Best R² = %.6f", study.best_value)
    logger.info("Best params: %s", study.best_params)
    return study.best_params
