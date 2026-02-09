"""
Full training pipeline – orchestrates data loading, feature engineering,
model training, evaluation, and artifact saving.

Usage
-----
    python -m src.train                         # default config
    python -m src.train --config configs/config.yaml
    python -m src.train --model lgbm            # LightGBM only
    python -m src.train --model deep            # DeepLOB only
    python -m src.train --model all             # both + ensemble
    python -m src.train --optuna 100            # HPO with 100 trials
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np
import yaml

from src.data import load_dataset, temporal_train_val_split
from src.features import build_flat_features_batch, prepare_tensor_batch
from src.model_lgbm import LightGBMPredictor, run_optuna_search
from src.model_deep import DeepLOBTrainer
from src.ensemble import optimize_weights, weighted_average, StackingEnsemble

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(name)-20s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

ARTIFACTS_DIR = Path("artifacts")


def load_config(path: str | Path) -> Dict[str, Any]:
    with open(path) as f:
        return yaml.safe_load(f)


# ─────────────────────────────────────────────────────────────────────
# Step 1 – Data
# ─────────────────────────────────────────────────────────────────────

def step_load_data(cfg: Dict) -> tuple:
    data_cfg = cfg["data"]
    logger.info("Loading training data from %s", data_cfg["train_path"])
    X, y = load_dataset(data_cfg["train_path"])
    logger.info("Loaded X %s  y %s", X.shape, y.shape if y is not None else "None")

    val_cfg = cfg.get("validation", {})
    train_ratio = val_cfg.get("train_ratio", 0.8)
    X_tr, X_va, y_tr, y_va = temporal_train_val_split(X, y, train_ratio)
    logger.info("Train %d  Val %d", len(X_tr), len(X_va))
    return X_tr, X_va, y_tr, y_va


# ─────────────────────────────────────────────────────────────────────
# Step 2 – LightGBM
# ─────────────────────────────────────────────────────────────────────

def step_train_lgbm(
    X_tr: np.ndarray, y_tr: np.ndarray,
    X_va: np.ndarray, y_va: np.ndarray,
    cfg: Dict,
    optuna_trials: int = 0,
) -> LightGBMPredictor:
    logger.info("── Building flat features for LightGBM ──")
    windows = cfg.get("features", {}).get("rolling_windows", [5, 10, 20, 50])
    raw = cfg.get("features", {}).get("include_raw_last", True)

    t0 = time.time()
    Xf_tr = build_flat_features_batch(X_tr, windows=windows, include_raw_last=raw)
    Xf_va = build_flat_features_batch(X_va, windows=windows, include_raw_last=raw)
    logger.info("Feature matrix: %s  (%.1fs)", Xf_tr.shape, time.time() - t0)

    # Optional: Optuna hyper‑parameter search
    params = cfg.get("lightgbm", {})
    if optuna_trials > 0:
        logger.info("Running Optuna search (%d trials)…", optuna_trials)
        best = run_optuna_search(Xf_tr, y_tr, Xf_va, y_va, n_trials=optuna_trials)
        params.update(best)

    model = LightGBMPredictor(params)
    model.fit(Xf_tr, y_tr, Xf_va, y_va,
              early_stopping_rounds=params.get("early_stopping_rounds", 100))

    metrics = model.evaluate(Xf_va, y_va)
    logger.info("LightGBM val metrics: %s", metrics)

    save_path = ARTIFACTS_DIR / "model_lgbm.pkl"
    model.save(save_path)
    return model


# ─────────────────────────────────────────────────────────────────────
# Step 3 – DeepLOB
# ─────────────────────────────────────────────────────────────────────

def step_train_deep(
    X_tr: np.ndarray, y_tr: np.ndarray,
    X_va: np.ndarray, y_va: np.ndarray,
    cfg: Dict,
) -> DeepLOBTrainer:
    logger.info("── Preparing tensors for DeepLOB ──")
    normalize = cfg.get("features", {}).get("normalize", True)
    Xd_tr = prepare_tensor_batch(X_tr, normalize=normalize)
    Xd_va = prepare_tensor_batch(X_va, normalize=normalize)

    deep_cfg = cfg.get("deeplob", {})
    trainer = DeepLOBTrainer(
        n_features=cfg["data"]["n_features"],
        seq_len=cfg["data"]["seq_len"],
        n_targets=cfg["data"]["n_targets"],
        conv_filters=deep_cfg.get("conv_filters", [32, 32, 32])[0],
        inception_filters=deep_cfg.get("inception_filters", 64),
        lstm_hidden=deep_cfg.get("lstm_hidden", 64),
        lstm_layers=deep_cfg.get("lstm_layers", 2),
        dropout=deep_cfg.get("dropout", 0.2),
        batch_size=deep_cfg.get("batch_size", 256),
        epochs=deep_cfg.get("epochs", 100),
        learning_rate=deep_cfg.get("learning_rate", 1e-4),
        weight_decay=deep_cfg.get("weight_decay", 1e-4),
        scheduler_patience=deep_cfg.get("scheduler_patience", 5),
        scheduler_factor=deep_cfg.get("scheduler_factor", 0.5),
        early_stopping_patience=deep_cfg.get("early_stopping_patience", 10),
        use_gpu=deep_cfg.get("use_gpu_for_training", True),
    )
    trainer.fit(Xd_tr, y_tr, Xd_va, y_va)

    save_path = ARTIFACTS_DIR / "model_deep.pt"
    trainer.save(save_path)
    return trainer


# ─────────────────────────────────────────────────────────────────────
# Step 4 – Ensemble
# ─────────────────────────────────────────────────────────────────────

def step_ensemble(
    lgbm_model: LightGBMPredictor | None,
    deep_trainer: DeepLOBTrainer | None,
    X_va: np.ndarray, y_va: np.ndarray,
    cfg: Dict,
) -> Dict[str, float]:
    logger.info("── Building ensemble ──")
    preds: Dict[str, np.ndarray] = {}
    windows = cfg.get("features", {}).get("rolling_windows", [5, 10, 20, 50])
    raw = cfg.get("features", {}).get("include_raw_last", True)
    normalize = cfg.get("features", {}).get("normalize", True)

    if lgbm_model is not None:
        Xf_va = build_flat_features_batch(X_va, windows=windows, include_raw_last=raw)
        preds["lgbm"] = lgbm_model.predict(Xf_va)
    if deep_trainer is not None:
        Xd_va = prepare_tensor_batch(X_va, normalize=normalize)
        preds["deep"] = deep_trainer.predict(Xd_va)

    if len(preds) < 2:
        logger.warning("Need ≥2 models for ensemble; skipping.")
        return {}

    weights = optimize_weights(preds, y_va)
    blended = weighted_average(preds, weights)

    from sklearn.metrics import r2_score
    r2_0 = r2_score(y_va[:, 0], blended[:, 0])
    r2_1 = r2_score(y_va[:, 1], blended[:, 1])
    logger.info("Ensemble val R² → t0=%.4f  t1=%.4f  mean=%.4f",
                r2_0, r2_1, (r2_0 + r2_1) / 2)

    # Save weights
    import json
    weights_path = ARTIFACTS_DIR / "ensemble_weights.json"
    weights_path.parent.mkdir(parents=True, exist_ok=True)
    with open(weights_path, "w") as f:
        json.dump(weights, f, indent=2)

    return weights


# ─────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Train LOB prediction models")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--model", choices=["lgbm", "deep", "all"], default="all")
    parser.add_argument("--optuna", type=int, default=0,
                        help="Number of Optuna trials for LightGBM HPO (0=skip)")
    args = parser.parse_args()

    cfg = load_config(args.config)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    X_tr, X_va, y_tr, y_va = step_load_data(cfg)

    lgbm_model = None
    deep_trainer = None

    if args.model in ("lgbm", "all"):
        lgbm_model = step_train_lgbm(X_tr, y_tr, X_va, y_va, cfg, args.optuna)

    if args.model in ("deep", "all"):
        deep_trainer = step_train_deep(X_tr, y_tr, X_va, y_va, cfg)

    if args.model == "all":
        step_ensemble(lgbm_model, deep_trainer, X_va, y_va, cfg)

    logger.info("✓ Training complete. Artifacts saved in %s/", ARTIFACTS_DIR)


if __name__ == "__main__":
    main()
