"""
Inference / prediction pipeline for submission.

This is the entry‑point that the competition runner will call.
It loads serialised models, reads input sequences, and writes predictions.

Usage
-----
    python -m src.predict --input data/test.parquet --output submission/predictions.csv
    python -m src.predict --benchmark   # time a dummy‑data run
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Dict

import numpy as np
from numpy.typing import NDArray
import joblib
import yaml

logger = logging.getLogger(__name__)

ARTIFACTS_DIR = Path("artifacts")


# ─────────────────────────────────────────────────────────────────────
# Lazy imports to keep startup fast in the submission container
# ─────────────────────────────────────────────────────────────────────

def _load_lgbm():
    model = joblib.load(ARTIFACTS_DIR / "model_lgbm.pkl")
    return model


def _load_deeplob():
    import torch
    from src.model_deep import DeepLOB

    ckpt = torch.load(ARTIFACTS_DIR / "model_deep.pt", map_location="cpu",
                      weights_only=False)
    cfg = ckpt.get("model_config", {})
    model = DeepLOB(
        n_features=cfg.get("n_features", 32),
        seq_len=cfg.get("seq_len", 99),
    )
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model


# ─────────────────────────────────────────────────────────────────────
# Core predict function (called by the competition harness)
# ─────────────────────────────────────────────────────────────────────

def predict(sequences: NDArray) -> NDArray:
    """
    Generate predictions for a batch of LOB sequences.

    Parameters
    ----------
    sequences : ndarray, shape (N, T, F)
        T = 99 time‑steps, F = 32 features.

    Returns
    -------
    predictions : ndarray, shape (N, 2)
        Columns are t0 and t1.
    """
    from src.features import build_flat_features_batch, prepare_tensor_batch

    preds: Dict[str, NDArray] = {}
    weights: Dict[str, float] = {}

    # ── Load ensemble weights (fallback to equal) ───────────────────
    weights_path = ARTIFACTS_DIR / "ensemble_weights.json"
    if weights_path.exists():
        with open(weights_path) as f:
            weights = json.load(f)

    # ── LightGBM ────────────────────────────────────────────────────
    lgbm_path = ARTIFACTS_DIR / "model_lgbm.pkl"
    if lgbm_path.exists():
        lgbm_model = _load_lgbm()
        Xf = build_flat_features_batch(sequences)
        if hasattr(lgbm_model, "predict"):
            preds["lgbm"] = np.asarray(lgbm_model.predict(Xf), dtype=np.float32)
        weights.setdefault("lgbm", 0.5)

    # ── DeepLOB ─────────────────────────────────────────────────────
    deep_path = ARTIFACTS_DIR / "model_deep.pt"
    if deep_path.exists():
        import torch
        deep_model = _load_deeplob()
        Xd = prepare_tensor_batch(sequences, normalize=True)
        with torch.no_grad():
            tensor_in = torch.tensor(Xd, dtype=torch.float32)
            out = deep_model(tensor_in).numpy()
        preds["deep"] = out.astype(np.float32)
        weights.setdefault("deep", 0.5)

    # ── Blend ───────────────────────────────────────────────────────
    if not preds:
        raise RuntimeError("No model artifacts found in artifacts/")

    if len(preds) == 1:
        return next(iter(preds.values()))

    total = sum(weights.get(k, 1.0) for k in preds)
    blended = sum(weights.get(k, 1.0) / total * preds[k] for k in preds)
    return np.asarray(blended, dtype=np.float32)


# ─────────────────────────────────────────────────────────────────────
# CLI helpers
# ─────────────────────────────────────────────────────────────────────

def run_from_file(input_path: str, output_path: str):
    """Load test data, predict, write CSV."""
    from src.data import load_dataset
    import pandas as pd

    X, _ = load_dataset(input_path)
    logger.info("Loaded test data: %s", X.shape)

    t0 = time.time()
    preds = predict(X)
    elapsed = time.time() - t0
    logger.info("Inference done in %.3fs (%.1f seq/s)", elapsed, len(X) / elapsed)

    df = pd.DataFrame(preds, columns=["t0", "t1"])
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    logger.info("Predictions written → %s", output_path)


def benchmark():
    """Time a forward pass on random data."""
    N, T, F = 1000, 99, 32
    dummy = np.random.randn(N, T, F).astype(np.float32)
    logger.info("Benchmarking on %d random sequences…", N)

    t0 = time.time()
    try:
        out = predict(dummy)
        elapsed = time.time() - t0
        logger.info("Output shape: %s  Time: %.3fs", out.shape, elapsed)
    except RuntimeError as e:
        logger.error("Prediction failed: %s", e)
        logger.info("(Train models first with `python -m src.train`)")


def main():
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", help="Path to test data file")
    parser.add_argument("--output", default="submission/predictions.csv")
    parser.add_argument("--benchmark", action="store_true")
    args = parser.parse_args()

    if args.benchmark:
        benchmark()
    elif args.input:
        run_from_file(args.input, args.output)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
