"""
DeepLOB – Convolutional + LSTM network for Limit Order Book prediction.

Adapted from the architecture in:
    Zhang et al., "DeepLOB: Deep Convolutional Neural Networks for
    Limit Order Books", IEEE Trans. Signal Processing, 2019.

Modified for:
  • Regression (2 continuous targets t0, t1) instead of classification
  • Input shape (batch, 1, 99, 32) — 99 time‑steps, 32 features
  • Lightweight design (~150 K params) for fast CPU inference
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
from numpy.typing import NDArray
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import r2_score

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────
# Network architecture
# ─────────────────────────────────────────────────────────────────────

class InceptionModule(nn.Module):
    """
    Inception‑style module with three parallel branches applied along
    the time axis, then concatenated.
    """

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        mid = max(out_channels // 4, 1)
        self.branch1 = nn.Sequential(
            nn.Conv2d(in_channels, mid, kernel_size=(1, 1)),
            nn.LeakyReLU(0.01),
            nn.Conv2d(mid, out_channels, kernel_size=(3, 1), padding=(1, 0)),
            nn.LeakyReLU(0.01),
            nn.BatchNorm2d(out_channels),
        )
        self.branch2 = nn.Sequential(
            nn.Conv2d(in_channels, mid, kernel_size=(1, 1)),
            nn.LeakyReLU(0.01),
            nn.Conv2d(mid, out_channels, kernel_size=(5, 1), padding=(2, 0)),
            nn.LeakyReLU(0.01),
            nn.BatchNorm2d(out_channels),
        )
        self.branch3 = nn.Sequential(
            nn.MaxPool2d(kernel_size=(3, 1), stride=(1, 1), padding=(1, 0)),
            nn.Conv2d(in_channels, out_channels, kernel_size=(1, 1)),
            nn.LeakyReLU(0.01),
            nn.BatchNorm2d(out_channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cat([self.branch1(x), self.branch2(x), self.branch3(x)], dim=1)


class DeepLOB(nn.Module):
    """
    DeepLOB for regression.

    Input  : (batch, 1, T=99, F=32)
    Output : (batch, 2)   → predictions for t0, t1
    """

    def __init__(
        self,
        n_features: int = 32,
        seq_len: int = 99,
        n_targets: int = 2,
        conv_filters: int = 32,
        inception_filters: int = 64,
        lstm_hidden: int = 64,
        lstm_layers: int = 2,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.n_features = n_features
        self.seq_len = seq_len

        # ── Convolutional feature extractor ──────────────────────────
        # Three conv blocks that progressively compress the feature dim
        self.conv_block1 = self._conv_block(1, conv_filters, (1, 2), (1, 2))
        f_after_1 = n_features // 2     # 16

        self.conv_block2 = self._conv_block(conv_filters, conv_filters, (1, 2), (1, 2))
        f_after_2 = f_after_1 // 2      # 8

        self.conv_block3 = self._conv_block(conv_filters, conv_filters, (1, f_after_2), (1, 1))
        # After block3: feature dim = 1  →  shape (B, conv_filters, T, 1)

        # ── Inception module ─────────────────────────────────────────
        self.inception = InceptionModule(conv_filters, inception_filters)
        inception_out = inception_filters * 3  # three branches concatenated

        # ── LSTM ─────────────────────────────────────────────────────
        self.lstm = nn.LSTM(
            input_size=inception_out,
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            batch_first=True,
            dropout=dropout if lstm_layers > 1 else 0,
        )

        # ── Regression head ──────────────────────────────────────────
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(lstm_hidden, n_targets)

    @staticmethod
    def _conv_block(in_ch: int, out_ch: int,
                    kernel_size: Tuple[int, int],
                    stride: Tuple[int, int]) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=kernel_size, stride=stride),
            nn.LeakyReLU(0.01),
            nn.BatchNorm2d(out_ch),
            nn.Conv2d(out_ch, out_ch, kernel_size=(4, 1), padding=(1, 0)),
            nn.LeakyReLU(0.01),
            nn.BatchNorm2d(out_ch),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 1, T, F)
        x = self.conv_block1(x)   # (B, C, T', F/2)
        x = self.conv_block2(x)   # (B, C, T'', F/4)
        x = self.conv_block3(x)   # (B, C, T''', 1)
        x = self.inception(x)     # (B, 3C_i, T''', 1)

        # Reshape for LSTM: (B, T''', 3*C_i)
        x = x.squeeze(-1).permute(0, 2, 1)

        x, _ = self.lstm(x)       # (B, T''', H)
        x = x[:, -1, :]           # last time‑step  →  (B, H)

        x = self.dropout(x)
        return self.fc(x)         # (B, 2)


# ─────────────────────────────────────────────────────────────────────
# Training wrapper
# ─────────────────────────────────────────────────────────────────────

class DeepLOBTrainer:
    """End‑to‑end trainer with early stopping and checkpointing."""

    def __init__(
        self,
        n_features: int = 32,
        seq_len: int = 99,
        n_targets: int = 2,
        conv_filters: int = 32,
        inception_filters: int = 64,
        lstm_hidden: int = 64,
        lstm_layers: int = 2,
        dropout: float = 0.2,
        batch_size: int = 256,
        epochs: int = 100,
        learning_rate: float = 1e-4,
        weight_decay: float = 1e-4,
        scheduler_patience: int = 5,
        scheduler_factor: float = 0.5,
        early_stopping_patience: int = 10,
        use_gpu: bool = True,
    ):
        self.device = torch.device(
            "cuda" if use_gpu and torch.cuda.is_available() else "cpu"
        )
        logger.info("DeepLOB device: %s", self.device)

        self.model = DeepLOB(
            n_features=n_features,
            seq_len=seq_len,
            n_targets=n_targets,
            conv_filters=conv_filters,
            inception_filters=inception_filters,
            lstm_hidden=lstm_hidden,
            lstm_layers=lstm_layers,
            dropout=dropout,
        ).to(self.device)

        self.batch_size = batch_size
        self.epochs = epochs
        self.es_patience = early_stopping_patience

        self.optimizer = torch.optim.Adam(
            self.model.parameters(), lr=learning_rate, weight_decay=weight_decay
        )
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode="min", patience=scheduler_patience,
            factor=scheduler_factor,
        )
        self.criterion = nn.MSELoss()

        n_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        logger.info("DeepLOB params: %s", f"{n_params:,}")

    # ── data helpers ────────────────────────────────────────────────

    @staticmethod
    def _make_loader(X: NDArray, y: NDArray | None, batch_size: int,
                     shuffle: bool) -> DataLoader:
        tensors = [torch.tensor(X, dtype=torch.float32)]
        if y is not None:
            tensors.append(torch.tensor(y, dtype=torch.float32))
        ds = TensorDataset(*tensors)
        return DataLoader(ds, batch_size=batch_size, shuffle=shuffle,
                          num_workers=0, pin_memory=True)

    # ── training loop ───────────────────────────────────────────────

    def fit(
        self,
        X_train: NDArray,
        y_train: NDArray,
        X_val: NDArray | None = None,
        y_val: NDArray | None = None,
    ) -> Dict[str, list]:
        """
        Parameters
        ----------
        X_train : shape (N, 1, T, F) — use prepare_tensor_batch()
        y_train : shape (N, 2)
        """
        train_loader = self._make_loader(X_train, y_train, self.batch_size, True)
        val_loader = (
            self._make_loader(X_val, y_val, self.batch_size, False)
            if X_val is not None else None
        )

        history: Dict[str, list] = {"train_loss": [], "val_loss": [], "val_r2": []}
        best_val_loss = float("inf")
        patience_counter = 0
        best_state = None

        for epoch in range(1, self.epochs + 1):
            # ── train ───────────────────────────────────────────────
            self.model.train()
            epoch_loss = 0.0
            for batch in train_loader:
                xb = batch[0].to(self.device)
                yb = batch[1].to(self.device)
                self.optimizer.zero_grad()
                pred = self.model(xb)
                loss = self.criterion(pred, yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.optimizer.step()
                epoch_loss += loss.item() * xb.size(0)
            epoch_loss /= len(train_loader.dataset)
            history["train_loss"].append(epoch_loss)

            # ── validate ────────────────────────────────────────────
            if val_loader is not None:
                val_loss, val_r2 = self._evaluate_loader(val_loader)
                history["val_loss"].append(val_loss)
                history["val_r2"].append(val_r2)
                self.scheduler.step(val_loss)

                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    patience_counter = 0
                    best_state = {k: v.cpu().clone() for k, v in
                                  self.model.state_dict().items()}
                else:
                    patience_counter += 1

                if epoch % 5 == 0 or patience_counter == 0:
                    lr = self.optimizer.param_groups[0]["lr"]
                    logger.info(
                        "Epoch %3d | train_loss %.6f | val_loss %.6f | "
                        "val_R² %.4f | lr %.2e | patience %d/%d",
                        epoch, epoch_loss, val_loss, val_r2,
                        lr, patience_counter, self.es_patience,
                    )

                if patience_counter >= self.es_patience:
                    logger.info("Early stopping at epoch %d", epoch)
                    break
            else:
                if epoch % 10 == 0:
                    logger.info("Epoch %3d | train_loss %.6f", epoch, epoch_loss)

        if best_state is not None:
            self.model.load_state_dict(best_state)
            logger.info("Restored best model (val_loss=%.6f)", best_val_loss)

        return history

    def _evaluate_loader(self, loader: DataLoader) -> Tuple[float, float]:
        self.model.eval()
        total_loss = 0.0
        all_pred, all_true = [], []
        with torch.no_grad():
            for batch in loader:
                xb = batch[0].to(self.device)
                yb = batch[1].to(self.device)
                pred = self.model(xb)
                total_loss += self.criterion(pred, yb).item() * xb.size(0)
                all_pred.append(pred.cpu().numpy())
                all_true.append(yb.cpu().numpy())
        total_loss /= len(loader.dataset)
        preds = np.concatenate(all_pred)
        trues = np.concatenate(all_true)
        r2 = (r2_score(trues[:, 0], preds[:, 0]) +
              r2_score(trues[:, 1], preds[:, 1])) / 2
        return total_loss, r2

    # ── inference ───────────────────────────────────────────────────

    def predict(self, X: NDArray, device: str = "cpu") -> NDArray:
        """
        Run inference on CPU (default) for submission compliance.

        Parameters
        ----------
        X : shape (N, 1, T, F)

        Returns
        -------
        preds : shape (N, 2)
        """
        dev = torch.device(device)
        self.model.to(dev).eval()
        loader = self._make_loader(X, None, self.batch_size, False)
        parts = []
        with torch.no_grad():
            for (xb,) in loader:
                parts.append(self.model(xb.to(dev)).cpu().numpy())
        return np.concatenate(parts).astype(np.float32)

    # ── persistence ─────────────────────────────────────────────────

    def save(self, path: str | Path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "model_state": self.model.state_dict(),
            "model_config": {
                "n_features": self.model.n_features,
                "seq_len": self.model.seq_len,
            },
        }, path)
        logger.info("DeepLOB model saved → %s", path)

    def load(self, path: str | Path) -> "DeepLOBTrainer":
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        self.model.load_state_dict(ckpt["model_state"])
        return self
