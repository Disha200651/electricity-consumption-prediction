import numpy as np
import torch
import torch.nn as nn


class TabularAutoencoder(nn.Module):
    """Symmetric PyTorch Autoencoder (input_dim -> 16 -> 6 -> 16 -> input_dim) for anomaly scoring."""

    def __init__(self, input_dim: int = 5):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 16),
            nn.ReLU(),
            nn.Linear(16, 6),
            nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(6, 16),
            nn.ReLU(),
            nn.Linear(16, input_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        encoded = self.encoder(x)
        return self.decoder(encoded)


def compute_mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


def compute_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def compute_safe_mape(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 0.5) -> float:
    """Compute MAPE (%) while guarding against near-zero denominators."""
    y_true_arr = np.asarray(y_true, dtype=float)
    y_pred_arr = np.asarray(y_pred, dtype=float)
    denom = np.maximum(np.abs(y_true_arr), eps)
    return float(np.mean(np.abs(y_true_arr - y_pred_arr) / denom) * 100.0)
