"""Member 4: 1D CNN architecture for 24h -> 1h PM2.5 forecasting."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn


class PM25CNN(nn.Module):
    """Paper-specified 1D CNN: Conv1D(64, k=5, ReLU) -> MaxPool(2) -> Dropout(0.3) -> Flatten -> Dense(32) -> Dense(1)."""

    def __init__(
        self,
        input_shape: tuple[int, int],
        *,
        conv_filters: int = 64,
        kernel_size: int = 5,
        pool_size: int = 2,
        dropout: float = 0.3,
        dense_units: int = 32,
    ) -> None:
        super().__init__()
        seq_len, n_features = input_shape
        conv_out = seq_len - kernel_size + 1
        pool_out = conv_out // pool_size
        if pool_out < 1:
            raise ValueError(
                f"Sequence length {seq_len} too short for kernel_size={kernel_size} and pool_size={pool_size}."
            )

        self.conv = nn.Conv1d(in_channels=n_features, out_channels=conv_filters, kernel_size=kernel_size)
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool1d(kernel_size=pool_size)
        self.dropout = nn.Dropout(p=float(dropout))
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(conv_filters * pool_out, dense_units)
        self.fc_out = nn.Linear(dense_units, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, F) -> Conv1d expects (B, F, T)
        h = x.permute(0, 2, 1)
        h = self.pool(self.relu(self.conv(h)))
        h = self.dropout(h)
        h = self.flatten(h)
        h = self.relu(self.fc1(h))
        return self.fc_out(h)


def build_cnn(input_shape: tuple[int, int], config: dict[str, Any]) -> PM25CNN:
    """Build the configured PM25CNN model."""
    cnn_cfg = config.get("models", {}).get("cnn", {})
    return PM25CNN(
        input_shape=input_shape,
        conv_filters=int(cnn_cfg.get("conv_filters", 64)),
        kernel_size=int(cnn_cfg.get("kernel_size", 5)),
        pool_size=int(cnn_cfg.get("pool_size", 2)),
        dropout=float(cnn_cfg.get("dropout", 0.3)),
        dense_units=int(cnn_cfg.get("dense_units", 32)),
    )
