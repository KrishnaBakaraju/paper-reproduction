"""Member 4: Stacked Bidirectional LSTM (paper-labelled 'LSTM') for 24h -> 1h PM2.5 forecasting."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn


class PM25BiLSTM(nn.Module):
    """Paper-specified stacked BiLSTM: BiLSTM(64) -> Dropout(0.3) -> BiLSTM(32) -> Dropout(0.3) -> Dense(1, L2=0.01)."""

    def __init__(
        self,
        input_shape: tuple[int, int],
        *,
        bilstm_1_units: int = 64,
        dropout_1: float = 0.3,
        bilstm_2_units: int = 32,
        dropout_2: float = 0.3,
        output_l2: float = 0.01,
    ) -> None:
        super().__init__()
        _, n_features = input_shape
        self.bilstm_2_units = int(bilstm_2_units)
        self.output_l2 = float(output_l2)

        self.bilstm1 = nn.LSTM(
            input_size=n_features,
            hidden_size=int(bilstm_1_units),
            bidirectional=True,
            batch_first=True,
        )
        self.drop1 = nn.Dropout(p=float(dropout_1))
        self.bilstm2 = nn.LSTM(
            input_size=2 * int(bilstm_1_units),
            hidden_size=self.bilstm_2_units,
            bidirectional=True,
            batch_first=True,
        )
        self.drop2 = nn.Dropout(p=float(dropout_2))
        self.fc_out = nn.Linear(2 * self.bilstm_2_units, 1)

    def l2_penalty(self) -> torch.Tensor:
        """Compute L2 weight regularization penalty on the output Dense layer."""
        return self.output_l2 * torch.sum(self.fc_out.weight ** 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, _ = self.bilstm1(x)
        h = self.drop1(h)
        h, _ = self.bilstm2(h)
        # Concatenate final forward state and final backward state (matching Keras Bidirectional)
        h_fwd = h[:, -1, : self.bilstm_2_units]
        h_bwd = h[:, 0, self.bilstm_2_units :]
        h_last = torch.cat([h_fwd, h_bwd], dim=-1)
        h_last = self.drop2(h_last)
        return self.fc_out(h_last)


def build_lstm(input_shape: tuple[int, int], config: dict[str, Any]) -> PM25BiLSTM:
    """Build the configured stacked BiLSTM model (paper-labelled 'LSTM')."""
    lstm_cfg = config.get("models", {}).get("lstm", {})
    return PM25BiLSTM(
        input_shape=input_shape,
        bilstm_1_units=int(lstm_cfg.get("bilstm_1_units", 64)),
        dropout_1=float(lstm_cfg.get("dropout_1", 0.3)),
        bilstm_2_units=int(lstm_cfg.get("bilstm_2_units", 32)),
        dropout_2=float(lstm_cfg.get("dropout_2", 0.3)),
        output_l2=float(lstm_cfg.get("output_l2", 0.01)),
    )
