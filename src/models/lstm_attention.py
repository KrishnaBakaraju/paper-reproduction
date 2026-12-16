"""Member 4: Stacked BiLSTM with Attention (LSTM-AM) for 24h -> 1h PM2.5 forecasting.

NOTE on paper ambiguity: Table 7 lists BiLSTM(64) -> Attention -> Reshape(64) ->
BiLSTM(32) -> Dropout -> Dense(1), whereas the prose/diagram is less explicit.
This module implements ``variant="table7"`` as the documented default and supports
``variant="post_bilstm32"`` for sensitivity checks.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn


class TemporalAttention(nn.Module):
    """Additive temporal attention weighting sequence timesteps."""

    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.proj = nn.Linear(hidden_dim, hidden_dim)
        self.score = nn.Linear(hidden_dim, 1)

    def forward(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # h: (B, T, D)
        scores = self.score(torch.tanh(self.proj(h)))  # (B, T, 1)
        weights = torch.softmax(scores, dim=1)         # (B, T, 1)
        attended = h * weights                         # (B, T, D)
        return attended, weights


class PM25LSTMAM(nn.Module):
    """BiLSTM + Temporal Attention architecture supporting Table 7 and post-BiLSTM32 variants."""

    def __init__(
        self,
        input_shape: tuple[int, int],
        *,
        variant: str = "table7",
        bilstm_1_units: int = 64,
        attention_dim: int = 64,
        bilstm_2_units: int = 32,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        if variant not in ("table7", "post_bilstm32"):
            raise ValueError(f"Unsupported LSTM-AM variant={variant!r}; expected 'table7' or 'post_bilstm32'.")

        _, n_features = input_shape
        self.variant = variant
        self.bilstm_2_units = int(bilstm_2_units)

        self.bilstm1 = nn.LSTM(
            input_size=n_features,
            hidden_size=int(bilstm_1_units),
            bidirectional=True,
            batch_first=True,
        )

        if variant == "table7":
            self.attention = TemporalAttention(2 * int(bilstm_1_units))
            self.reshape_proj = nn.Linear(2 * int(bilstm_1_units), int(attention_dim))
            bilstm2_in = int(attention_dim)
        else:
            self.attention = TemporalAttention(2 * self.bilstm_2_units)
            self.reshape_proj = None
            bilstm2_in = 2 * int(bilstm_1_units)

        self.bilstm2 = nn.LSTM(
            input_size=bilstm2_in,
            hidden_size=self.bilstm_2_units,
            bidirectional=True,
            batch_first=True,
        )
        self.dropout = nn.Dropout(p=float(dropout))
        self.fc_out = nn.Linear(2 * self.bilstm_2_units, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, _ = self.bilstm1(x)  # (B, T, 2*bilstm1)
        if self.variant == "table7":
            h_att, _ = self.attention(h)
            h_seq = self.reshape_proj(h_att)  # (B, T, attention_dim=64)
            h2, _ = self.bilstm2(h_seq)
            h_fwd = h2[:, -1, : self.bilstm_2_units]
            h_bwd = h2[:, 0, self.bilstm_2_units :]
            rep = torch.cat([h_fwd, h_bwd], dim=-1)
        else:
            h2, _ = self.bilstm2(h)
            h_att, _ = self.attention(h2)
            rep = h_att.sum(dim=1)

        rep = self.dropout(rep)
        return self.fc_out(rep)


def build_lstm_attention(input_shape: tuple[int, int], config: dict[str, Any]) -> PM25LSTMAM:
    """Build the configured LSTM-AM model."""
    am_cfg = config.get("models", {}).get("lstm_am", {})
    return PM25LSTMAM(
        input_shape=input_shape,
        variant=str(am_cfg.get("variant", "table7")),
        bilstm_1_units=int(am_cfg.get("bilstm_1_units", 64)),
        attention_dim=int(am_cfg.get("attention_dim", 64)),
        bilstm_2_units=int(am_cfg.get("bilstm_2_units", 32)),
        dropout=float(am_cfg.get("dropout", 0.3)),
    )
