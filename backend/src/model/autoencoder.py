"""LSTM autoencoder for CICIDS-2017 flow sequences.

Architecture (matches the project spec):

    Encoder:   LSTM(input_dim -> 128) -> LSTM(128 -> 64) -> Linear(64 -> 32) = z
    Decoder:   Linear(32 -> 64) -> repeat(T) -> LSTM(64 -> 64)
                                            -> LSTM(64 -> 128)
                                            -> Linear(128 -> input_dim)

Reconstruction loss: MSE.
Autoencoder is trained on BENIGN sequences only; anomalies are detected
at inference by reconstruction error > threshold (Stage 5).

All architecture knobs come from the YAML config — see
`backend/configs/default.yaml` under `model:`.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence

import torch
import torch.nn as nn


@dataclass
class AEConfig:
    input_dim: int = 78
    lstm_hidden: Sequence[int] = (128, 64)
    latent_dim: int = 32
    dropout: float = 0.1

    @classmethod
    def from_dict(cls, d: dict) -> "AEConfig":
        return cls(
            input_dim=int(d.get("input_dim", 78)),
            lstm_hidden=tuple(d.get("lstm_hidden", [128, 64])),
            latent_dim=int(d.get("latent_dim", 32)),
            dropout=float(d.get("dropout", 0.1)),
        )


class _StackedLSTM(nn.Module):
    """Sequence of uni-directional LSTMs with explicit hidden sizes.

    We use separate `nn.LSTM` modules (one per layer) rather than
    `num_layers=` so Opacus's GradSampleModule can instrument each layer
    cleanly and the hidden sizes per layer are free to differ.
    """
    def __init__(self, input_dim: int, hidden_sizes: Sequence[int], dropout: float):
        super().__init__()
        sizes = [input_dim, *hidden_sizes]
        self.layers = nn.ModuleList([
            nn.LSTM(sizes[i], sizes[i + 1], batch_first=True)
            for i in range(len(hidden_sizes))
        ])
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, F_in) -> (B, T, hidden_sizes[-1])
        for lstm in self.layers:
            x, _ = lstm(x)
            x = self.dropout(x)
        return x


class LSTMAutoencoder(nn.Module):
    """78-feature flow autoencoder with a 32-dim latent bottleneck."""

    def __init__(self, cfg: AEConfig):
        super().__init__()
        self.cfg = cfg

        # -------- encoder --------
        self.encoder_lstms = _StackedLSTM(
            input_dim=cfg.input_dim,
            hidden_sizes=cfg.lstm_hidden,
            dropout=cfg.dropout,
        )
        enc_last = cfg.lstm_hidden[-1]
        self.to_latent = nn.Linear(enc_last, cfg.latent_dim)

        # -------- decoder (mirror) --------
        dec_sizes: List[int] = list(reversed(cfg.lstm_hidden))   # e.g. [64, 128]
        self.from_latent = nn.Linear(cfg.latent_dim, dec_sizes[0])
        self.decoder_lstms = _StackedLSTM(
            input_dim=dec_sizes[0],
            hidden_sizes=dec_sizes,                              # [64, 128]
            dropout=cfg.dropout,
        )
        self.to_out = nn.Linear(dec_sizes[-1], cfg.input_dim)

    # ------------------------------------------------------------------
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, T, F_in) -> z: (B, latent_dim) from the last timestep."""
        h = self.encoder_lstms(x)           # (B, T, enc_last)
        z = self.to_latent(h[:, -1, :])     # last timestep
        return z

    def decode(self, z: torch.Tensor, seq_len: int) -> torch.Tensor:
        """z: (B, latent_dim) -> (B, T, F_in). The latent is tiled across T."""
        # Tile the latent vector across the time axis and run the decoder LSTMs.
        h0 = self.from_latent(z)                                # (B, dec0)
        h0_seq = h0.unsqueeze(1).expand(-1, seq_len, -1)         # (B, T, dec0)
        h = self.decoder_lstms(h0_seq)                           # (B, T, dec_last)
        return self.to_out(h)                                    # (B, T, F_in)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.encode(x)
        return self.decode(z, seq_len=x.size(1))

    # ------------------------------------------------------------------
    @staticmethod
    def reconstruction_error(x: torch.Tensor, x_hat: torch.Tensor) -> torch.Tensor:
        """Per-sample MSE across (T, F). Returns shape (B,)."""
        return ((x - x_hat) ** 2).mean(dim=(1, 2))
