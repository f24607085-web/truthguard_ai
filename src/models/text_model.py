"""Compact Residual MLP for text misinformation classification."""

from __future__ import annotations

import torch
from torch import nn


class TextMisinformationMLP(nn.Module):
    def __init__(
        self,
        input_dim: int = 136,
        hidden_dims: tuple[int, int] = (128, 64),
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        h1, h2 = hidden_dims

        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, h1),
            nn.BatchNorm1d(h1),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.res_block = nn.Sequential(
            nn.Linear(h1, h1),
            nn.BatchNorm1d(h1),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(h1, h1),
            nn.BatchNorm1d(h1),
        )
        self.act = nn.GELU()
        self.classifier = nn.Sequential(
            nn.Linear(h1, h2),
            nn.BatchNorm1d(h2),
            nn.GELU(),
            nn.Dropout(dropout * 0.8),
            nn.Linear(h2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.input_proj(x)
        h = self.act(h + self.res_block(h))
        return self.classifier(h).squeeze(-1)

    @torch.no_grad()
    def predict_proba(self, x: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
        logits = self.forward(x) / max(temperature, 1e-4)
        return torch.sigmoid(logits)