"""Core neural pieces for cross-sectional LSTM-PPO."""

from __future__ import annotations

import torch
import torch.nn as nn
from gymnasium import spaces
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor


class SharedCrossSectionalExtractor(BaseFeaturesExtractor):
    """Shared per-asset encoder + attention pool over the cross-section.

    Observation layout (flat):
      market: (N * F)
      portfolio: (N + 3)  # weights, net, gross, drawdown

    This matches Multi-Agent Path A: temporal structure is left to RecurrentPPO LSTM;
    this extractor focuses on **cross-sectional relative structure**, which is the
    core of the market-neutral book.
    """

    def __init__(
        self,
        observation_space: spaces.Box,
        n_assets: int,
        n_features: int,
        hidden: int = 64,
        attn_hidden: int = 32,
    ) -> None:
        self.n_assets = int(n_assets)
        self.n_features = int(n_features)
        self.port_dim = self.n_assets + 3
        # pooled CS embedding + portfolio state
        features_dim = hidden + self.port_dim
        super().__init__(observation_space, features_dim=features_dim)

        self.asset_mlp = nn.Sequential(
            nn.Linear(self.n_features, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
        )
        # attention score over assets (query from mean embedding)
        self.attn = nn.Sequential(
            nn.Linear(hidden, attn_hidden),
            nn.Tanh(),
            nn.Linear(attn_hidden, 1),
        )

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        # (B, N*F + N + 3)
        b = observations.shape[0]
        market = observations[:, : self.n_assets * self.n_features]
        port = observations[:, self.n_assets * self.n_features :]
        x = market.view(b, self.n_assets, self.n_features)
        enc = self.asset_mlp(x)  # (B, N, H)
        scores = self.attn(enc).squeeze(-1)  # (B, N)
        weights = torch.softmax(scores, dim=-1).unsqueeze(-1)  # (B, N, 1)
        pooled = (enc * weights).sum(dim=1)  # (B, H)
        return torch.cat([pooled, port], dim=1)


class DualHeadHint(nn.Module):
    """Optional utility: project CS embedding to long/short scores (research only)."""

    def __init__(self, hidden: int, n_assets: int) -> None:
        super().__init__()
        self.long_head = nn.Linear(hidden, n_assets)
        self.short_head = nn.Linear(hidden, n_assets)

    def forward(self, pooled: torch.Tensor) -> torch.Tensor:
        return self.long_head(pooled) - self.short_head(pooled)
