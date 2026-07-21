"""Core neural pieces for cross-sectional LSTM-PPO (+ CNN)."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
from gymnasium import spaces
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor


class SharedCrossSectionalExtractor(BaseFeaturesExtractor):
    """Shared per-asset encoder + attention pool over the cross-section.

    Observation layout (flat):
      market: (N * F)
      portfolio: (N + 3)  # weights, net, gross, drawdown

    Temporal structure is left to RecurrentPPO LSTM; this extractor focuses on
    **cross-sectional relative structure**.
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
        features_dim = hidden + self.port_dim
        super().__init__(observation_space, features_dim=features_dim)

        self.asset_mlp = nn.Sequential(
            nn.Linear(self.n_features, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
        )
        self.attn = nn.Sequential(
            nn.Linear(hidden, attn_hidden),
            nn.Tanh(),
            nn.Linear(attn_hidden, 1),
        )
        self._last_attn: torch.Tensor | None = None
        self._last_enc: torch.Tensor | None = None

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        b = observations.shape[0]
        market = observations[:, : self.n_assets * self.n_features]
        port = observations[:, self.n_assets * self.n_features :]
        x = market.view(b, self.n_assets, self.n_features)
        enc = self.asset_mlp(x)
        scores = self.attn(enc).squeeze(-1)
        weights = torch.softmax(scores, dim=-1).unsqueeze(-1)
        pooled = (enc * weights).sum(dim=1)
        self._last_attn = weights.detach()
        self._last_enc = enc.detach()
        return torch.cat([pooled, port], dim=1)

    def get_attention(self) -> torch.Tensor | None:
        return self._last_attn


class CNNCrossSectionalExtractor(BaseFeaturesExtractor):
    """CNN over the asset×feature map + attention pool.

    Pipeline (Path A, RecurrentPPO-compatible):
      flat obs → (B, N, F)
        → per-asset feature MLP/CNN stem
        → 1D CNN along the asset axis (local CS mixing)
        → attention pool over assets
        → concat portfolio state
      → features for LSTM-PPO policy/value heads

    Intermediate tensors are cached for feature-process visualization.
    """

    def __init__(
        self,
        observation_space: spaces.Box,
        n_assets: int,
        n_features: int,
        hidden: int = 64,
        attn_hidden: int = 32,
        cnn_channels: int = 64,
        kernel_size: int = 3,
    ) -> None:
        self.n_assets = int(n_assets)
        self.n_features = int(n_features)
        self.port_dim = self.n_assets + 3
        self.hidden = int(hidden)
        features_dim = hidden + self.port_dim
        super().__init__(observation_space, features_dim=features_dim)

        pad = int(kernel_size) // 2
        # Feature stem: project F → hidden per asset
        self.feature_stem = nn.Sequential(
            nn.Linear(self.n_features, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
        )
        # Cross-section CNN: channels = hidden, length = N (assets)
        self.cs_cnn = nn.Sequential(
            nn.Conv1d(hidden, cnn_channels, kernel_size=kernel_size, padding=pad),
            nn.GELU(),
            nn.Conv1d(cnn_channels, hidden, kernel_size=kernel_size, padding=pad),
            nn.GELU(),
        )
        self.asset_norm = nn.LayerNorm(hidden)
        self.attn = nn.Sequential(
            nn.Linear(hidden, attn_hidden),
            nn.Tanh(),
            nn.Linear(attn_hidden, 1),
        )

        # viz caches
        self._last_market: torch.Tensor | None = None
        self._last_stem: torch.Tensor | None = None
        self._last_cnn: torch.Tensor | None = None
        self._last_attn: torch.Tensor | None = None
        self._last_pooled: torch.Tensor | None = None

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        b = observations.shape[0]
        market = observations[:, : self.n_assets * self.n_features]
        port = observations[:, self.n_assets * self.n_features :]
        x = market.view(b, self.n_assets, self.n_features)  # (B, N, F)

        stem = self.feature_stem(x)  # (B, N, H)
        # Conv1d expects (B, C, L) with L = assets
        cnn_in = stem.transpose(1, 2)  # (B, H, N)
        cnn_out = self.cs_cnn(cnn_in).transpose(1, 2)  # (B, N, H)
        enc = self.asset_norm(stem + cnn_out)  # residual CS mixing

        scores = self.attn(enc).squeeze(-1)  # (B, N)
        weights = torch.softmax(scores, dim=-1).unsqueeze(-1)
        pooled = (enc * weights).sum(dim=1)  # (B, H)

        self._last_market = x.detach()
        self._last_stem = stem.detach()
        self._last_cnn = enc.detach()
        self._last_attn = weights.detach()
        self._last_pooled = pooled.detach()
        return torch.cat([pooled, port], dim=1)

    def get_attention(self) -> torch.Tensor | None:
        return self._last_attn

    def get_viz_bundle(self) -> dict[str, Any]:
        """Detach intermediate maps for offline visualization."""
        out: dict[str, Any] = {}
        if self._last_market is not None:
            out["market"] = self._last_market.cpu().numpy()
        if self._last_stem is not None:
            out["stem"] = self._last_stem.cpu().numpy()
        if self._last_cnn is not None:
            out["cnn_enc"] = self._last_cnn.cpu().numpy()
        if self._last_attn is not None:
            out["attn"] = self._last_attn.cpu().numpy()
        if self._last_pooled is not None:
            out["pooled"] = self._last_pooled.cpu().numpy()
        return out


class DualHeadHint(nn.Module):
    """Optional utility: project CS embedding to long/short scores (research only)."""

    def __init__(self, hidden: int, n_assets: int) -> None:
        super().__init__()
        self.long_head = nn.Linear(hidden, n_assets)
        self.short_head = nn.Linear(hidden, n_assets)

    def forward(self, pooled: torch.Tensor) -> torch.Tensor:
        return self.long_head(pooled) - self.short_head(pooled)


def build_features_extractor_kwargs(
    kind: str,
    n_assets: int,
    n_features: int,
    hidden: int = 64,
    attn_hidden: int = 32,
    cnn_channels: int = 64,
) -> tuple[type[BaseFeaturesExtractor], dict[str, Any]]:
    """Factory for trainer / scripts."""
    kind = (kind or "attn").lower()
    if kind in ("cnn", "cnn_cs", "lstm_ppo_cnn"):
        return CNNCrossSectionalExtractor, dict(
            n_assets=n_assets,
            n_features=n_features,
            hidden=hidden,
            attn_hidden=attn_hidden,
            cnn_channels=cnn_channels,
        )
    return SharedCrossSectionalExtractor, dict(
        n_assets=n_assets,
        n_features=n_features,
        hidden=hidden,
        attn_hidden=attn_hidden,
    )
