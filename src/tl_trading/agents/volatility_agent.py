"""Volatility/event proxy signal for the composite strategy."""

from __future__ import annotations

from typing import Any

import numpy as np
from loguru import logger

from tl_trading.agents.base import AgentRole, BaseAgent, MessageBus, SignalPacket
from tl_trading.config import AppConfig
from tl_trading.agents.signals import _safe_conf
from tl_trading.utils.math import project_market_neutral


class VolatilityAgent(BaseAgent):
    """Trade cross-sectional volatility dislocations with defensive scaling.

    This is an exchange-perpetual volatility proxy, not an options seller. It
    uses only features available at t and explicitly reports that limitation.
    """

    role = AgentRole.VOLATILITY

    def __init__(self, cfg: AppConfig, bus: MessageBus | None = None, target_gross: float | None = None) -> None:
        super().__init__(bus=bus)
        self.cfg = cfg
        self.target_gross = target_gross if target_gross is not None else cfg.target_gross
        self.panel: dict[str, Any] | None = None
        self._vol_idx: int | None = None
        self._shock_idx: int | None = None

    def setup(self, context: dict[str, Any]) -> None:
        self.panel = context["panel"]
        names = context.get("feature_names") or self.panel["feature_names"]
        self._vol_idx = names.index("vol_24") if "vol_24" in names else None
        self._shock_idx = names.index("ret_1") if "ret_1" in names else None
        logger.info("[VolatilityAgent] vol_idx={} shock_idx={} mode=perpetual-vol-proxy", self._vol_idx, self._shock_idx)

    def generate(self, t: int) -> SignalPacket:
        assert self.panel is not None
        n = self.panel["features"].shape[1]
        if self._vol_idx is None:
            scores = np.zeros(n, dtype=np.float64)
        else:
            vol = self.panel["features"][t, :, self._vol_idx].astype(np.float64)
            scores = -vol  # long relatively calm names, short volatility spikes
            if self._shock_idx is not None:
                shock = self.panel["features"][t, :, self._shock_idx].astype(np.float64)
                scores = scores - 0.25 * np.abs(shock)
        scores = np.where(np.isfinite(scores), scores, 0.0)
        weights = project_market_neutral(scores, target_gross=self.target_gross)
        return SignalPacket(
            agent=self.name,
            scores=scores,
            weights=weights,
            confidence=_safe_conf(scores),
            meta={"mode": "perpetual-vol-proxy", "options_seller": False, "causal": True},
        )
