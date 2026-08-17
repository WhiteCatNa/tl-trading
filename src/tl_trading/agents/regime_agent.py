"""RegimeAgent — market state detection to modulate Meta prior."""

from __future__ import annotations

from typing import Any

import numpy as np
from loguru import logger

from tl_trading.agents.base import AgentRole, BaseAgent, MessageBus


class RegimeAgent(BaseAgent):
    """Classify regime from cross-sectional dispersion + avg |return|.

    States:
      - trend: high medium-momentum dispersion → boost momentum & rl
      - chop: low trend → boost mean_reversion
      - stress: high vol → boost quality/liquidity proxies, cut aggressive momentum
    """

    role = AgentRole.ORCHESTRATOR  # utility role; name distinguishes it

    def __init__(self, bus: MessageBus | None = None, lookback: int = 24) -> None:
        super().__init__(name="regime", bus=bus)
        self.lookback = lookback
        self.panel: dict | None = None
        self.feat_idx_ret = 0
        self.feat_idx_vol = 1
        self.last_state = "trend"
        self.last_scales: dict[str, float] = {}

    def setup(self, context: dict[str, Any]) -> None:
        self.panel = context["panel"]
        names = context.get("feature_names") or self.panel["feature_names"]
        # prefer medium momentum; fall back through renamed/legacy fields
        for cand in ("mom_24", "mom_24_ex1", "resid_mom_24", "ret_24", "mom_6", "ret_1"):
            if cand in names:
                self.feat_idx_ret = names.index(cand)
                break
        else:
            self.feat_idx_ret = 0
        for cand in ("vol_24", "dvol_24", "neg_vol"):
            if cand in names:
                self.feat_idx_vol = names.index(cand)
                break
        else:
            self.feat_idx_vol = min(3, max(0, len(names) - 1))
        logger.info(
            "[RegimeAgent] mom={} vol={} names_hint={}",
            names[self.feat_idx_ret] if names else "?",
            names[self.feat_idx_vol] if names else "?",
            (names[:6] if names else []),
        )

    def detect(self, t: int) -> tuple[str, dict[str, float]]:
        assert self.panel is not None
        t0 = max(0, t - self.lookback + 1)
        # CS std of medium momentum as trend strength
        mom = self.panel["features"][t0 : t + 1, :, self.feat_idx_ret]
        vol = self.panel["features"][t0 : t + 1, :, self.feat_idx_vol]
        trend_strength = float(np.mean(np.std(mom, axis=1)))
        vol_level = float(np.mean(np.abs(vol)))

        # simple thresholds on z-scored features (already CS scaled, use absolute)
        if vol_level > 1.1:
            state = "stress"
            scales = {
                "momentum": 0.7,
                "mean_reversion": 0.9,
                "volatility": 1.30,
                "quality": 1.35,
                "funding": 0.5,
                "rl": 0.85,
            }
        elif trend_strength > 0.85:
            state = "trend"
            scales = {
                "momentum": 1.35,
                "mean_reversion": 0.65,
                "volatility": 0.80,
                "quality": 1.0,
                "funding": 0.7,
                "rl": 1.15,
            }
        else:
            state = "chop"
            scales = {
                "momentum": 0.75,
                "mean_reversion": 1.35,
                "volatility": 1.05,
                "quality": 1.1,
                "funding": 0.8,
                "rl": 0.95,
            }

        self.last_state = state
        self.last_scales = scales
        self.publish(
            "regime.state",
            {"state": state, "scales": scales, "trend_strength": trend_strength, "vol_level": vol_level, "t": t},
        )
        return state, scales
