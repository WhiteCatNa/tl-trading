"""Quality / residual-momentum agent (AQR-ish building block without funding)."""

from __future__ import annotations

from typing import Any

import numpy as np
from loguru import logger

from tl_trading.agents.base import AgentRole, BaseAgent, MessageBus, SignalPacket
from tl_trading.config import AppConfig
from tl_trading.utils.math import project_market_neutral


def _safe_conf(x: np.ndarray) -> float:
    s = float(np.std(x))
    return float(np.clip(s / (s + 0.5), 0.05, 1.0))


class QualityFactorAgent(BaseAgent):
    """
    Composite long quality / short junk:
      + residual momentum, trend consistency, neg vol, neg amihud, rel strength
    """

    role = AgentRole.QUALITY

    def __init__(self, cfg: AppConfig, bus: MessageBus | None = None) -> None:
        super().__init__(name="quality", bus=bus)
        self.cfg = cfg
        self.panel: dict | None = None
        self.idxs: list[int] = []
        self.signs: list[float] = []

    def setup(self, context: dict[str, Any]) -> None:
        self.panel = context["panel"]
        names = context.get("feature_names") or self.panel["feature_names"]
        # (name, sign) — + means higher is better to long
        wanted = [
            ("resid_mom_24", 1.0),
            ("resid_mom_72", 1.0),
            ("trend_consistency", 1.0),
            ("neg_vol", 1.0),
            ("neg_amihud", 1.0),
            ("rel_str_24", 1.0),
            ("mom_24_ex1", 1.0),
            ("dd_48", 1.0),
            ("graph_resid", 1.0),
            ("pca_idio", 1.0),
            ("cojump_agree", 1.0),
        ]
        self.idxs, self.signs = [], []
        for n, s in wanted:
            if n in names:
                self.idxs.append(names.index(n))
                self.signs.append(s)
        if not self.idxs:
            self.idxs = [0]
            self.signs = [1.0]
        logger.info("[QualityFactorAgent] using {} channels", len(self.idxs))

    def generate(self, t: int) -> SignalPacket:
        assert self.panel is not None
        parts = []
        for i, s in zip(self.idxs, self.signs):
            parts.append(s * self.panel["features"][t, :, i].astype(np.float64))
        scores = np.mean(np.vstack(parts), axis=0)
        w = project_market_neutral(scores, target_gross=self.cfg.target_gross)
        conf = _safe_conf(scores)
        pkt = SignalPacket(
            agent=self.name,
            scores=scores,
            weights=w,
            confidence=conf,
            meta={"n_factors": len(self.idxs)},
        )
        self.publish("signal.quality", pkt.to_dict())
        return pkt
