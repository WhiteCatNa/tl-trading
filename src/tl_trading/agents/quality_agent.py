"""Quality / residual-momentum agent (AQR-ish building block without funding)."""

from __future__ import annotations

from typing import Any

import numpy as np
from loguru import logger

from tl_trading.agents.base import AgentRole, BaseAgent, MessageBus, SignalPacket
from tl_trading.config import AppConfig
from tl_trading.utils.math import project_market_neutral


def _safe_conf(x: np.ndarray) -> float:
    a = np.asarray(x, dtype=np.float64).reshape(-1)
    a = a[np.isfinite(a)]
    if a.size < 2:
        return 0.05
    s = float(np.std(a))
    if not np.isfinite(s) or s < 0:
        return 0.05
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
        # (name, signed_weight): magnitude = blend weight; sign = long(+) / short(−) factor
        # dd_48 is drawdown depth → higher is worse → negative sign.
        wanted = [
            ("ir_mom_24", 1.0),
            ("resid_mom_24", 0.9),
            ("neg_vol", 1.0),
            ("neg_gk_vol", 0.9),
            ("efficiency_24", 0.9),
            ("trend_consistency", 0.8),
            ("neg_amihud", 0.8),
            ("rel_str_24", 0.6),
            ("mom_24_ex1", 0.5),
            ("dd_48", -0.6),
            ("graph_resid", 0.5),
            ("pca_idio", 0.4),
            ("cojump_agree", 0.3),
            ("up_vol_share", 0.4),
            ("neg_vol_ratio", 0.5),
            ("trend_intensity", 0.4),
            ("breakout_48", 0.25),
            ("lower_wick", 0.3),
            ("vpt_mom_24", 0.35),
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
        wts = []
        for i, s in zip(self.idxs, self.signs):
            # Preserve signed weight magnitude (was wrongly reduced to ±1).
            parts.append(self.panel["features"][t, :, i].astype(np.float64) * float(s))
            wts.append(abs(float(s)))
        wts_a = np.asarray(wts, dtype=np.float64)
        wts_a = wts_a / (wts_a.sum() + 1e-12)
        scores = np.average(np.vstack(parts), axis=0, weights=wts_a)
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
