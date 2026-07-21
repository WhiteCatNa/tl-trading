"""MetaAgent — blends multi-strategy signals with diversity + adaptive performance."""

from __future__ import annotations

from typing import Any

import numpy as np
from loguru import logger

from tl_trading.agents.base import AgentRole, BaseAgent, MessageBus, PortfolioDecision, SignalPacket
from tl_trading.config import AppConfig
from tl_trading.utils.math import (
    diversity_adjusted_weights,
    gate_rebalance,
    project_market_neutral,
    shrink_to_equal,
    smooth_weights,
)


class MetaAgent(BaseAgent):
    """
    Combines SignalPackets with:
      1) static prior weights
      2) signal confidence
      3) optional adaptive EWMA performance
      4) correlation / diversity penalty across agent portfolios
      5) optional shrink-to-equal for stability
    """

    role = AgentRole.META

    def __init__(
        self,
        cfg: AppConfig,
        bus: MessageBus | None = None,
        prior: dict[str, float] | None = None,
        adaptive: bool = True,
        ewma_halflife: float = 50.0,
        min_agent_weight: float = 0.05,
        corr_penalty: float = 0.65,
        shrink: float = 0.0,
        rebalance_alpha: float = 0.20,
        min_rebalance_l1: float = 0.10,
    ) -> None:
        super().__init__(bus=bus)
        self.cfg = cfg
        self.prior = prior or {
            "momentum": 0.40,
            "mean_reversion": 0.05,  # high-turnover short-rev is cost toxic at 1H
            "quality": 0.25,
            "rl": 0.30,
            "funding": 0.0,
        }
        self.adaptive = adaptive
        self.ewma_halflife = ewma_halflife
        self.min_agent_weight = min_agent_weight
        self.corr_penalty = float(corr_penalty)
        self.shrink = float(shrink)
        # Cost control: without this, hourly full rebalance kills CS alpha (see diagnosis)
        self.rebalance_alpha = float(rebalance_alpha)
        self.min_rebalance_l1 = float(min_rebalance_l1)
        self._perf_ewma: dict[str, float] = {k: 0.0 for k in self.prior}
        self._alpha = 1.0 - np.exp(-np.log(2) / max(ewma_halflife, 1.0))
        self._last_signals: dict[str, SignalPacket] = {}
        self._history_agent_w: list[dict[str, float]] = []
        self._prev_weights: np.ndarray | None = None
        self.regime_scale: dict[str, float] = {}

    def setup(self, context: dict[str, Any]) -> None:
        if "agent_prior" in context and context["agent_prior"]:
            self.prior.update(context["agent_prior"])
        self.corr_penalty = float(context.get("corr_penalty", self.corr_penalty))
        self.shrink = float(context.get("meta_shrink", self.shrink))
        self.rebalance_alpha = float(context.get("rebalance_alpha", self.rebalance_alpha))
        self.min_rebalance_l1 = float(context.get("min_rebalance_l1", self.min_rebalance_l1))
        self._prev_weights = None
        logger.info(
            "[MetaAgent] prior={} adaptive={} corr_penalty={} shrink={} rebal_α={} min_L1={}",
            self.prior,
            self.adaptive,
            self.corr_penalty,
            self.shrink,
            self.rebalance_alpha,
            self.min_rebalance_l1,
        )

    def set_regime_scales(self, scales: dict[str, float]) -> None:
        """RegimeAgent multiplies prior per agent (e.g. {'momentum': 1.2, 'mean_reversion': 0.7})."""
        self.regime_scale = {k: float(v) for k, v in scales.items()}

    def update_performance(self, agent_name: str, step_pnl: float) -> None:
        prev = self._perf_ewma.get(agent_name, 0.0)
        self._perf_ewma[agent_name] = (1 - self._alpha) * prev + self._alpha * float(step_pnl)

    def _blend_weights(self, signals: dict[str, SignalPacket]) -> dict[str, float]:
        raw: dict[str, float] = {}
        wmat: dict[str, np.ndarray] = {}
        for name, pkt in signals.items():
            if not np.any(np.abs(pkt.weights) > 1e-12) and pkt.confidence <= 0:
                continue
            prior = self.prior.get(name, 0.1) * self.regime_scale.get(name, 1.0)
            conf = max(float(pkt.confidence), 1e-3)
            perf = self._perf_ewma.get(name, 0.0)
            perf_mult = 1.0 + np.tanh(perf * 50.0)
            if not self.adaptive:
                perf_mult = 1.0
            raw[name] = max(prior * conf * perf_mult, self.min_agent_weight * max(prior, 0.05))
            wmat[name] = pkt.weights.astype(np.float64)

        if self.corr_penalty > 0 and len(wmat) >= 2:
            return diversity_adjusted_weights(raw, wmat, corr_penalty=self.corr_penalty)

        total = sum(raw.values())
        if total <= 1e-12:
            n = max(len(signals), 1)
            return {k: 1.0 / n for k in signals}
        return {k: v / total for k, v in raw.items()}

    def combine(self, signals: dict[str, SignalPacket], target_gross: float | None = None) -> PortfolioDecision:
        if not signals:
            n = 0
            if self._last_signals:
                n = next(iter(self._last_signals.values())).weights.shape[0]
            if n <= 0:
                # prefer configured universe length only as last resort
                n = self.cfg.n_assets or 1
            z = np.zeros(n, dtype=np.float64)
            return PortfolioDecision(
                weights=z, gross=0.0, net=0.0, allowed=True, reasons=["no signals"], agent_weights={}
            )

        n = next(iter(signals.values())).weights.shape[0]
        agent_w = self._blend_weights(signals)
        blended = np.zeros(n, dtype=np.float64)
        for name, pkt in signals.items():
            blended += agent_w.get(name, 0.0) * pkt.weights.astype(np.float64)

        gross_cap = float(target_gross if target_gross is not None else self.cfg.target_gross)
        weights = project_market_neutral(blended, target_gross=gross_cap)
        if self.shrink > 0:
            weights = project_market_neutral(
                shrink_to_equal(weights, intensity=self.shrink),
                target_gross=gross_cap,
            )

        # Cost-aware book: smooth + skip micro rebalances (critical for 1H CS profitability)
        prev = self._prev_weights
        if prev is None or prev.shape != weights.shape:
            prev = np.zeros_like(weights)
        if self.rebalance_alpha < 1.0 - 1e-12:
            weights = smooth_weights(
                prev, weights, alpha=self.rebalance_alpha, target_gross=gross_cap
            )
        if self.min_rebalance_l1 > 0:
            weights = gate_rebalance(
                prev, weights, min_l1=self.min_rebalance_l1, target_gross=gross_cap
            )
        self._prev_weights = weights.copy()

        decision = PortfolioDecision(
            weights=weights,
            gross=float(np.sum(np.abs(weights))),
            net=float(np.sum(weights)),
            allowed=True,
            reasons=[],
            agent_weights=agent_w,
            signals={k: v.to_dict() for k, v in signals.items()},
            risk_scale=1.0,
        )
        self._last_signals = signals
        self._history_agent_w.append(dict(agent_w))
        self.publish(
            "meta.decision",
            {
                "agent_weights": agent_w,
                "gross": decision.gross,
                "net": decision.net,
                "regime_scale": self.regime_scale,
                "perf_ewma": dict(self._perf_ewma),
                "turnover_vs_prev": float(np.sum(np.abs(weights - prev))),
            },
        )
        return decision

    def attribution(self, realized_ret: np.ndarray) -> dict[str, float]:
        out: dict[str, float] = {}
        for name, pkt in self._last_signals.items():
            out[name] = float(np.sum(pkt.weights * realized_ret))
            self.update_performance(name, out[name])
        return out

    def agent_weight_history(self) -> list[dict[str, float]]:
        return list(self._history_agent_w)

    def reset_state(self) -> None:
        """Clear adaptive state between backtest runs."""
        self._history_agent_w = []
        self._perf_ewma = {k: 0.0 for k in self.prior}
        self.regime_scale = {}
        self._last_signals = {}
        self._prev_weights = None
