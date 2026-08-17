"""MetaAgent — blends multi-strategy signals with diversity + return-driven dynamics."""

from __future__ import annotations

from collections import deque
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

# Agents whose mix is driven hard by recent PnL (user request)
_DYNAMIC_AGENTS = ("momentum", "quality", "mean_reversion", "volatility")


class MetaAgent(BaseAgent):
    """
    Combines SignalPackets with:
      1) static prior weights
      2) signal confidence
      3) adaptive EWMA + rolling-window return scores (dynamic mix)
      4) correlation / diversity penalty across agent portfolios
      5) cost-aware smooth + gated rebalance
    """

    role = AgentRole.META

    def __init__(
        self,
        cfg: AppConfig,
        bus: MessageBus | None = None,
        prior: dict[str, float] | None = None,
        adaptive: bool = True,
        ewma_halflife: float = 36.0,
        min_agent_weight: float = 0.03,
        corr_penalty: float = 0.0,
        shrink: float = 0.0,
        rebalance_alpha: float = 0.18,
        min_rebalance_l1: float = 0.20,
        dynamic_mix: bool = False,
        dyn_window: int = 72,
        dyn_temperature: float = 4.0,
        dyn_floor: float = 0.04,
        dyn_ceil: float = 0.50,
    ) -> None:
        super().__init__(bus=bus)
        self.cfg = cfg
        # Default prior = pure momentum book (agents.yaml / goal scan)
        self.prior = prior or {
            "momentum": 1.0,
            "quality": 0.0,
            "mean_reversion": 0.0,
            "volatility": 0.0,
            "rl": 0.0,
            "funding": 0.0,
        }
        self.adaptive = adaptive
        self.dynamic_mix = dynamic_mix
        self.ewma_halflife = ewma_halflife
        self.min_agent_weight = min_agent_weight
        self.corr_penalty = float(corr_penalty)
        self.shrink = float(shrink)
        self.rebalance_alpha = float(rebalance_alpha)
        self.min_rebalance_l1 = float(min_rebalance_l1)
        self.dyn_window = int(dyn_window)
        self.dyn_temperature = float(dyn_temperature)
        self.dyn_floor = float(dyn_floor)
        self.dyn_ceil = float(dyn_ceil)
        self.max_agent_weight = 0.40

        self._perf_ewma: dict[str, float] = {k: 0.0 for k in self.prior}
        self._alpha = 1.0 - np.exp(-np.log(2) / max(ewma_halflife, 1.0))
        self._pnl_hist: dict[str, deque[float]] = {
            k: deque(maxlen=max(self.dyn_window, 8)) for k in self.prior
        }
        self._last_signals: dict[str, SignalPacket] = {}
        self._history_agent_w: list[dict[str, float]] = []
        self._prev_weights: np.ndarray | None = None
        self.regime_scale: dict[str, float] = {}
        self._last_dyn_prior: dict[str, float] = {}

    def setup(self, context: dict[str, Any]) -> None:
        if "agent_prior" in context and context["agent_prior"]:
            self.prior.update(context["agent_prior"])
        self.corr_penalty = float(context.get("corr_penalty", self.corr_penalty))
        self.shrink = float(context.get("meta_shrink", self.shrink))
        self.rebalance_alpha = float(context.get("rebalance_alpha", self.rebalance_alpha))
        self.min_rebalance_l1 = float(context.get("min_rebalance_l1", self.min_rebalance_l1))
        self.dynamic_mix = bool(context.get("dynamic_mix", self.dynamic_mix))
        self.dyn_window = int(context.get("dyn_window", self.dyn_window))
        self.dyn_temperature = float(context.get("dyn_temperature", self.dyn_temperature))
        self.dyn_floor = float(context.get("dyn_floor", self.dyn_floor))
        self.dyn_ceil = float(context.get("dyn_ceil", self.dyn_ceil))
        for k in self.prior:
            self._pnl_hist.setdefault(k, deque(maxlen=max(self.dyn_window, 8)))
            self._pnl_hist[k] = deque(self._pnl_hist[k], maxlen=max(self.dyn_window, 8))
        self._prev_weights = None
        logger.info(
            "[MetaAgent] prior={} adaptive={} dynamic_mix={} win={} τ={} rebal_α={} min_L1={}",
            self.prior,
            self.adaptive,
            self.dynamic_mix,
            self.dyn_window,
            self.dyn_temperature,
            self.rebalance_alpha,
            self.min_rebalance_l1,
        )

    def set_regime_scales(self, scales: dict[str, float]) -> None:
        self.regime_scale = {k: float(v) for k, v in scales.items()}

    def update_performance(self, agent_name: str, step_pnl: float) -> None:
        pnl = float(step_pnl)
        prev = self._perf_ewma.get(agent_name, 0.0)
        self._perf_ewma[agent_name] = (1 - self._alpha) * prev + self._alpha * pnl
        if agent_name not in self._pnl_hist:
            self._pnl_hist[agent_name] = deque(maxlen=max(self.dyn_window, 8))
        self._pnl_hist[agent_name].append(pnl)

    def _rolling_score(self, name: str) -> float:
        """Score recent agent PnL net of a turnover tax (cost-aware ranking)."""
        hist = list(self._pnl_hist.get(name, []))
        if not hist:
            return 0.0
        arr = np.asarray(hist, dtype=np.float64)
        s = float(arr.sum())
        sd = float(arr.std(ddof=1)) if len(arr) >= 4 else 0.0
        sharpe_like = float(arr.mean() / (sd + 1e-8)) if sd > 1e-10 else 0.0
        # tax high-churn agents: use ewma of |step pnl| instability as proxy when
        # weight-path turnover not stored; negative total already hurts
        churn_proxy = float(np.mean(np.abs(arr - arr.mean()))) if len(arr) >= 4 else 0.0
        # tax high-churn agents; mean_reversion most toxic at 1H
        tax = 0.55 if name == "mean_reversion" else (0.25 if name == "rl" else 0.12)
        return s + 0.20 * sharpe_like - tax * churn_proxy * len(arr)

    def _dynamic_prior_scales(self) -> dict[str, float]:
        """
        Renormalize momentum / quality / mean_reversion mix from recent returns.

        Softmax on rolling scores with floor/ceil so one agent cannot monopolize.
        Other agents (rl, funding) keep base prior scale = 1.0.
        """
        scales = {k: 1.0 for k in self.prior}
        if not self.dynamic_mix or not self.adaptive:
            return scales

        names = [n for n in _DYNAMIC_AGENTS if n in self.prior and self.prior.get(n, 0) > 0]
        if len(names) < 2:
            return scales

        scores = np.array([self._rolling_score(n) for n in names], dtype=np.float64)
        # center for numerical stability
        scores = scores - scores.max()
        ex = np.exp(self.dyn_temperature * scores)
        if not np.isfinite(ex).all() or ex.sum() < 1e-12:
            return scales
        probs = ex / ex.sum()

        # map softmax mass back onto original prior mass of the dynamic trio
        base_mass = sum(float(self.prior.get(n, 0.0)) for n in names)
        if base_mass <= 1e-12:
            return scales

        # desired absolute prior for each dynamic agent
        desired = {n: float(probs[i]) * base_mass for i, n in enumerate(names)}
        # clamp and renormalize within trio
        for n in names:
            desired[n] = float(np.clip(desired[n], self.dyn_floor * base_mass, self.dyn_ceil * base_mass))
        s = sum(desired.values())
        if s > 1e-12:
            for n in names:
                desired[n] *= base_mass / s

        for n in names:
            base = float(self.prior.get(n, 0.0))
            scales[n] = (desired[n] / base) if base > 1e-12 else 1.0

        self._last_dyn_prior = {
            n: float(self.prior.get(n, 0.0)) * scales[n] * self.regime_scale.get(n, 1.0) for n in names
        }
        return scales

    def _cap_agent_weights(self, weights: dict[str, float]) -> dict[str, float]:
        if not weights:
            return {}
        weights = {k: max(float(v), 0.0) for k, v in weights.items()}
        total = sum(weights.values())
        if total <= 1e-12:
            return {}
        weights = {k: v / total for k, v in weights.items()}
        if len(weights) < 3:
            return weights
        for _ in range(len(weights) + 1):
            over = [k for k, v in weights.items() if v > self.max_agent_weight]
            if not over:
                break
            excess = sum(weights[k] - self.max_agent_weight for k in over)
            for k in over:
                weights[k] = self.max_agent_weight
            under = [k for k, v in weights.items() if v < self.max_agent_weight - 1e-12]
            base = sum(weights[k] for k in under)
            if not under or base <= 1e-12:
                break
            for k in under:
                weights[k] += excess * weights[k] / base
        return weights

    def _blend_weights(self, signals: dict[str, SignalPacket]) -> dict[str, float]:
        dyn_scales = self._dynamic_prior_scales()
        raw: dict[str, float] = {}
        wmat: dict[str, np.ndarray] = {}
        for name, pkt in signals.items():
            base_prior = float(self.prior.get(name, 0.0))
            if base_prior <= 1e-12 or (not np.any(np.abs(pkt.weights) > 1e-12) and pkt.confidence <= 0):
                continue
            prior = base_prior * self.regime_scale.get(name, 1.0) * dyn_scales.get(name, 1.0)
            conf = max(float(pkt.confidence), 1e-3)
            perf_mult = 1.0 + np.tanh(self._perf_ewma.get(name, 0.0) * 80.0) if self.adaptive else 1.0
            raw[name] = max(prior * conf * perf_mult, self.min_agent_weight * base_prior)
            wmat[name] = np.where(np.isfinite(pkt.weights), pkt.weights, 0.0)
        if not raw:
            return {}
        if self.corr_penalty > 0 and len(wmat) >= 2:
            raw = diversity_adjusted_weights(raw, wmat, corr_penalty=self.corr_penalty)
        total = sum(raw.values())
        return self._cap_agent_weights({k: v / total for k, v in raw.items()}) if total > 1e-12 else {}

    def combine(self, signals: dict[str, SignalPacket], target_gross: float | None = None) -> PortfolioDecision:
        if not signals:
            n = 0
            if self._last_signals:
                n = next(iter(self._last_signals.values())).weights.shape[0]
            if n <= 0:
                n = self.cfg.n_assets or 1
            z = np.zeros(n, dtype=np.float64)
            return PortfolioDecision(
                weights=z, gross=0.0, net=0.0, allowed=True, reasons=["no signals"], agent_weights={}
            )

        n = next(iter(signals.values())).weights.shape[0]
        # Sanitize each packet so NaN factor rows cannot poison the blend
        clean: dict[str, SignalPacket] = {}
        for name, pkt in signals.items():
            w = np.asarray(pkt.weights, dtype=np.float64).reshape(-1)
            w = np.where(np.isfinite(w), w, 0.0)
            if w.shape[0] != n:
                if w.shape[0] < n:
                    w = np.pad(w, (0, n - w.shape[0]))
                else:
                    w = w[:n]
            sc = np.asarray(pkt.scores, dtype=np.float64).reshape(-1)
            sc = np.where(np.isfinite(sc), sc, 0.0)
            if sc.shape[0] != n:
                sc = np.resize(sc, n)
            clean[name] = SignalPacket(
                agent=pkt.agent,
                scores=sc,
                weights=w,
                confidence=float(pkt.confidence) if np.isfinite(float(pkt.confidence)) else 0.0,
                meta=pkt.meta,
            )

        agent_w = self._blend_weights(clean)
        if not agent_w:
            z = np.zeros(n, dtype=np.float64)
            self._last_signals = clean
            self._history_agent_w.append({})
            return PortfolioDecision(
                weights=z,
                gross=0.0,
                net=0.0,
                allowed=True,
                reasons=["no positive-prior agents"],
                agent_weights={},
                signals={k: v.to_dict() for k, v in clean.items()},
                risk_scale=1.0,
            )

        blended = np.zeros(n, dtype=np.float64)
        for name, pkt in clean.items():
            blended += agent_w.get(name, 0.0) * pkt.weights

        gross_cap = float(target_gross if target_gross is not None else self.cfg.target_gross)
        if not np.isfinite(gross_cap) or gross_cap < 0:
            gross_cap = float(self.cfg.target_gross or 1.0)
        weights = project_market_neutral(blended, target_gross=gross_cap)
        if self.shrink > 0:
            weights = project_market_neutral(
                shrink_to_equal(weights, intensity=self.shrink),
                target_gross=gross_cap,
            )

        prev = self._prev_weights
        if prev is None or prev.shape != weights.shape:
            prev = np.zeros_like(weights)
        else:
            prev = np.where(np.isfinite(prev), prev, 0.0)
        if self.rebalance_alpha < 1.0 - 1e-12:
            weights = smooth_weights(
                prev, weights, alpha=self.rebalance_alpha, target_gross=gross_cap
            )
        if self.min_rebalance_l1 > 0:
            weights = gate_rebalance(
                prev, weights, min_l1=self.min_rebalance_l1, target_gross=gross_cap
            )
        # Final finite guard
        weights = np.where(np.isfinite(weights), weights, 0.0)
        self._prev_weights = weights.copy()

        decision = PortfolioDecision(
            weights=weights,
            gross=float(np.sum(np.abs(weights))),
            net=float(np.sum(weights)),
            allowed=True,
            reasons=[],
            agent_weights=agent_w,
            signals={k: v.to_dict() for k, v in clean.items()},
            risk_scale=1.0,
        )
        self._last_signals = clean
        self._history_agent_w.append(dict(agent_w))
        self.publish(
            "meta.decision",
            {
                "agent_weights": agent_w,
                "dynamic_prior": dict(self._last_dyn_prior),
                "perf_ewma": dict(self._perf_ewma),
                "gross": decision.gross,
                "net": decision.net,
                "regime_scale": self.regime_scale,
                "turnover_vs_prev": float(np.sum(np.abs(weights - prev))),
            },
        )
        return decision

    def attribution(self, realized_ret: np.ndarray) -> dict[str, float]:
        """Update skill ranking on unit-gross agent PnL; report mix-weighted contrib.

        Each signal packet is projected to target_gross, so raw sum(w·r) ranks skill
        fairly. Dashboard / step logs should show mix-weighted contribution so the
        numbers sum toward portfolio PnL rather than N× gross PnL.
        """
        aw = self._history_agent_w[-1] if self._history_agent_w else {}
        ret = np.asarray(realized_ret, dtype=np.float64).reshape(-1)
        ret = np.where(np.isfinite(ret), ret, 0.0)
        out: dict[str, float] = {}
        for name, pkt in self._last_signals.items():
            w = np.asarray(pkt.weights, dtype=np.float64).reshape(-1)
            w = np.where(np.isfinite(w), w, 0.0)
            if w.shape != ret.shape:
                m = min(w.size, ret.size)
                raw = float(np.sum(w[:m] * ret[:m])) if m else 0.0
            else:
                raw = float(np.sum(w * ret))
            if not np.isfinite(raw):
                raw = 0.0
            self.update_performance(name, raw)
            out[name] = raw * float(aw.get(name, 0.0))
        return out

    def agent_weight_history(self) -> list[dict[str, float]]:
        return list(self._history_agent_w)

    def reset_state(self) -> None:
        self._history_agent_w = []
        self._perf_ewma = {k: 0.0 for k in self.prior}
        self._pnl_hist = {k: deque(maxlen=max(self.dyn_window, 8)) for k in self.prior}
        self.regime_scale = {}
        self._last_signals = {}
        self._prev_weights = None
        self._last_dyn_prior = {}
