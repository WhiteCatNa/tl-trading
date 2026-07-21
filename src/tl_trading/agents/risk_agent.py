"""RiskAgent — hard constraints, cluster compression, kill-switch."""

from __future__ import annotations

from typing import Any

import numpy as np
from loguru import logger

from tl_trading.agents.base import AgentRole, BaseAgent, MessageBus, PortfolioDecision
from tl_trading.config import AppConfig
from tl_trading.features.cross_asset import compress_weights_by_corr
from tl_trading.paper.risk import RiskManager, RiskState
from tl_trading.utils.math import bars_per_calendar_day, project_market_neutral


class RiskAgent(BaseAgent):
    role = AgentRole.RISK

    def __init__(self, cfg: AppConfig, bus: MessageBus | None = None) -> None:
        super().__init__(bus=bus)
        self.cfg = cfg
        self.rm = RiskManager(
            max_gross=cfg.paper.max_gross,
            max_weight=cfg.paper.max_weight,
            max_daily_loss_pct=cfg.paper.max_daily_loss_pct,
            max_net=0.05,
        )
        self.state = RiskState(
            day_start_equity=cfg.backtest.initial_equity,
            equity=cfg.backtest.initial_equity,
        )
        self.vol_target: float | None = None
        self._ret_buf: list[float] = []
        self._bars_in_day = 0
        self.bars_per_day = bars_per_calendar_day(cfg.timeframe)
        self._killed_logged = False
        self.corr_compress = True
        self.corr_thresh = 0.70
        self.max_cluster_share = 0.45
        self.corr_window = 72
        self._returns: np.ndarray | None = None
        self._t_cursor = 0

    def setup(self, context: dict[str, Any]) -> None:
        eq = float(context.get("initial_equity", self.cfg.backtest.initial_equity))
        self.state = RiskState(day_start_equity=eq, equity=eq)
        self.vol_target = context.get("vol_target")

        risk_cfg = context.get("risk_cfg") or {}
        self.rm = RiskManager(
            max_gross=float(risk_cfg.get("max_gross", self.cfg.paper.max_gross)),
            max_weight=float(risk_cfg.get("max_weight", self.cfg.paper.max_weight)),
            max_daily_loss_pct=float(
                risk_cfg.get("max_daily_loss_pct", self.cfg.paper.max_daily_loss_pct)
            ),
            max_net=float(risk_cfg.get("max_net", 0.05)),
        )
        self.corr_compress = bool(risk_cfg.get("corr_compress", context.get("corr_compress", True)))
        self.corr_thresh = float(risk_cfg.get("corr_thresh", context.get("corr_thresh", 0.70)))
        self.max_cluster_share = float(
            risk_cfg.get("max_cluster_share", context.get("max_cluster_share", 0.45))
        )
        self.bars_per_day = int(
            risk_cfg.get("bars_per_day", bars_per_calendar_day(self.cfg.timeframe))
        )

        panel = context.get("panel")
        self._returns = (
            np.asarray(panel["returns"], dtype=np.float64)
            if panel is not None and "returns" in panel
            else None
        )
        self._t_cursor = 0
        self._ret_buf.clear()
        self._bars_in_day = 0
        self._killed_logged = False
        logger.info(
            "[RiskAgent] gross={} weight={} daily_loss%={} net={} bars/day={} cluster={}",
            self.rm.max_gross,
            self.rm.max_weight,
            self.rm.max_daily_loss_pct,
            self.rm.max_net,
            self.bars_per_day,
            self.corr_compress,
        )

    def set_time(self, t: int) -> None:
        self._t_cursor = int(t)

    def update_equity(self, equity: float) -> None:
        self.state.equity = float(equity)

    def mark_new_day(self, equity: float) -> None:
        self.state.day_start_equity = float(equity)
        self.state.equity = float(equity)
        self._bars_in_day = 0

    def _enforce_caps(self, w: np.ndarray) -> np.ndarray:
        max_w = self.rm.max_weight
        gross_cap = self.rm.max_gross
        out = project_market_neutral(
            w, target_gross=min(gross_cap, float(np.sum(np.abs(w))) or gross_cap)
        )
        for _ in range(10):
            if not np.any(np.abs(out) > max_w + 1e-12):
                break
            out = np.clip(out, -max_w, max_w)
            out = out - np.mean(out)
            l1 = float(np.sum(np.abs(out)))
            if l1 > gross_cap + 1e-12:
                out = out / l1 * gross_cap
        return np.clip(out, -max_w, max_w)

    def _cluster_compress(self, w: np.ndarray) -> np.ndarray:
        if not self.corr_compress or self._returns is None:
            return w
        t = self._t_cursor
        t0 = max(0, t - self.corr_window)
        if t - t0 < 15:
            return w
        try:
            return compress_weights_by_corr(
                w,
                self._returns[t0:t],
                corr_thresh=self.corr_thresh,
                max_cluster_share=self.max_cluster_share,
            )
        except Exception as e:
            logger.debug("cluster compress skipped: {}", e)
            return w

    def _vol_scale(self) -> float:
        if self.vol_target is None or len(self._ret_buf) < 20:
            return 1.0
        realized = float(np.std(self._ret_buf[-100:]) * np.sqrt(365 * 24))
        if realized < 1e-8:
            return 1.0
        return float(np.clip(self.vol_target / realized, 0.25, 1.5))

    def filter(self, decision: PortfolioDecision) -> PortfolioDecision:
        if self.state.killed:
            z = np.zeros_like(decision.weights)
            out = PortfolioDecision(
                weights=z,
                gross=0.0,
                net=0.0,
                allowed=False,
                reasons=["kill switch active"],
                agent_weights=decision.agent_weights,
                signals=decision.signals,
                risk_scale=0.0,
            )
            if not self._killed_logged:
                self.publish("risk.blocked", out.to_dict())
                self._killed_logged = True
            return out

        w = self._enforce_caps(decision.weights.astype(np.float64))
        w = self._cluster_compress(w)
        w = self._enforce_caps(w)
        scale = self._vol_scale()
        w = self._enforce_caps(w * scale)

        ok, reasons = self.rm.allow_trade(self.state, w)
        if not ok:
            if any("daily loss" in r or "kill" in r for r in reasons):
                self.state.killed = True
                w = np.zeros_like(w)
                ok = False
            else:
                for s in (0.75, 0.5, 0.25, 0.0):
                    trial = self._enforce_caps(w * s)
                    ok2, reasons2 = self.rm.allow_trade(self.state, trial)
                    if ok2:
                        w, ok, reasons = trial, True, []
                        scale *= s
                        break
                    reasons = reasons2
                if not ok:
                    w = np.zeros_like(w)

        out = PortfolioDecision(
            weights=w,
            gross=float(np.sum(np.abs(w))),
            net=float(np.sum(w)),
            allowed=ok and not self.state.killed,
            reasons=reasons,
            agent_weights=decision.agent_weights,
            signals=decision.signals,
            risk_scale=scale,
        )
        self.publish("risk.approved" if out.allowed else "risk.blocked", out.to_dict())
        return out

    def on_step_return(self, step_ret: float) -> None:
        self._ret_buf.append(float(step_ret))
        self.state.equity *= 1.0 + float(step_ret)
        self._bars_in_day += 1
        if self._bars_in_day >= self.bars_per_day:
            self.state.day_start_equity = self.state.equity
            self._bars_in_day = 0
        loss_reasons = self.rm.check_daily_loss(self.state)
        if loss_reasons and not self.state.killed:
            self.state.killed = True
            self.state.reasons.extend(loss_reasons)
            logger.error("[RiskAgent] {}", loss_reasons)
            self.publish("risk.kill", {"reasons": loss_reasons, "equity": self.state.equity})
