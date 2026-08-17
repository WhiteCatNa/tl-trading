"""RiskAgent — hard constraints, cluster compression, kill-switch."""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timezone
from typing import Any

import numpy as np
from loguru import logger

from tl_trading.agents.base import AgentRole, BaseAgent, MessageBus, PortfolioDecision
from tl_trading.config import AppConfig
from tl_trading.features.cross_asset import compress_weights_by_corr
from tl_trading.paper.position_budget import PositionBudget, apply_position_budget, weights_to_side_notionals
from tl_trading.paper.risk import RiskManager, RiskState
from tl_trading.utils.math import bars_per_calendar_day, project_market_neutral
from tl_trading.utils.robust import sanitize_weights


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
            max_drawdown_pct=5.0,
            var_limit_pct=3.0,
            kelly_cap_pct=2.0,
        )
        self.state = RiskState(
            day_start_equity=cfg.backtest.initial_equity,
            equity=cfg.backtest.initial_equity,
            peak_equity=cfg.backtest.initial_equity,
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
        self.budget = PositionBudget()
        self._last_notionals: dict[str, float] = {}
        # UTC calendar day for daily-loss baseline (None until first sync/setup)
        self._calendar_day: str | None = None
        # True once live broker equity has established day_start (avoids 10k cfg vs 5k demo false kill)
        self._broker_equity_seeded: bool = False
        self.var_window = 480  # ~20 calendar days of 1H bars
        self._var_scale = 1.0

    def setup(self, context: dict[str, Any]) -> None:
        eq = float(context.get("initial_equity", self.cfg.backtest.initial_equity))
        self.state = RiskState(day_start_equity=eq, equity=eq, peak_equity=eq)
        self.vol_target = context.get("vol_target")

        risk_cfg = context.get("risk_cfg") or {}
        self.rm = RiskManager(
            max_gross=float(risk_cfg.get("max_gross", self.cfg.paper.max_gross)),
            max_weight=float(risk_cfg.get("max_weight", self.cfg.paper.max_weight)),
            max_daily_loss_pct=float(
                risk_cfg.get("max_daily_loss_pct", self.cfg.paper.max_daily_loss_pct)
            ),
            max_net=float(risk_cfg.get("max_net", 0.05)),
            max_drawdown_pct=float(risk_cfg.get("max_drawdown_pct", 5.0)),
            var_limit_pct=float(risk_cfg.get("var_limit_pct", 3.0)),
            kelly_cap_pct=float(risk_cfg.get("kelly_cap_pct", 2.0)),
        )
        self.corr_compress = bool(risk_cfg.get("corr_compress", context.get("corr_compress", True)))
        self.corr_thresh = float(risk_cfg.get("corr_thresh", context.get("corr_thresh", 0.70)))
        self.max_cluster_share = float(
            risk_cfg.get("max_cluster_share", context.get("max_cluster_share", 0.45))
        )
        self.bars_per_day = int(
            risk_cfg.get("bars_per_day", bars_per_calendar_day(self.cfg.timeframe))
        )
        # Notional / long-short budget (USDT). 0 = weight-only mode.
        self.budget = PositionBudget(
            max_gross=float(risk_cfg.get("max_gross", self.rm.max_gross)),
            max_weight=float(risk_cfg.get("max_weight", self.rm.max_weight)),
            max_net=float(risk_cfg.get("max_net", self.rm.max_net)),
            max_gross_notional=float(risk_cfg.get("max_gross_notional", 0.0)),
            max_side_notional=float(risk_cfg.get("max_side_notional", 0.0)),
            max_name_notional=float(risk_cfg.get("max_name_notional", 0.0)),
            leverage=float(risk_cfg.get("leverage", 1.0)),
        )
        self.var_window = int(risk_cfg.get("var_window", 480) or 480)
        self._var_scale = 1.0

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
        self._calendar_day = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        # Config equity is a placeholder until broker reports real balance.
        self._broker_equity_seeded = bool(context.get("broker_equity_seeded", False))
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
        self.state.peak_equity = float(equity)
        self.state.max_drawdown_pct = 0.0
        self._calendar_day = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    def sync_equity(self, equity: float) -> None:
        """Update live equity; roll day_start only on UTC calendar day change.

        Correct daily-loss semantics:
          - first broker equity after setup → seed day_start (cfg 10k vs demo 5k must not kill)
          - same calendar day → keep day_start_equity, only refresh equity
          - new calendar day → day_start_equity = equity
        Never call mark_new_day on every paper tick after the day is established.
        """
        eq = float(equity)
        if not np.isfinite(eq) or eq <= 0:
            return
        day = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        if not self._broker_equity_seeded:
            self.mark_new_day(eq)
            self._calendar_day = day
            self._broker_equity_seeded = True
            logger.info("[RiskAgent] seeded day_start from broker equity={:.4f}", eq)
            return
        if self._calendar_day is None or day != self._calendar_day:
            self.mark_new_day(eq)
            self._calendar_day = day
            return
        self.update_equity(eq)

    def _enforce_caps(self, w: np.ndarray) -> np.ndarray:
        """Clip per-name + gross while preserving dollar neutrality (sum≈0).

        Wrong: final bare np.clip without re-projection → net can leave 0.
        Right: clip → project_market_neutral under min(gross_cap, current L1).
        """
        max_w = self.rm.max_weight
        gross_cap = self.rm.max_gross
        out = project_market_neutral(
            w, target_gross=min(gross_cap, float(np.sum(np.abs(w))) or gross_cap)
        )
        for _ in range(12):
            if not np.any(np.abs(out) > max_w + 1e-12):
                break
            out = np.clip(out, -max_w, max_w)
            l1 = float(np.sum(np.abs(out)))
            out = project_market_neutral(out, target_gross=min(gross_cap, l1 or gross_cap))
        # final safety: clip then one last neutral project (never leave bare clip)
        if np.any(np.abs(out) > max_w + 1e-12):
            out = np.clip(out, -max_w, max_w)
            l1 = float(np.sum(np.abs(out)))
            out = project_market_neutral(out, target_gross=min(gross_cap, l1 or gross_cap))
        return out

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
            raw = np.asarray(decision.weights, dtype=np.float64).reshape(-1)
            z = np.zeros_like(raw) if raw.size else np.zeros(0, dtype=np.float64)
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

        w = sanitize_weights(decision.weights)
        if w.size == 0:
            return PortfolioDecision(
                weights=w,
                gross=0.0,
                net=0.0,
                allowed=False,
                reasons=["empty weights"],
                agent_weights=decision.agent_weights,
                signals=decision.signals,
                risk_scale=0.0,
            )
        w = self._enforce_caps(w)
        w = self._cluster_compress(w)
        w = self._enforce_caps(w)
        scale = self._vol_scale() * float(self._var_scale)
        budget = self.budget
        if scale < 1.0 - 1e-12:
            # Position budget fills up to max_gross; shrink the cap or scale is a no-op.
            s = float(scale)
            budget = replace(
                self.budget,
                max_gross=float(self.budget.max_gross) * s,
                max_gross_notional=float(self.budget.max_gross_notional) * s,
                max_side_notional=float(self.budget.max_side_notional) * s,
                max_name_notional=float(self.budget.max_name_notional) * s,
            )
        w = apply_position_budget(w, equity=float(self.state.equity), budget=budget)
        self._last_notionals = weights_to_side_notionals(
            w, equity=float(self.state.equity), leverage=self.budget.leverage
        )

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
        """Apply one bar portfolio return to equity + daily-loss kill switch.

        Non-finite / absurd step_ret is ignored so a bad bar cannot poison
        equity to NaN and disable all subsequent risk checks.
        """
        try:
            r = float(step_ret)
        except (TypeError, ValueError):
            return
        if not np.isfinite(r) or abs(r) > 10.0:  # >1000% bar is data/error, not real 1H ret
            logger.warning("[RiskAgent] ignoring non-finite/absurd step_ret={}", step_ret)
            return
        if not np.isfinite(self.state.equity) or self.state.equity <= 0:
            # recover from prior poison if possible
            if np.isfinite(self.state.day_start_equity) and self.state.day_start_equity > 0:
                self.state.equity = float(self.state.day_start_equity)
            else:
                self.state.equity = float(self.cfg.backtest.initial_equity)
        self._ret_buf.append(r)
        self.state.equity *= 1.0 + r
        if self.state.equity > self.state.peak_equity:
            self.state.peak_equity = self.state.equity
        if self.state.peak_equity > 0:
            self.state.max_drawdown_pct = max(
                self.state.max_drawdown_pct,
                (self.state.peak_equity - self.state.equity) / self.state.peak_equity * 100.0,
            )
        if not np.isfinite(self.state.equity) or self.state.equity <= 0:
            self.state.equity = max(float(self.state.day_start_equity or 0.0), 1e-6)
        self._bars_in_day += 1
        if self._bars_in_day >= self.bars_per_day:
            self.state.day_start_equity = self.state.equity
            self._bars_in_day = 0
        path_reasons = self.rm.check_path_risk(self.state, np.asarray(self._ret_buf, dtype=np.float64))
        if self.state.max_drawdown_pct >= self.rm.max_drawdown_pct and not any("drawdown" in x for x in path_reasons):
            path_reasons.append(
                f"portfolio drawdown {self.state.max_drawdown_pct:.2f}% >= {self.rm.max_drawdown_pct}%"
            )
        self._var_scale = self.rm.var_scale(
            np.asarray(self._ret_buf, dtype=np.float64), self.var_window
        )
        if path_reasons and not self.state.killed:
            self.state.killed = True
            self.state.reasons.extend(path_reasons)
            logger.error("[RiskAgent] hard path risk: {}", path_reasons)
            self.publish("risk.kill", {"reasons": path_reasons, "equity": self.state.equity})
        elif self._var_scale < 1.0 - 1e-12:
            var_pct = self.rm.rolling_var_pct(
                np.asarray(self._ret_buf, dtype=np.float64), self.var_window
            )
            logger.warning(
                "[RiskAgent] rolling VaR {}% → scale={:.2f} (not a kill)",
                None if var_pct is None else round(var_pct, 2),
                self._var_scale,
            )
        loss_reasons = self.rm.check_daily_loss(self.state)
        if loss_reasons and not self.state.killed:
            self.state.killed = True
            self.state.reasons.extend(loss_reasons)
            logger.error("[RiskAgent] {}", loss_reasons)
            self.publish("risk.kill", {"reasons": loss_reasons, "equity": self.state.equity})
