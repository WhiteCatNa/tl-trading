"""Risk gates for paper trading."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class RiskState:
    day_start_equity: float
    equity: float
    consecutive_errors: int = 0
    peak_equity: float = 0.0
    max_drawdown_pct: float = 0.0
    killed: bool = False
    reasons: list[str] = field(default_factory=list)


class RiskManager:
    def __init__(
        self,
        max_gross: float = 1.0,
        max_weight: float = 0.25,
        max_daily_loss_pct: float = 3.0,
        max_net: float = 0.05,
        max_errors: int = 5,
        max_drawdown_pct: float = 5.0,
        var_limit_pct: float = 3.0,
        kelly_cap_pct: float = 2.0,
    ) -> None:
        self.max_gross = max_gross
        self.max_weight = max_weight
        self.max_daily_loss_pct = max_daily_loss_pct
        self.max_net = max_net
        self.max_errors = max_errors
        self.max_drawdown_pct = float(max_drawdown_pct)
        self.var_limit_pct = float(var_limit_pct)
        self.kelly_cap_pct = float(kelly_cap_pct)

    @staticmethod
    def kelly_fraction(win_rate: float, payoff_ratio: float, cap_pct: float = 2.0) -> float:
        """Half-Kelly capped as a percentage of equity per trade."""
        p = float(win_rate)
        b = float(payoff_ratio)
        if not np.isfinite(p) or not np.isfinite(b) or b <= 0:
            return 0.0
        raw = max(0.0, (p * b - (1.0 - p)) / b) * 0.5
        return float(min(raw * 100.0, max(float(cap_pct), 0.0)))

    def check_path_risk(self, state: RiskState, returns: np.ndarray) -> list[str]:
        """Drawdown kill reasons from the realized path (VaR is not a kill)."""
        eq0 = float(state.day_start_equity)
        r = np.asarray(returns, dtype=np.float64).reshape(-1)
        r = r[np.isfinite(r)]
        if r.size == 0 or not np.isfinite(eq0) or eq0 <= 0:
            return []
        path = eq0 * np.cumprod(1.0 + r)
        path = np.concatenate(([eq0], path))
        peak = np.maximum.accumulate(path)
        mdd = float(np.max((peak - path) / np.maximum(peak, 1e-12)) * 100.0)
        reasons: list[str] = []
        if mdd >= self.max_drawdown_pct:
            reasons.append(f"portfolio drawdown {mdd:.2f}% >= {self.max_drawdown_pct}%")
        return reasons

    def rolling_var_pct(self, returns: np.ndarray, window: int) -> float | None:
        """95% hourly loss VaR in percent on a rolling window; None if too short."""
        r = np.asarray(returns, dtype=np.float64).reshape(-1)
        r = r[np.isfinite(r)]
        w = int(window) if window else 0
        if w > 0:
            r = r[-w:]
        if r.size < 20:
            return None
        losses = -r
        var = float(np.percentile(losses, 95) * 100.0)
        if not np.isfinite(var):
            return None
        return var

    def var_scale(self, returns: np.ndarray, window: int) -> float:
        """Scale in [0.25, 1] when rolling VaR exceeds the limit; else 1."""
        var = self.rolling_var_pct(returns, window)
        if var is None or var <= self.var_limit_pct:
            return 1.0
        return float(np.clip(self.var_limit_pct / max(var, 1e-12), 0.25, 1.0))

    def check_weights(self, weights: np.ndarray) -> list[str]:
        reasons: list[str] = []
        w = np.asarray(weights, dtype=np.float64).reshape(-1)
        if w.size == 0:
            reasons.append("empty weights")
            return reasons
        if not np.all(np.isfinite(w)):
            reasons.append("non-finite weights")
            w = np.where(np.isfinite(w), w, 0.0)
        gross = float(np.sum(np.abs(w)))
        net = float(np.sum(w))
        if not np.isfinite(gross) or not np.isfinite(net):
            reasons.append("non-finite gross/net")
            return reasons
        if gross > self.max_gross + 1e-6:
            reasons.append(f"gross {gross:.3f} > max_gross {self.max_gross}")
        if abs(net) > self.max_net + 1e-6:
            reasons.append(f"net {net:.3f} > max_net {self.max_net}")
        if np.any(np.abs(w) > self.max_weight + 1e-6):
            reasons.append(f"single weight exceeds max_weight {self.max_weight}")
        return reasons

    def check_daily_loss(self, state: RiskState) -> list[str]:
        day0 = float(state.day_start_equity)
        eq = float(state.equity)
        if not np.isfinite(day0) or day0 <= 0:
            return []
        if not np.isfinite(eq):
            return ["equity non-finite — refusing trade"]
        loss_pct = (day0 - eq) / day0 * 100.0
        if not np.isfinite(loss_pct):
            return ["daily loss undefined (non-finite equity path)"]
        if loss_pct >= self.max_daily_loss_pct:
            return [f"daily loss {loss_pct:.2f}% >= {self.max_daily_loss_pct}%"]
        return []

    def on_error(self, state: RiskState, err: str) -> RiskState:
        state.consecutive_errors += 1
        state.reasons.append(err)
        if state.consecutive_errors >= self.max_errors:
            state.killed = True
            state.reasons.append("kill switch: too many consecutive errors")
        return state

    def on_success(self, state: RiskState) -> RiskState:
        state.consecutive_errors = 0
        return state

    def allow_trade(self, state: RiskState, weights: np.ndarray) -> tuple[bool, list[str]]:
        if state.killed:
            return False, ["kill switch active"]
        reasons = self.check_weights(weights) + self.check_daily_loss(state)
        return len(reasons) == 0, reasons
