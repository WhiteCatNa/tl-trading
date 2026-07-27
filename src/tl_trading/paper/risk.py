"""Risk gates for paper trading."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class RiskState:
    day_start_equity: float
    equity: float
    consecutive_errors: int = 0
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
    ) -> None:
        self.max_gross = max_gross
        self.max_weight = max_weight
        self.max_daily_loss_pct = max_daily_loss_pct
        self.max_net = max_net
        self.max_errors = max_errors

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
