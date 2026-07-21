"""Profit-centric reward with Sharpe / drawdown / turnover penalties.

Design goals (user request):
  - Primary: profitable step PnL
  - Penalize actions that hurt Sharpe, inflate drawdown, churn without edge
  - Optional soft bonus when holding high residual-momentum / low-vol names
    (factor alignment), without overwhelming PnL
"""

from __future__ import annotations

from collections import deque

import numpy as np


class RewardTracker:
    """Online reward shaping state for one episode."""

    def __init__(
        self,
        turnover_coef: float = 0.05,
        dd_coef: float = 0.35,
        sharpe_coef: float = 0.15,
        vol_pen_coef: float = 0.08,
        factor_align_coef: float = 0.02,
        sharpe_window: int = 48,
        eps: float = 1e-8,
    ) -> None:
        self.turnover_coef = float(turnover_coef)
        self.dd_coef = float(dd_coef)
        self.sharpe_coef = float(sharpe_coef)
        self.vol_pen_coef = float(vol_pen_coef)
        self.factor_align_coef = float(factor_align_coef)
        self.sharpe_window = int(sharpe_window)
        self.eps = eps
        self._rets: deque[float] = deque(maxlen=self.sharpe_window)
        self._prev_roll_sharpe = 0.0

    def reset(self) -> None:
        self._rets.clear()
        self._prev_roll_sharpe = 0.0

    def _rolling_sharpe(self) -> float:
        if len(self._rets) < 8:
            return 0.0
        arr = np.asarray(self._rets, dtype=np.float64)
        mu, sd = float(arr.mean()), float(arr.std(ddof=1))
        if sd < self.eps:
            return 0.0
        # per-step sharpe (not annualized) — used differentially
        return mu / sd

    def step(
        self,
        pnl: float,
        turnover: float,
        drawdown: float,
        drawdown_delta: float,
        factor_align: float = 0.0,
    ) -> float:
        """
        r = pnl
            - λ_to * turnover
            - λ_dd * max(dd_delta, 0) - λ_dd * 0.25 * dd   (level + incremental)
            + λ_sh * Δ rolling_sharpe
            - λ_vol * max(0, -pnl)                          (linear loss aversion)
            + λ_fa * factor_align

        Note: equity path already subtracts explicit fees; turnover_coef is
        *extra* churn penalty for the RL objective, not a second fee in equity.
        """
        self._rets.append(float(pnl))
        sh = self._rolling_sharpe()
        d_sh = sh - self._prev_roll_sharpe
        self._prev_roll_sharpe = sh

        dd_pen = self.dd_coef * max(float(drawdown_delta), 0.0) + 0.25 * self.dd_coef * max(float(drawdown), 0.0)
        to_pen = self.turnover_coef * float(turnover)
        # extra penalty on large negative pnl (hurts sharpe & equity)
        loss_pen = self.vol_pen_coef * max(0.0, -float(pnl))
        sharpe_term = self.sharpe_coef * d_sh
        fa = self.factor_align_coef * float(factor_align)

        # Primary term is raw pnl (profit is the largest component by design)
        reward = float(pnl) - to_pen - dd_pen + sharpe_term - loss_pen + fa
        return float(reward)


def compute_reward(
    pnl: float,
    turnover: float,
    drawdown_delta: float,
    turnover_coef: float = 0.05,
    dd_coef: float = 0.35,
    drawdown: float = 0.0,
    factor_align: float = 0.0,
) -> float:
    """Stateless fallback (no rolling sharpe). Prefer RewardTracker in env."""
    dd_pen = float(dd_coef) * max(float(drawdown_delta), 0.0) + 0.25 * float(dd_coef) * max(float(drawdown), 0.0)
    loss_pen = 0.08 * max(0.0, -float(pnl))
    return float(pnl) - float(turnover_coef) * float(turnover) - dd_pen - loss_pen + 0.02 * float(factor_align)


def factor_alignment_score(weights: np.ndarray, factor_row: np.ndarray) -> float:
    """How aligned is the book with a profitable factor direction (e.g. resid mom).

    Higher when long high-factor / short low-factor names.
    """
    w = np.asarray(weights, dtype=np.float64).reshape(-1)
    f = np.asarray(factor_row, dtype=np.float64).reshape(-1)
    if w.shape != f.shape or w.size == 0:
        return 0.0
    # cosine-like alignment of weights with factor scores
    f = f - f.mean()
    denom = (np.linalg.norm(w) * np.linalg.norm(f)) + 1e-8
    return float(np.dot(w, f) / denom)
