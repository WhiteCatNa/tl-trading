"""Performance metrics for backtests."""

from __future__ import annotations

import numpy as np
import pandas as pd

from tl_trading.utils.math import annualize_factor


def max_drawdown(equity: np.ndarray) -> float:
    eq = np.asarray(equity, dtype=np.float64)
    peak = np.maximum.accumulate(eq)
    dd = (peak - eq) / np.maximum(peak, 1e-12)
    return float(dd.max()) if len(dd) else 0.0


def sharpe(returns: np.ndarray, periods_per_year: float) -> float:
    r = np.asarray(returns, dtype=np.float64)
    if len(r) < 2:
        return 0.0
    mu, sd = r.mean(), r.std(ddof=1)
    if sd < 1e-12:
        return 0.0
    return float(mu / sd * np.sqrt(periods_per_year))


def sortino(returns: np.ndarray, periods_per_year: float) -> float:
    r = np.asarray(returns, dtype=np.float64)
    downside = r[r < 0]
    if len(r) < 2 or len(downside) == 0:
        return 0.0
    dstd = downside.std(ddof=1)
    if dstd < 1e-12:
        return 0.0
    return float(r.mean() / dstd * np.sqrt(periods_per_year))


def compute_metrics(
    equity: np.ndarray,
    step_returns: np.ndarray,
    turnovers: np.ndarray,
    nets: np.ndarray,
    grosses: np.ndarray,
    timeframe: str = "1H",
) -> dict:
    ppy = annualize_factor(timeframe)
    eq = np.asarray(equity, dtype=np.float64)
    total_return = float(eq[-1] / eq[0] - 1.0) if len(eq) > 1 and eq[0] != 0 else 0.0
    mdd = max_drawdown(eq)
    sh = sharpe(step_returns, ppy)
    so = sortino(step_returns, ppy)
    calmar = float(total_return / mdd) if mdd > 1e-12 else 0.0
    return {
        "n_steps": int(len(step_returns)),
        "total_return": total_return,
        "final_equity": float(eq[-1]) if len(eq) else 0.0,
        "sharpe": sh,
        "sortino": so,
        "max_drawdown": mdd,
        "calmar": calmar,
        "avg_turnover": float(np.mean(turnovers)) if len(turnovers) else 0.0,
        "avg_net_exposure": float(np.mean(nets)) if len(nets) else 0.0,
        "avg_gross_exposure": float(np.mean(grosses)) if len(grosses) else 0.0,
        "abs_avg_net": float(np.mean(np.abs(nets))) if len(nets) else 0.0,
    }


def metrics_to_frame(metrics: dict) -> pd.DataFrame:
    return pd.DataFrame([metrics])
