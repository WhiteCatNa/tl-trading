"""Performance metrics for backtests."""

from __future__ import annotations

import numpy as np
import pandas as pd

from tl_trading.utils.math import annualize_factor


def max_drawdown(equity: np.ndarray) -> float:
    """Peak-to-trough drawdown on equity path. Non-finite equity dropped."""
    eq = np.asarray(equity, dtype=np.float64).reshape(-1)
    eq = eq[np.isfinite(eq)]
    if eq.size < 2:
        return 0.0
    peak = np.maximum.accumulate(eq)
    dd = (peak - eq) / np.maximum(peak, 1e-12)
    dd = dd[np.isfinite(dd)]
    return float(dd.max()) if dd.size else 0.0


def sharpe(
    returns: np.ndarray,
    periods_per_year: float,
    risk_free_rate: float = 0.0,
) -> float:
    r = np.asarray(returns, dtype=np.float64).reshape(-1)
    r = r[np.isfinite(r)]
    if r.size < 2:
        return 0.0
    ppy = float(periods_per_year) if np.isfinite(float(periods_per_year)) and periods_per_year > 0 else 1.0
    rf_step = float(risk_free_rate) / ppy
    excess = r - rf_step
    mu, sd = float(excess.mean()), float(excess.std(ddof=1))
    if not np.isfinite(mu) or not np.isfinite(sd) or sd < 1e-12:
        return 0.0
    ppy = float(periods_per_year) if np.isfinite(float(periods_per_year)) and periods_per_year > 0 else 1.0
    out = mu / sd * np.sqrt(ppy)
    return float(out) if np.isfinite(out) else 0.0


def sortino(returns: np.ndarray, periods_per_year: float) -> float:
    r = np.asarray(returns, dtype=np.float64).reshape(-1)
    r = r[np.isfinite(r)]
    downside = r[r < 0]
    if r.size < 2 or downside.size < 2:
        return 0.0
    dstd = float(downside.std(ddof=1))
    if not np.isfinite(dstd) or dstd < 1e-12:
        return 0.0
    ppy = float(periods_per_year) if np.isfinite(float(periods_per_year)) and periods_per_year > 0 else 1.0
    out = float(r.mean()) / dstd * np.sqrt(ppy)
    return float(out) if np.isfinite(out) else 0.0


def compute_metrics(
    equity: np.ndarray,
    step_returns: np.ndarray,
    turnovers: np.ndarray,
    nets: np.ndarray,
    grosses: np.ndarray,
    timeframe: str = "1H",
) -> dict:
    ppy = annualize_factor(timeframe)
    risk_free_rate = 0.03
    eq = np.asarray(equity, dtype=np.float64).reshape(-1)
    eq_f = eq[np.isfinite(eq)]
    if eq_f.size > 1 and eq_f[0] != 0:
        total_return = float(eq_f[-1] / eq_f[0] - 1.0)
        if not np.isfinite(total_return):
            total_return = 0.0
        final_equity = float(eq_f[-1])
    else:
        total_return = 0.0
        final_equity = float(eq_f[-1]) if eq_f.size else 0.0
    mdd = max_drawdown(eq)
    sh = sharpe(step_returns, ppy, risk_free_rate=risk_free_rate)
    so = sortino(step_returns, ppy)
    calmar = float(total_return / mdd) if mdd > 1e-12 and np.isfinite(total_return) else 0.0
    if not np.isfinite(calmar):
        calmar = 0.0

    def _mean_finite(x: np.ndarray) -> float:
        a = np.asarray(x, dtype=np.float64).reshape(-1)
        a = a[np.isfinite(a)]
        return float(a.mean()) if a.size else 0.0

    to = np.asarray(turnovers, dtype=np.float64).reshape(-1)
    nt = np.asarray(nets, dtype=np.float64).reshape(-1)
    gr = np.asarray(grosses, dtype=np.float64).reshape(-1)
    rets = np.asarray(step_returns, dtype=np.float64).reshape(-1)
    n_steps = int(np.sum(np.isfinite(rets))) if rets.size else 0
    years_observed = float(n_steps / ppy) if ppy > 0 else 0.0
    initial_equity = float(eq_f[0]) if eq_f.size else 0.0
    if years_observed > 0 and initial_equity > 0 and final_equity > 0:
        annualized_return = float((final_equity / initial_equity) ** (1.0 / years_observed) - 1.0)
    elif years_observed > 0 and final_equity <= 0:
        annualized_return = -1.0
    else:
        annualized_return = 0.0
    if not np.isfinite(annualized_return):
        annualized_return = 0.0

    return {
        "n_steps": n_steps if n_steps else int(len(rets)),
        "total_return": total_return,
        "annualized_return": annualized_return,
        "cagr": annualized_return,
        "years_observed": years_observed,
        "final_equity": final_equity,
        "sharpe": sh,
        "sortino": so,
        "max_drawdown": mdd,
        "calmar": calmar,
        "avg_turnover": _mean_finite(to),
        "avg_net_exposure": _mean_finite(nt),
        "avg_gross_exposure": _mean_finite(gr),
        "abs_avg_net": _mean_finite(np.abs(nt)) if nt.size else 0.0,
    }


def metrics_to_frame(metrics: dict) -> pd.DataFrame:
    return pd.DataFrame([metrics])
