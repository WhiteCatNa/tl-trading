"""Independent bar-by-bar backtest engine (shares portfolio math with env)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from loguru import logger

from tl_trading.backtest.metrics import compute_metrics
from tl_trading.config import AppConfig
from tl_trading.utils.math import project_market_neutral


def portfolio_transition(
    previous_weights: np.ndarray,
    target_weights: np.ndarray,
    returns: np.ndarray,
    equity: float,
    *,
    funding: np.ndarray | None = None,
    fee_bps: float = 5.0,
    slippage_bps: float = 2.0,
) -> dict[str, Any]:
    """Apply one approved target book and return its complete accounting row."""
    previous = np.asarray(previous_weights, dtype=np.float64).reshape(-1)
    target = np.asarray(target_weights, dtype=np.float64).reshape(-1)
    ret = np.asarray(returns, dtype=np.float64).reshape(-1)
    if previous.shape != target.shape or target.shape != ret.shape:
        raise ValueError(
            f"transition shape mismatch: previous={previous.shape}, target={target.shape}, returns={ret.shape}"
        )
    try:
        current_equity = float(equity)
    except (TypeError, ValueError):
        current_equity = 0.0
    if not np.isfinite(current_equity) or current_equity <= 0:
        raise ValueError(f"transition requires finite positive equity, got {equity!r}")

    previous = np.where(np.isfinite(previous), previous, 0.0)
    actual = np.where(np.isfinite(target), target, 0.0)
    ret = np.where(np.isfinite(ret), ret, 0.0)
    fund = np.zeros_like(actual) if funding is None else np.asarray(funding, dtype=np.float64).reshape(-1)
    if fund.shape != actual.shape:
        raise ValueError(f"funding shape {fund.shape} != target shape {actual.shape}")
    fund = np.where(np.isfinite(fund), fund, 0.0)

    turnover = float(np.sum(np.abs(actual - previous)))
    fee_cost = turnover * float(fee_bps) / 10_000.0
    slippage_cost = turnover * float(slippage_bps) / 10_000.0
    funding_cost = float(np.sum(actual * fund))
    gross_pnl = float(np.sum(actual * ret))
    step_return = gross_pnl - fee_cost - slippage_cost - funding_cost
    if not np.isfinite(step_return):
        step_return = 0.0
    next_equity = current_equity * (1.0 + step_return)
    if not np.isfinite(next_equity) or next_equity <= 0:
        next_equity = max(current_equity, 1e-6)

    return {
        "weights": actual,
        "turnover": turnover,
        "fee_cost": fee_cost,
        "slippage_cost": slippage_cost,
        "funding_cost": funding_cost,
        "gross_pnl": gross_pnl,
        "step_return": step_return,
        "equity": next_equity,
        "net": float(np.sum(actual)),
        "gross": float(np.sum(np.abs(actual))),
    }


def run_backtest_weights(
    weights: np.ndarray,
    returns: np.ndarray,
    funding: np.ndarray | None = None,
    fee_bps: float = 5.0,
    slippage_bps: float = 2.0,
    initial_equity: float = 10_000.0,
    target_gross: float = 1.0,
    project: bool = True,
) -> dict[str, np.ndarray]:
    """weights: (T, N) target scores or already-projected weights."""
    t, n = returns.shape
    fund = funding if funding is not None else np.zeros_like(returns)

    equity = np.zeros(t + 1, dtype=np.float64)
    equity[0] = initial_equity
    step_rets = np.zeros(t, dtype=np.float64)
    turnovers = np.zeros(t, dtype=np.float64)
    nets = np.zeros(t, dtype=np.float64)
    grosses = np.zeros(t, dtype=np.float64)
    fee_costs = np.zeros(t, dtype=np.float64)
    slippage_costs = np.zeros(t, dtype=np.float64)
    funding_costs = np.zeros(t, dtype=np.float64)
    w_hist = np.zeros((t, n), dtype=np.float64)

    prev = np.zeros(n, dtype=np.float64)
    for i in range(t):
        raw = weights[i]
        w = project_market_neutral(raw, target_gross=target_gross) if project else raw
        row = portfolio_transition(
            prev,
            w,
            returns[i],
            equity[i],
            funding=fund[i] if funding is not None else None,
            fee_bps=fee_bps,
            slippage_bps=slippage_bps,
        )
        equity[i + 1] = row["equity"]
        step_rets[i] = row["step_return"]
        turnovers[i] = row["turnover"]
        nets[i] = row["net"]
        grosses[i] = row["gross"]
        fee_costs[i] = row["fee_cost"]
        slippage_costs[i] = row["slippage_cost"]
        funding_costs[i] = row["funding_cost"]
        w_hist[i] = row["weights"]
        prev = row["weights"]

    return {
        "equity": equity,
        "step_returns": step_rets,
        "turnovers": turnovers,
        "nets": nets,
        "grosses": grosses,
        "fee_costs": fee_costs,
        "slippage_costs": slippage_costs,
        "funding_costs": funding_costs,
        "weights": w_hist,
    }


def run_policy_backtest(
    model_path: str | Path,
    panel: dict,
    cfg: AppConfig,
    start: int = 0,
    end: int | None = None,
    deterministic: bool = True,
) -> dict[str, Any]:
    from sb3_contrib import RecurrentPPO

    model = RecurrentPPO.load(str(model_path), device=cfg.train.device)
    features = panel["features"]
    returns = panel["returns"]
    funding = panel["funding"]
    t_total = features.shape[0]
    end = t_total - 1 if end is None else min(end, t_total - 1)
    start = max(start, 0)

    n = features.shape[1]
    f = features.shape[2]
    market_dim = n * f
    obs_dim = market_dim + n + 3

    weights_raw = np.zeros((end - start, n), dtype=np.float64)
    lstm_states = None
    episode_start = np.ones((1,), dtype=bool)
    w = np.zeros(n, dtype=np.float64)
    equity = cfg.backtest.initial_equity
    peak = equity

    for i, t in enumerate(range(start, end)):
        market = features[t].reshape(-1)
        net = float(np.sum(w))
        gross = float(np.sum(np.abs(w)))
        dd = 0.0 if peak <= 0 else (peak - equity) / peak
        port = np.concatenate([w, np.array([net, gross, dd])]).astype(np.float32)
        obs = np.clip(np.concatenate([market, port]).astype(np.float32), -10.0, 10.0)
        if obs.shape[0] != obs_dim:
            raise RuntimeError(f"obs dim mismatch: {obs.shape[0]} vs {obs_dim}")

        action, lstm_states = model.predict(
            obs,
            state=lstm_states,
            episode_start=episode_start,
            deterministic=deterministic,
        )
        episode_start = np.zeros((1,), dtype=bool)
        action = np.asarray(action, dtype=np.float64).reshape(n)
        weights_raw[i] = action

        # advance equity for portfolio state tracking (same as engine)
        w_new = project_market_neutral(action, target_gross=cfg.target_gross)
        turnover = float(np.sum(np.abs(w_new - w)))
        cost = turnover * ((cfg.backtest.fee_bps + cfg.backtest.slippage_bps) / 10_000.0)
        pnl = float(np.sum(w_new * returns[t]) - cost - np.sum(w_new * funding[t]))
        equity *= 1.0 + pnl
        peak = max(peak, equity)
        w = w_new

    seg_ret = returns[start:end]
    seg_fund = funding[start:end]
    result = run_backtest_weights(
        weights=weights_raw,
        returns=seg_ret,
        funding=seg_fund,
        fee_bps=cfg.backtest.fee_bps,
        slippage_bps=cfg.backtest.slippage_bps,
        initial_equity=cfg.backtest.initial_equity,
        target_gross=cfg.target_gross,
        project=True,
    )
    metrics = compute_metrics(
        equity=result["equity"],
        step_returns=result["step_returns"],
        turnovers=result["turnovers"],
        nets=result["nets"],
        grosses=result["grosses"],
        timeframe=cfg.timeframe,
    )
    metrics["start"] = int(start)
    metrics["end"] = int(end)
    metrics["model"] = str(model_path)
    return {"metrics": metrics, **result}


def save_backtest_report(result: dict, log_dir: str | Path) -> Path:
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    path = Path(log_dir) / f"backtest_{ts}.json"
    with path.open("w", encoding="utf-8") as f:
        json.dump(result["metrics"], f, indent=2)
    # equity curve
    eq_path = Path(log_dir) / f"backtest_{ts}_equity.csv"
    np.savetxt(eq_path, result["equity"], delimiter=",")
    logger.info("Backtest metrics: {}", result["metrics"])
    logger.info("Saved report → {}", path)
    return path


def baseline_cs_momentum(
    panel: dict,
    cfg: AppConfig,
    start: int = 0,
    end: int | None = None,
    feature_idx: int = 0,
) -> dict[str, Any]:
    """Dollar-neutral: long top half by feature, short bottom half."""
    features = panel["features"]
    returns = panel["returns"]
    funding = panel["funding"]
    end = features.shape[0] - 1 if end is None else end
    # use first feature channel as score if ret_1 is index 0
    scores = features[start:end, :, feature_idx]
    result = run_backtest_weights(
        weights=scores,
        returns=returns[start:end],
        funding=funding[start:end],
        fee_bps=cfg.backtest.fee_bps,
        slippage_bps=cfg.backtest.slippage_bps,
        initial_equity=cfg.backtest.initial_equity,
        target_gross=cfg.target_gross,
        project=True,
    )
    metrics = compute_metrics(
        equity=result["equity"],
        step_returns=result["step_returns"],
        turnovers=result["turnovers"],
        nets=result["nets"],
        grosses=result["grosses"],
        timeframe=cfg.timeframe,
    )
    metrics["strategy"] = "cs_momentum_baseline"
    return {"metrics": metrics, **result}
