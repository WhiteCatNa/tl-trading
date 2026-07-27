"""Per-asset contribution, win rate, payoff ratio from weight path × returns."""

from __future__ import annotations

import numpy as np


def per_symbol_stats(
    weights: np.ndarray,
    returns: np.ndarray,
    symbols: list[str],
    fee_bps: float = 0.0,
    slippage_bps: float = 0.0,
) -> list[dict]:
    """
    weights, returns: (T, N)
    Per bar asset pnl ≈ w[t,i] * r[t,i]; optional turnover cost allocated pro-rata |Δw|.
    """
    W = np.asarray(weights, dtype=np.float64)
    R = np.asarray(returns, dtype=np.float64)
    T, N = R.shape
    if W.shape != R.shape:
        raise ValueError(f"shape mismatch weights {W.shape} returns {R.shape}")

    # raw pnl
    pnl = W * R  # (T,N)
    # allocate costs by |delta w|
    cost_rate = (fee_bps + slippage_bps) / 10_000.0
    if cost_rate > 0 and T > 0:
        prev = np.zeros(N)
        for t in range(T):
            dw = np.abs(W[t] - prev)
            to = float(dw.sum())
            if to > 1e-12:
                pnl[t] -= dw / to * (to * cost_rate)
            prev = W[t]

    out = []
    for i, sym in enumerate(symbols[:N]):
        series = pnl[:, i]
        total = float(series.sum())
        wins = series[series > 0]
        losses = series[series < 0]
        n_win, n_loss = int(len(wins)), int(len(losses))
        n_active = int(np.sum(np.abs(W[:, i]) > 1e-8))
        win_rate = float(n_win / max(n_win + n_loss, 1))
        avg_win = float(wins.mean()) if n_win else 0.0
        avg_loss = float(-losses.mean()) if n_loss else 0.0  # positive magnitude
        payoff = float(avg_win / avg_loss) if avg_loss > 1e-12 else (float("inf") if avg_win > 0 else 0.0)
        profit_factor = float(wins.sum() / max(-losses.sum(), 1e-12)) if n_loss else (float("inf") if total > 0 else 0.0)
        out.append(
            {
                "symbol": sym,
                "symbol_short": str(sym).replace("-USDT-SWAP", "").replace("/USDT:USDT", ""),
                "total_pnl": total,
                "avg_weight": float(np.mean(W[:, i])),
                "avg_abs_weight": float(np.mean(np.abs(W[:, i]))),
                "n_active_bars": n_active,
                "n_win": n_win,
                "n_loss": n_loss,
                "win_rate": win_rate,
                "avg_win": avg_win,
                "avg_loss": avg_loss,
                "payoff_ratio": payoff if np.isfinite(payoff) else 99.0,
                "profit_factor": profit_factor if np.isfinite(profit_factor) else 99.0,
                "max_pnl": float(series.max()) if len(series) else 0.0,
                "min_pnl": float(series.min()) if len(series) else 0.0,
            }
        )
    out.sort(key=lambda x: x["total_pnl"], reverse=True)
    return out


def trade_history_from_weights(
    weights: np.ndarray,
    returns: np.ndarray,
    symbols: list[str],
    timestamps: list | None = None,
    top_k_per_bar: int = 0,
) -> list[dict]:
    """Simplify: emit rebalance events when |Δw_i| large."""
    W = np.asarray(weights, dtype=np.float64)
    R = np.asarray(returns, dtype=np.float64)
    T, N = W.shape
    hist = []
    prev = np.zeros(N)
    for t in range(T):
        dw = W[t] - prev
        for i in range(N):
            if abs(dw[i]) < 0.02:
                continue
            hist.append(
                {
                    "t": int(t),
                    "time": str(timestamps[t]) if timestamps is not None and t < len(timestamps) else str(t),
                    "symbol": symbols[i] if i < len(symbols) else str(i),
                    "symbol_short": str(symbols[i]).replace("-USDT-SWAP", "") if i < len(symbols) else str(i),
                    "action": "加多" if dw[i] > 0 and W[t, i] >= 0 else (
                        "加空" if dw[i] < 0 and W[t, i] <= 0 else ("减多" if dw[i] < 0 else "减空")
                    ),
                    "delta_w": float(dw[i]),
                    "weight": float(W[t, i]),
                    "bar_pnl": float(W[t, i] * R[t, i]) if t < len(R) else 0.0,
                }
            )
        prev = W[t]
    if top_k_per_bar and len(hist) > top_k_per_bar * max(T // 10, 1):
        hist = hist[-500:]
    return hist[-500:]
