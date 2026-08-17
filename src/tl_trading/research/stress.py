"""Historical stress-window and synthetic shock evaluation."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from tl_trading.backtest.metrics import max_drawdown


CRYPTO_STRESS_WINDOWS: dict[str, tuple[str, str]] = {
    "2020_covid": ("2020-03-01T00:00:00+00:00", "2020-04-01T00:00:00+00:00"),
    "2021_may": ("2021-05-10T00:00:00+00:00", "2021-06-10T00:00:00+00:00"),
    "2022_luna": ("2022-05-01T00:00:00+00:00", "2022-06-01T00:00:00+00:00"),
    "2022_ftx": ("2022-11-01T00:00:00+00:00", "2022-12-01T00:00:00+00:00"),
    "2024_aug": ("2024-08-01T00:00:00+00:00", "2024-09-01T00:00:00+00:00"),
}


def timestamp_window_slice(
    timestamps: np.ndarray,
    start: str,
    end: str,
) -> tuple[int, int] | None:
    """Return half-open ``[i0, i1)`` into ``timestamps`` for ``[start, end)`` UTC.

    ``None`` when the slice has fewer than 2 bars (fail closed).
    """
    ts = pd.to_datetime(np.asarray(timestamps).reshape(-1), utc=True, errors="coerce")
    if len(ts) < 2 or bool(ts.isna().any()):
        return None
    t0 = pd.Timestamp(start, tz="UTC")
    t1 = pd.Timestamp(end, tz="UTC")
    mask = (ts >= t0) & (ts < t1)
    idx = np.flatnonzero(mask)
    if idx.size < 2:
        return None
    return int(idx[0]), int(idx[-1]) + 1


def path_metrics(returns: np.ndarray) -> dict[str, float]:
    r = np.asarray(returns, dtype=np.float64).reshape(-1)
    r = r[np.isfinite(r)]
    if not r.size:
        return {"total_return": 0.0, "max_drawdown": 0.0, "var_95": 0.0, "cvar_95": 0.0}
    equity = np.cumprod(np.r_[1.0, 1.0 + r])
    losses = -r
    var = float(np.percentile(losses, 95))
    tail = losses[losses >= var]
    return {
        "total_return": float(equity[-1] - 1.0),
        "max_drawdown": max_drawdown(equity),
        "var_95": var,
        "cvar_95": float(tail.mean()) if tail.size else var,
    }


def run_historical_windows(
    step_returns: np.ndarray,
    timestamps: np.ndarray,
    windows: dict[str, tuple[str, str]],
) -> dict[str, Any]:
    """Evaluate named UTC historical windows; fail closed when unavailable."""
    ts = pd.to_datetime(np.asarray(timestamps).reshape(-1), utc=True, errors="coerce")
    r = np.asarray(step_returns, dtype=np.float64).reshape(-1)
    if len(ts) != len(r) or ts.isna().any():
        return {
            "source": "historical",
            "available": False,
            "all_named_windows_available": False,
            "reason": "timestamp/return mismatch",
            "scenarios": {},
        }
    scenarios: dict[str, Any] = {}
    for name, (start, end) in windows.items():
        mask = (ts >= pd.Timestamp(start, tz="UTC")) & (ts < pd.Timestamp(end, tz="UTC"))
        if int(mask.sum()) < 2:
            scenarios[name] = {"available": False, "n": int(mask.sum())}
        else:
            scenarios[name] = {"available": True, "n": int(mask.sum()), **path_metrics(r[mask])}
    any_ok = any(bool(v.get("available")) for v in scenarios.values()) if scenarios else False
    all_ok = bool(scenarios) and all(bool(v.get("available")) for v in scenarios.values())
    return {
        "source": "historical",
        "available": any_ok,
        "all_named_windows_available": all_ok,
        "scenarios": scenarios,
    }

def run_stress_scenarios(step_returns: np.ndarray, *, shocks: dict[str, float] | None = None) -> dict[str, Any]:
    """Evaluate deterministic proxies without claiming historical coverage."""
    r = np.asarray(step_returns, dtype=np.float64).reshape(-1)
    shocks = shocks or {"2008_proxy": -0.05, "2020_proxy": -0.08, "2022_proxy": -0.04}
    out: dict[str, Any] = {"source": "synthetic_proxy", "available": False, "scenarios": {}}
    for name, shock in shocks.items():
        shocked = r.copy()
        if shocked.size:
            shocked[0] += float(shock)
        out["scenarios"][name] = path_metrics(shocked)
    return out
