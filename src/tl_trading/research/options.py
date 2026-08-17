"""Validated ingestion for externally supplied options volatility data."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

_REQUIRED = {"ts", "symbol", "expiry", "iv", "delta", "gamma", "vega", "theta", "bid", "ask"}


def load_options_volatility(path: str | Path) -> pd.DataFrame:
    """Load options observations; reject incomplete or non-causal records."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(p)
    df = pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p)
    missing = sorted(_REQUIRED - set(df.columns))
    if missing:
        raise ValueError(f"options dataset missing columns: {missing}")
    out = df.copy()
    out["ts"] = pd.to_datetime(out["ts"], utc=True, errors="raise")
    out["expiry"] = pd.to_datetime(out["expiry"], utc=True, errors="raise")
    if (out["expiry"] <= out["ts"]).any():
        raise ValueError("options expiry must be after observation timestamp")
    numeric = ["iv", "delta", "gamma", "vega", "theta", "bid", "ask"]
    out[numeric] = out[numeric].apply(pd.to_numeric, errors="raise")
    if (out["bid"] < 0).any() or (out["ask"] < out["bid"]).any() or (out["iv"] <= 0).any():
        raise ValueError("invalid options quote or implied volatility")
    return out.sort_values(["ts", "symbol", "expiry"]).drop_duplicates(
        ["ts", "symbol", "expiry"], keep="last"
    ).reset_index(drop=True)
