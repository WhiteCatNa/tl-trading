"""Classic quant-style factors adapted to crypto cross-section.

Inspired by equity multi-factor practice (AQR/Fama-French style building blocks),
mapped onto liquid crypto perpetuals where fundamental accounts are unavailable:

  Momentum / Reversal  — Jegadeesh-Titman style multi-horizon
  Low-vol / Risk        — BAB-ish: prefer lower vol names in ranking space
  Liquidity            — Amihud illiquidity, volume shock
  Residual momentum    — residualize vs market (BTC) to isolate idiosyncratic drift
  Quality proxy        — trend consistency / payoff asymmetry (no accounting data)
  Cross-asset link     — beta-to-BTC, rolling corr, relative strength vs market

These are **research features**, not guaranteed alpha.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def log_returns(close: pd.Series, window: int = 1) -> pd.Series:
    return np.log(close.astype(float) / close.astype(float).shift(window))


def rolling_vol(ret: pd.Series, window: int) -> pd.Series:
    return ret.rolling(window, min_periods=max(2, window // 2)).std()


def rsi(close: pd.Series, window: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.rolling(window, min_periods=window).mean()
    avg_loss = loss.rolling(window, min_periods=window).mean()
    rs = avg_gain / (avg_loss + 1e-12)
    return 100.0 - (100.0 / (1.0 + rs))


def amihud(ret: pd.Series, volume: pd.Series) -> pd.Series:
    return ret.abs() / (volume.replace(0, np.nan).astype(float) + 1e-12)


def trend_consistency(ret: pd.Series, window: int = 24) -> pd.Series:
    """Fraction of positive bars in window — quality/path proxy."""
    return (ret > 0).astype(float).rolling(window, min_periods=max(2, window // 2)).mean()


def downside_vol(ret: pd.Series, window: int = 24) -> pd.Series:
    neg = ret.clip(upper=0.0)
    return neg.rolling(window, min_periods=max(2, window // 2)).std()


def volume_shock(volume: pd.Series, window: int = 48) -> pd.Series:
    mu = volume.rolling(window, min_periods=max(2, window // 2)).mean()
    sd = volume.rolling(window, min_periods=max(2, window // 2)).std()
    return (volume - mu) / (sd + 1e-12)


def build_asset_features(
    df: pd.DataFrame,
    ret_windows: list[int] | None = None,
    vol_window: int = 24,
    rsi_window: int = 14,
    use_funding: bool = False,
) -> pd.DataFrame:
    """Per-asset factor block (before cross-sectional transform)."""
    # Multi-horizon momentum: short reversal (1) + intermediate (6,24,72,168)
    ret_windows = ret_windows or [1, 6, 24, 72, 168]
    close = df["close"].astype(float)
    high = df["high"].astype(float)
    low = df["low"].astype(float)
    volume = df["volume"].astype(float)
    out = pd.DataFrame(index=df.index)

    ret1 = log_returns(close, 1)
    out["ret_1"] = ret1  # short-term reversal input
    for w in ret_windows:
        if w == 1:
            continue
        out[f"mom_{w}"] = log_returns(close, w)

    # skip short-term in medium mom: mom_24_ex1 ≈ mom_24 - ret_1 (classic ST reverse + LT mom)
    if 24 in ret_windows:
        out["mom_24_ex1"] = log_returns(close, 24) - ret1

    out[f"vol_{vol_window}"] = rolling_vol(ret1, vol_window)
    out["dvol_24"] = downside_vol(ret1, 24)
    # low-vol preference signal = -vol (will be CS ranked later)
    out["neg_vol"] = -out[f"vol_{vol_window}"]
    out["rsi"] = (rsi(close, rsi_window) - 50.0) / 50.0
    out["amihud"] = amihud(ret1, volume)
    out["neg_amihud"] = -out["amihud"]  # prefer liquid names when longing alpha
    out["hl_range"] = (high - low) / close.replace(0, np.nan)
    out["trend_consistency"] = trend_consistency(ret1, 24)
    out["vol_shock"] = volume_shock(volume, 48)
    # max drawdown of price path over 48h (quality/stress)
    roll_max = close.rolling(48, min_periods=12).max()
    out["dd_48"] = close / roll_max - 1.0

    if use_funding and "funding" in df.columns:
        out["funding"] = df["funding"].astype(float).fillna(0.0)

    return out


def add_market_relative_features(
    feat_frames: dict[str, pd.DataFrame],
    aligned: dict[str, pd.DataFrame],
    market_symbol: str | None = None,
    beta_window: int = 72,
) -> dict[str, pd.DataFrame]:
    """Inject cross-asset / co-movement features using a market anchor (default BTC).

    Captures simultaneous K-line co-movement:
      - residual return vs market (idiosyncratic)
      - rolling beta to market
      - rolling corr to market
      - relative strength vs equal-weight market
    """
    symbols = list(feat_frames.keys())
    if not symbols:
        return feat_frames

    # pick market anchor
    mkt = market_symbol
    if mkt is None or mkt not in aligned:
        for cand in symbols:
            if "BTC" in cand.upper():
                mkt = cand
                break
        if mkt is None:
            mkt = symbols[0]

    mkt_close = aligned[mkt]["close"].astype(float)
    mkt_ret = np.log(mkt_close / mkt_close.shift(1))

    # equal-weight market of universe
    ret_mat = []
    for s in symbols:
        c = aligned[s]["close"].astype(float)
        ret_mat.append(np.log(c / c.shift(1)))
    ew = pd.concat(ret_mat, axis=1).mean(axis=1)

    for s in symbols:
        c = aligned[s]["close"].astype(float)
        r = np.log(c / c.shift(1))
        # residual mom 24h: sum of residuals
        # beta via rolling cov/var
        cov = r.rolling(beta_window, min_periods=max(10, beta_window // 3)).cov(mkt_ret)
        var = mkt_ret.rolling(beta_window, min_periods=max(10, beta_window // 3)).var()
        beta = cov / (var + 1e-12)
        resid = r - beta * mkt_ret
        feat_frames[s]["beta_mkt"] = beta
        feat_frames[s]["resid_1"] = resid
        feat_frames[s]["resid_mom_24"] = resid.rolling(24, min_periods=8).sum()
        feat_frames[s]["resid_mom_72"] = resid.rolling(72, min_periods=16).sum()
        feat_frames[s]["corr_mkt"] = r.rolling(beta_window, min_periods=max(10, beta_window // 3)).corr(mkt_ret)
        # relative strength vs EW universe
        feat_frames[s]["rel_str_24"] = (r - ew).rolling(24, min_periods=8).sum()
        feat_frames[s]["rel_str_72"] = (r - ew).rolling(72, min_periods=16).sum()
        # lead-lag proxy: own ret vs lagged market (does coin follow BTC with delay?)
        feat_frames[s]["lag_mkt_sens"] = r.rolling(48, min_periods=12).corr(mkt_ret.shift(1))

    return feat_frames


def factor_groups() -> dict[str, list[str]]:
    """Documentation of factor families for research / reward shaping."""
    return {
        "momentum": [
            "mom_6",
            "mom_24",
            "mom_72",
            "mom_168",
            "mom_24_ex1",
            "resid_mom_24",
            "resid_mom_72",
            "rel_str_24",
        ],
        "reversal": ["ret_1", "resid_1"],
        "risk": ["vol_24", "dvol_24", "neg_vol", "dd_48", "hl_range"],
        "liquidity": ["amihud", "neg_amihud", "vol_shock"],
        "quality": ["trend_consistency", "rsi"],
        "cross_asset": [
            "beta_mkt",
            "corr_mkt",
            "lag_mkt_sens",
            "rel_str_72",
            "pca_load_1",
            "pca_load_2",
            "pca_load_3",
            "pca_score_1",
            "pca_idio",
            "cojump_frac",
            "cojump_agree",
            "sync_up_frac",
            "corr_degree",
            "avg_corr",
            "nbr_resid_avg",
            "graph_resid",
            "vol_share",
            "vol_sync_z",
            "mkt_vol_z",
            "cs_ret_disp",
            "vol_ret_div",
            "vol_conf_mom",
            # note: spec_cluster intentionally NOT a train feature (UI-only snapshot)
        ],
    }
