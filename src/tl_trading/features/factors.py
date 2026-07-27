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
    roll_min = close.rolling(48, min_periods=12).min()
    out["dd_48"] = close / roll_max - 1.0

    # --- additional CS factors (causal rolling only) ---
    # Momentum acceleration: intermediate vs longer horizon
    if 24 in ret_windows and 72 in ret_windows:
        out["mom_accel"] = out["mom_24"] - out["mom_72"]
    elif "mom_24" in out.columns and "mom_6" in out.columns:
        out["mom_accel"] = out["mom_24"] - out["mom_6"]

    # Return skewness (lottery / crash asymmetry)
    out["ret_skew_48"] = ret1.rolling(48, min_periods=16).skew()

    # Lag-1 autocorrelation (trendiness vs chop)
    out["ret_ac1_24"] = ret1.rolling(24, min_periods=12).corr(ret1.shift(1))

    # Vol regime: short vol / long vol (>1 = expanding risk)
    vol_s = rolling_vol(ret1, 6)
    vol_l = rolling_vol(ret1, 48)
    out["vol_ratio"] = vol_s / (vol_l + 1e-12)
    out["neg_vol_ratio"] = -out["vol_ratio"]  # prefer calm / compressing vol when longing quality

    # Position in 48h range: breakout proximity [-1 low, +1 high]
    span = (roll_max - roll_min).replace(0, np.nan)
    out["range_pos_48"] = 2.0 * (close - roll_min) / span - 1.0

    # Range compression: narrow range = squeeze (then CS for expansion names)
    out["range_compress"] = -span / close.replace(0, np.nan)

    # Volume-price trend momentum (cumulative r*vol change)
    vpt = (ret1 * volume).cumsum()
    out["vpt_mom_24"] = vpt - vpt.shift(24)

    # Upside participation: positive-bar volume share
    pos = (ret1 > 0).astype(float)
    out["up_vol_share"] = (pos * volume).rolling(24, min_periods=8).sum() / (
        volume.rolling(24, min_periods=8).sum() + 1e-12
    )

    # Efficiency ratio (Kaufman): net move / path length
    net = (close - close.shift(24)).abs()
    path = ret1.abs().rolling(24, min_periods=8).sum()
    out["efficiency_24"] = net / (path * close.shift(24).abs() + 1e-12)

    # --- batch 2: risk-adjusted / microstructure-lite (still OHLCV-only, causal) ---
    vol6 = rolling_vol(ret1, 6)
    vol24 = out[f"vol_{vol_window}"]

    # Risk-adjusted momentum (information-ratio style) — often more stable than raw mom
    if "mom_24" in out.columns:
        out["ir_mom_24"] = out["mom_24"] / (vol24 + 1e-12)
    if "mom_72" in out.columns:
        out["ir_mom_72"] = out["mom_72"] / (rolling_vol(ret1, 72) + 1e-12)

    # Vol-scaled short-term reversal (stronger signal when move is large vs local vol)
    out["rev_strength"] = -ret1 / (vol6 + 1e-12)

    # Garman-Klass range vol proxy (H/L/O/C, causal at bar close)
    open_px = df["open"].astype(float)
    hl = np.log((high / low).replace(0, np.nan))
    co = np.log((close / open_px.replace(0, np.nan)))
    gk = 0.5 * hl**2 - (2.0 * np.log(2.0) - 1.0) * co**2
    out["gk_vol"] = np.sqrt(gk.clip(lower=0.0).rolling(24, min_periods=8).mean())
    out["neg_gk_vol"] = -out["gk_vol"]

    # Candle body / wicks (cross-sectional structure)
    body = (close - open_px).abs()
    rng = (high - low).replace(0, np.nan)
    out["body_ratio"] = body / rng
    out["upper_wick"] = (high - np.maximum(close, open_px)) / rng
    out["lower_wick"] = (np.minimum(close, open_px) - low) / rng
    out["oc_ret"] = np.log((close / open_px.replace(0, np.nan)))

    # Skip-style momentum: longer trend without intermediate (classic equity "skip month" lite)
    if "mom_168" in out.columns and "mom_24" in out.columns:
        out["mom_skip"] = out["mom_168"] - out["mom_24"]

    # Breakout proximity: distance to 48h high (positive = near highs)
    out["breakout_48"] = close / roll_max - 1.0

    # Liquid momentum: prefer mom in more liquid names (CS will rank)
    out["liq_mom_24"] = out.get("mom_24", log_returns(close, 24)) * out["neg_amihud"].clip(lower=-5, upper=5)

    # Trend intensity: |mom| / path vol (directional conviction)
    if "mom_24" in out.columns:
        out["trend_intensity"] = out["mom_24"].abs() / (vol24 + 1e-12)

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
            "mom_accel",
            "mom_skip",
            "ir_mom_24",
            "ir_mom_72",
            "resid_mom_24",
            "resid_mom_72",
            "rel_str_24",
            "vpt_mom_24",
            "efficiency_24",
            "liq_mom_24",
            "trend_intensity",
            "breakout_48",
        ],
        "reversal": ["ret_1", "resid_1", "ret_ac1_24", "rev_strength", "oc_ret"],
        "risk": [
            "vol_24",
            "dvol_24",
            "neg_vol",
            "dd_48",
            "hl_range",
            "vol_ratio",
            "neg_vol_ratio",
            "ret_skew_48",
            "range_compress",
            "gk_vol",
            "neg_gk_vol",
        ],
        "liquidity": ["amihud", "neg_amihud", "vol_shock", "up_vol_share"],
        "quality": [
            "trend_consistency",
            "rsi",
            "range_pos_48",
            "efficiency_24",
            "body_ratio",
            "lower_wick",
            "upper_wick",
        ],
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
