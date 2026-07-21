"""Feature panel builder: aligned OHLCV → quant factors → CS panel + co-movement."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from loguru import logger

from tl_trading.config import AppConfig
from tl_trading.data.collector import load_aligned_universe
from tl_trading.data.storage import save_panel
from tl_trading.features.cross_section import apply_cross_section
from tl_trading.features.cross_asset import (
    add_cojump_features,
    add_corr_graph_features,
    add_pca_loadings,
    add_volume_sync_features,
    latest_corr_matrix,
)
from tl_trading.features.factors import add_market_relative_features, build_asset_features, factor_groups


def build_feature_panel(cfg: AppConfig) -> dict:
    aligned = load_aligned_universe(cfg)
    # symbols present after smart alignment
    symbols = [s for s in (x.okx_id for x in cfg.symbols) if s in aligned]
    if len(symbols) < 2:
        symbols = list(aligned.keys())
    if len(symbols) < 2:
        raise RuntimeError("Need at least 2 symbols with data")

    use_funding = bool(getattr(cfg.features, "use_funding", False))
    feat_frames: dict[str, pd.DataFrame] = {}
    for sym in symbols:
        feat_frames[sym] = build_asset_features(
            aligned[sym],
            ret_windows=list(cfg.features.ret_windows),
            vol_window=cfg.features.vol_window,
            rsi_window=cfg.features.rsi_window,
            use_funding=use_funding,
        )

    # --- cross-asset stack ---
    # 1) BTC residual / relative strength / lag
    feat_frames = add_market_relative_features(feat_frames, aligned)
    # 2) rolling PCA statistical factors
    feat_frames = add_pca_loadings(feat_frames, aligned, n_components=3, window=168)
    # 3) synchronous jumps / co-breakouts
    feat_frames = add_cojump_features(feat_frames, aligned, z_thresh=2.0, window=24)
    # 4) correlation graph (degree, neighbor residual, clusters)
    feat_frames = add_corr_graph_features(feat_frames, aligned, window=72, corr_edge=0.55)
    # 5) volume synchronization / CS dispersion
    feat_frames = add_volume_sync_features(feat_frames, aligned, window=48)

    # CORR SNAPSHOT FOR UI ONLY — never inject full-sample spectral labels into
    # per-bar training features (that would be look-ahead leakage).
    corr_snap = latest_corr_matrix(aligned, symbols, window=72)

    # Align columns across assets
    feature_names = list(next(iter(feat_frames.values())).columns)
    # belt-and-suspenders: strip any non-causal constant channels if reintroduced
    _FORBIDDEN_TRAIN_FEATURES = {"spec_cluster"}
    feature_names = [c for c in feature_names if c not in _FORBIDDEN_TRAIN_FEATURES]
    for sym in symbols:
        for col in feature_names:
            if col not in feat_frames[sym].columns:
                feat_frames[sym][col] = np.nan
        feat_frames[sym] = feat_frames[sym][feature_names]

    idx = next(iter(feat_frames.values())).index
    t = len(idx)
    n = len(symbols)
    f = len(feature_names)
    raw = np.full((t, n, f), np.nan, dtype=np.float64)
    for j, sym in enumerate(symbols):
        raw[:, j, :] = feat_frames[sym][feature_names].to_numpy(dtype=np.float64)

    valid_mask = ~np.isnan(raw).any(axis=(1, 2))
    closes = np.stack([aligned[s]["close"].to_numpy(dtype=np.float64) for s in symbols], axis=1)
    rets = np.zeros_like(closes)
    rets[:-1] = closes[1:] / closes[:-1] - 1.0
    rets[-1] = 0.0
    valid_mask[-1] = False

    funding = np.stack(
        [
            aligned[s]["funding"].to_numpy(dtype=np.float64)
            if "funding" in aligned[s].columns
            else np.zeros(t)
            for s in symbols
        ],
        axis=1,
    )
    # if funding disabled for modeling, zero it for reward path too when configured
    if not use_funding:
        funding = np.zeros_like(funding)

    warmup = max(
        list(cfg.features.ret_windows)
        + [cfg.features.vol_window, cfg.features.rsi_window, 168, 72]
    )
    if valid_mask.sum() < cfg.seq_len + 50:
        logger.warning(
            "Strict valid mask too small ({}); ffill-only (no bfill — avoids look-ahead)",
            int(valid_mask.sum()),
        )
        for j in range(n):
            for k in range(f):
                s = pd.Series(raw[:, j, k]).ffill()  # no bfill: future leak
                raw[:, j, k] = s.to_numpy()
        # drop remaining leading nans after ffill
        still_bad = np.isnan(raw).any(axis=(1, 2))
        valid_mask = ~still_bad
        valid_mask[:warmup] = False
        valid_mask[-1] = False
        if valid_mask.sum() < 100:
            # last resort zeros only after warmup — still no future fill
            for j in range(n):
                for k in range(f):
                    col = raw[:, j, k]
                    col = np.where(np.isnan(col), 0.0, col)
                    raw[:, j, k] = col
            valid_mask = np.ones(t, dtype=bool)
            valid_mask[:warmup] = False
            valid_mask[-1] = False

    raw = raw[valid_mask]
    rets = rets[valid_mask]
    funding = funding[valid_mask]
    timestamps = idx[valid_mask]

    features = apply_cross_section(raw, method=cfg.features.cs_method)

    # correlation snapshot for dashboard heatmap (last window on full aligned series)
    corr_info = latest_corr_matrix(aligned, symbols, window=72)

    panel = {
        "features": features.astype(np.float32),
        "returns": rets.astype(np.float32),
        "funding": funding.astype(np.float32),
        "timestamps": np.asarray(
            pd.DatetimeIndex(timestamps).tz_convert("UTC").tz_localize(None).astype("datetime64[ns]")
        ),
        "symbols": symbols,
        "feature_names": feature_names,
        "factor_groups": factor_groups(),
        "corr_snapshot": corr_info,
    }
    logger.info(
        "Feature panel ready: T={}, N={}, F={}, groups={}, features={}",
        features.shape[0],
        features.shape[1],
        features.shape[2],
        list(factor_groups().keys()),
        feature_names,
    )
    return panel


def build_and_save(cfg: AppConfig, out_name: str = "panel") -> Path:
    panel = build_feature_panel(cfg)
    path = Path(cfg.feature_dir) / f"{out_name}_{cfg.timeframe}.parquet"
    # storage may not accept factor_groups in npz — strip non-array
    to_save = {k: v for k, v in panel.items() if k not in ("factor_groups", "corr_snapshot")}
    save_panel(path, to_save)
    # side meta
    meta_path = Path(cfg.feature_dir) / f"{out_name}_{cfg.timeframe}_factors.json"
    import json

    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "feature_names": panel["feature_names"],
                "factor_groups": panel.get("factor_groups", {}),
                "symbols": panel["symbols"],
                "T": int(panel["features"].shape[0]),
                "F": int(panel["features"].shape[2]),
                "corr_snapshot": panel.get("corr_snapshot", {}),
            },
            f,
            ensure_ascii=False,
            indent=2,
        )
    logger.info("Saved panel → {} (+ .npz) meta → {}", path, meta_path)
    return path
