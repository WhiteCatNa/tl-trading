"""Multi-symbol OKX data collection into parquet."""

from __future__ import annotations

import time
from pathlib import Path

import pandas as pd
from loguru import logger

from tl_trading.config import AppConfig, SymbolSpec
from tl_trading.data.okx_client import OkxClient
from tl_trading.data.storage import load_ohlcv, raw_path, save_ohlcv


def _ts_ms(ts: pd.Timestamp) -> int:
    t = pd.Timestamp(ts)
    if t.tzinfo is None:
        t = t.tz_localize("UTC")
    else:
        t = t.tz_convert("UTC")
    return int(t.timestamp() * 1000)


def _concat_ohlcv(parts: list[pd.DataFrame]) -> pd.DataFrame:
    nonempty = [p for p in parts if p is not None and not p.empty]
    if not nonempty:
        return pd.DataFrame()
    out = pd.concat(nonempty, ignore_index=True)
    if "ts" in out.columns:
        out["ts"] = pd.to_datetime(out["ts"], utc=True)
        out = out.sort_values("ts").drop_duplicates("ts").reset_index(drop=True)
    return out


def collect_symbol(
    client: OkxClient,
    symbol: SymbolSpec,
    timeframe: str,
    since_ms: int,
    raw_dir: str | Path,
    use_funding: bool = False,
    *,
    full_refresh: bool = False,
    max_bars: int = 60_000,
) -> Path:
    logger.info("Collecting {} ({}) ...", symbol.okx_id, timeframe)
    path = raw_path(raw_dir, symbol.okx_id, timeframe)
    existing = pd.DataFrame()
    if not full_refresh and path.exists():
        try:
            existing = load_ohlcv(path)
        except Exception as exc:
            logger.warning("Could not load existing {}: {}", path, exc)
            existing = pd.DataFrame()

    fetch_since = int(since_ms)
    prefix = pd.DataFrame()
    if not existing.empty and "ts" in existing.columns:
        last_ms = _ts_ms(pd.to_datetime(existing["ts"], utc=True).max())
        first_ms = _ts_ms(pd.to_datetime(existing["ts"], utc=True).min())
        overlap_ms = 2 * 86400 * 1000
        fetch_since = max(int(since_ms), last_ms - overlap_ms)
        logger.info(
            "Incremental {} tail from {} (existing {} bars, last_ms={})",
            symbol.okx_id,
            fetch_since,
            len(existing),
            last_ms,
        )
        if first_ms > int(since_ms) + 3 * 3600 * 1000:
            logger.info("Backfilling {} prefix {} → {}", symbol.okx_id, since_ms, first_ms)
            prefix = client.fetch_ohlcv_range(
                okx_id=symbol.okx_id,
                ccxt_symbol=symbol.ccxt_symbol,
                timeframe=timeframe,
                since_ms=int(since_ms),
                until_ms=first_ms,
                max_bars=max_bars,
            )

    df = client.fetch_ohlcv_range(
        okx_id=symbol.okx_id,
        ccxt_symbol=symbol.ccxt_symbol,
        timeframe=timeframe,
        since_ms=fetch_since,
        max_bars=max_bars,
    )
    df = _concat_ohlcv([prefix, existing, df])
    if df.empty:
        raise RuntimeError(f"No OHLCV data for {symbol.okx_id}")

    if use_funding:
        fund = client.fetch_funding_history(symbol.ccxt_symbol, since_ms=since_ms, limit=500)
        if not fund.empty:
            df = pd.merge_asof(
                df.sort_values("ts"),
                fund.sort_values("ts"),
                on="ts",
                direction="backward",
            )
            df["funding"] = df["funding"].fillna(0.0)
        else:
            df["funding"] = 0.0
    else:
        df["funding"] = 0.0

    path = raw_path(raw_dir, symbol.okx_id, timeframe)
    save_ohlcv(df, path)
    logger.info("Saved {} bars → {}", len(df), path)
    return path


def collect_universe(
    cfg: AppConfig,
    client: OkxClient | None = None,
    *,
    full_refresh: bool = False,
) -> dict[str, Path]:
    client = client or OkxClient(demo=True)
    since_ms = int((time.time() - cfg.lookback_days * 86400) * 1000)
    logger.info(
        "Collecting {} days of {} history from OKX (full_refresh={})",
        cfg.lookback_days,
        cfg.timeframe,
        full_refresh,
    )
    Path(cfg.raw_dir).mkdir(parents=True, exist_ok=True)
    out: dict[str, Path] = {}
    for sym in cfg.symbols:
        try:
            out[sym.okx_id] = collect_symbol(
                client=client,
                symbol=sym,
                timeframe=cfg.timeframe,
                since_ms=since_ms,
                raw_dir=cfg.raw_dir,
                use_funding=cfg.features.use_funding,
                full_refresh=full_refresh,
            )
        except Exception as e:
            logger.error("Failed {}: {}", sym.okx_id, e)
    return out


def load_aligned_universe(
    cfg: AppConfig,
    min_symbols: int = 5,
    min_bars: int = 2000,
    drop_short_to_extend: bool = True,
) -> dict[str, pd.DataFrame]:
    """Load raw parquets and align to common timestamps (inner join on ts).

    If the strict intersection is short (one coin truncates everyone), optionally
    drop the shortest histories until we reach ``min_bars`` while keeping at
    least ``min_symbols``. This maximizes usable sample for CS strategies.
    """
    frames: dict[str, pd.DataFrame] = {}
    for sym in cfg.symbols:
        path = raw_path(cfg.raw_dir, sym.okx_id, cfg.timeframe)
        if not path.exists():
            logger.warning("Missing raw file {}", path)
            continue
        df = load_ohlcv(path)
        if "funding" not in df.columns:
            df["funding"] = 0.0
        frames[sym.okx_id] = df.set_index("ts").sort_index()

    if not frames:
        raise FileNotFoundError("No raw data found. Run collect_data first.")

    def _intersect(keys: list[str]):
        common = None
        for k in keys:
            idx = frames[k].index
            common = idx if common is None else common.intersection(idx)
        return common

    keys = sorted(frames.keys(), key=lambda k: len(frames[k]), reverse=True)
    common = _intersect(keys)
    dropped: list[str] = []

    if drop_short_to_extend and (common is None or len(common) < min_bars):
        # greedily drop shortest series first
        ordered_short_first = sorted(frames.keys(), key=lambda k: len(frames[k]))
        active = list(frames.keys())
        for k in ordered_short_first:
            if len(active) <= min_symbols:
                break
            common = _intersect(active)
            if common is not None and len(common) >= min_bars:
                break
            active.remove(k)
            dropped.append(k)
            logger.warning(
                "Dropping short history {} ({} bars) to extend alignment",
                k,
                len(frames[k]),
            )
        keys = active
        common = _intersect(keys)

    if common is None or len(common) < 100:
        raise RuntimeError(f"Insufficient aligned bars: {0 if common is None else len(common)}")

    common = common.sort_values()
    aligned = {k: frames[k].loc[common].copy() for k in keys}
    logger.info(
        "Aligned universe: {} symbols, {} bars (dropped={})",
        len(aligned),
        len(common),
        dropped or "none",
    )
    return aligned
