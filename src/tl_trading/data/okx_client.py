"""OKX market data client via ccxt + native history-candles pagination."""

from __future__ import annotations

import time
from typing import Any

import ccxt
import pandas as pd
import requests
from loguru import logger

OKX_HISTORY_CANDLES = "https://www.okx.com/api/v5/market/history-candles"
OKX_CANDLES = "https://www.okx.com/api/v5/market/candles"


# OKX bar string mapping from our timeframe labels
TIMEFRAME_TO_OKX_BAR = {
    "1m": "1m",
    "3m": "3m",
    "5m": "5m",
    "15m": "15m",
    "30m": "30m",
    "1H": "1H",
    "2H": "2H",
    "4H": "4H",
    "6H": "6H",
    "12H": "12H",
    "1D": "1D",
    "1W": "1W",
}


def timeframe_to_ms(timeframe: str) -> int:
    tf = timeframe.upper()
    unit = tf[-1]
    n = int(tf[:-1])
    if unit == "M" and tf.endswith("M") and not tf.endswith("MO"):
        # ambiguous: treat lowercase m as minute in our configs we use 1H/1D
        pass
    mapping_ms = {
        "1M": 60_000,
        "3M": 180_000,
        "5M": 300_000,
        "15M": 900_000,
        "30M": 1_800_000,
        "1H": 3_600_000,
        "2H": 7_200_000,
        "4H": 14_400_000,
        "6H": 21_600_000,
        "12H": 43_200_000,
        "1D": 86_400_000,
        "1W": 604_800_000,
    }
    # also accept ccxt style
    mapping_ms.update(
        {
            "1M": 60_000,  # will be overridden below if minute
        }
    )
    if timeframe.endswith("m") and not timeframe.endswith("M"):
        return int(timeframe[:-1]) * 60_000
    if timeframe.endswith("h"):
        return int(timeframe[:-1]) * 3_600_000
    if timeframe.endswith("d"):
        return int(timeframe[:-1]) * 86_400_000
    key = timeframe if timeframe in mapping_ms else timeframe.upper()
    if key not in mapping_ms:
        # try ccxt parse via simple rules
        if key.endswith("H"):
            return int(key[:-1]) * 3_600_000
        if key.endswith("D"):
            return int(key[:-1]) * 86_400_000
        raise ValueError(f"Unsupported timeframe: {timeframe}")
    return mapping_ms[key]


class OkxClient:
    """Public market data + optional private trading client."""

    def __init__(
        self,
        api_key: str = "",
        secret: str = "",
        password: str = "",
        demo: bool = True,
        enable_rate_limit: bool = True,
    ) -> None:
        opts: dict[str, Any] = {
            "apiKey": api_key or None,
            "secret": secret or None,
            "password": password or None,
            "enableRateLimit": enable_rate_limit,
            "options": {
                "defaultType": "swap",
            },
        }
        self.exchange = ccxt.okx(opts)
        self.demo = demo
        if demo and api_key:
            # OKX demo trading endpoint
            self.exchange.set_sandbox_mode(True)
            # Some ccxt versions need explicit demo header
            try:
                self.exchange.headers = {**(self.exchange.headers or {}), "x-simulated-trading": "1"}
            except Exception:
                pass
        self._markets_loaded = False

    def load_markets(self) -> None:
        if not self._markets_loaded:
            self.exchange.load_markets()
            self._markets_loaded = True

    def fetch_ohlcv_ccxt(
        self,
        ccxt_symbol: str,
        timeframe: str = "1h",
        since_ms: int | None = None,
        limit: int = 100,
    ) -> list[list]:
        self.load_markets()
        # ccxt uses lowercase h for hours typically
        tf = timeframe.replace("H", "h").replace("D", "d")
        return self.exchange.fetch_ohlcv(ccxt_symbol, timeframe=tf, since=since_ms, limit=limit)

    def fetch_history_candles(
        self,
        okx_id: str,
        timeframe: str = "1H",
        since_ms: int | None = None,
        until_ms: int | None = None,
        max_bars: int = 50_000,
        sleep_s: float = 0.15,
    ) -> pd.DataFrame:
        """Paginate OKX history-candles going backward from until_ms (or now)."""
        bar = TIMEFRAME_TO_OKX_BAR.get(timeframe, timeframe)
        all_rows: list[list] = []
        # OKX: after = ts of older pagination cursor (return records earlier than this ts)
        after: str | None = str(until_ms) if until_ms else None
        limit = 100

        while len(all_rows) < max_bars:
            params: dict[str, str] = {
                "instId": okx_id,
                "bar": bar,
                "limit": str(limit),
            }
            if after:
                params["after"] = after
            try:
                resp = requests.get(OKX_HISTORY_CANDLES, params=params, timeout=30)
                resp.raise_for_status()
                payload = resp.json()
            except Exception as e:
                logger.warning("history-candles error for {}: {} — falling back to recent candles", okx_id, e)
                break

            if payload.get("code") not in ("0", 0):
                logger.warning("OKX history-candles code={} msg={}", payload.get("code"), payload.get("msg"))
                break

            batch = payload.get("data") or []
            if not batch:
                break

            all_rows.extend(batch)
            oldest_ts = int(batch[-1][0])
            after = str(oldest_ts)

            if since_ms is not None and oldest_ts <= since_ms:
                break
            if len(batch) < limit:
                break
            time.sleep(sleep_s)

        if not all_rows:
            # fallback: recent candles endpoint
            return self._fetch_recent_candles(okx_id, timeframe, max_bars=min(max_bars, 300))

        df = self._candles_to_df(all_rows)
        if since_ms is not None:
            df = df[df["ts"].astype("int64") // 10**6 >= since_ms]
        if until_ms is not None:
            df = df[df["ts"].astype("int64") // 10**6 <= until_ms]
        return df.sort_values("ts").drop_duplicates("ts").reset_index(drop=True)

    def _fetch_recent_candles(self, okx_id: str, timeframe: str, max_bars: int = 300) -> pd.DataFrame:
        bar = TIMEFRAME_TO_OKX_BAR.get(timeframe, timeframe)
        params = {"instId": okx_id, "bar": bar, "limit": str(min(max_bars, 300))}
        resp = requests.get(OKX_CANDLES, params=params, timeout=30)
        resp.raise_for_status()
        payload = resp.json()
        if payload.get("code") not in ("0", 0):
            raise RuntimeError(f"OKX candles failed: {payload}")
        return self._candles_to_df(payload.get("data") or [])

    @staticmethod
    def _candles_to_df(rows: list[list]) -> pd.DataFrame:
        # [ts, o, h, l, c, vol, volCcy, volCcyQuote, confirm]
        records = []
        for r in rows:
            records.append(
                {
                    "ts": pd.to_datetime(int(r[0]), unit="ms", utc=True),
                    "open": float(r[1]),
                    "high": float(r[2]),
                    "low": float(r[3]),
                    "close": float(r[4]),
                    "volume": float(r[5]),
                }
            )
        if not records:
            return pd.DataFrame(columns=["ts", "open", "high", "low", "close", "volume"])
        return pd.DataFrame.from_records(records)

    def _fetch_ohlcv_ccxt_range(
        self,
        ccxt_symbol: str,
        timeframe: str,
        since_ms: int,
        until_ms: int | None = None,
        max_bars: int = 50_000,
        retries: int = 3,
    ) -> pd.DataFrame:
        """Forward-paginate OHLCV via ccxt with simple retries."""
        self.load_markets()
        tf = timeframe.replace("H", "h").replace("D", "d")
        all_rows: list[list] = []
        cursor = since_ms
        end = until_ms or int(time.time() * 1000)
        tf_ms = timeframe_to_ms(timeframe)
        while cursor < end and len(all_rows) < max_bars:
            batch = None
            last_err: Exception | None = None
            for attempt in range(retries):
                try:
                    batch = self.exchange.fetch_ohlcv(
                        ccxt_symbol, timeframe=tf, since=cursor, limit=100
                    )
                    break
                except Exception as e:
                    last_err = e
                    time.sleep(0.5 * (attempt + 1))
            if batch is None:
                logger.warning("ccxt fetch failed for {} at {}: {}", ccxt_symbol, cursor, last_err)
                break
            if not batch:
                break
            all_rows.extend(batch)
            next_cursor = int(batch[-1][0]) + tf_ms
            if next_cursor <= cursor:
                break
            cursor = next_cursor
            if len(batch) < 2:
                break
            time.sleep(max(self.exchange.rateLimit / 1000.0, 0.12))
        if not all_rows:
            return pd.DataFrame(columns=["ts", "open", "high", "low", "close", "volume"])
        recs = [
            {
                "ts": pd.to_datetime(r[0], unit="ms", utc=True),
                "open": float(r[1]),
                "high": float(r[2]),
                "low": float(r[3]),
                "close": float(r[4]),
                "volume": float(r[5]),
            }
            for r in all_rows
        ]
        df = pd.DataFrame(recs).sort_values("ts").drop_duplicates("ts").reset_index(drop=True)
        if until_ms is not None:
            df = df[df["ts"].astype("int64") // 10**6 <= until_ms]
        return df.reset_index(drop=True)

    def fetch_ohlcv_range(
        self,
        okx_id: str,
        ccxt_symbol: str,
        timeframe: str,
        since_ms: int,
        until_ms: int | None = None,
        max_bars: int = 50_000,
        min_bars_hint: int = 500,
        prefer_ccxt: bool = True,
    ) -> pd.DataFrame:
        """Deep OHLCV fetch. Prefer ccxt forward pagination (more reliable than OKX history SSL)."""
        if prefer_ccxt:
            logger.info("Fetching {} via ccxt pagination from {}", okx_id, since_ms)
            df_ccxt = self._fetch_ohlcv_ccxt_range(
                ccxt_symbol=ccxt_symbol,
                timeframe=timeframe,
                since_ms=since_ms,
                until_ms=until_ms,
                max_bars=max_bars,
            )
            if len(df_ccxt) >= min_bars_hint:
                return df_ccxt
            # top-up with native history if ccxt short
            df_hist = self.fetch_history_candles(
                okx_id=okx_id,
                timeframe=timeframe,
                since_ms=since_ms,
                until_ms=until_ms,
                max_bars=max_bars,
            )
            if df_ccxt.empty:
                return df_hist
            if df_hist.empty:
                return df_ccxt
            return (
                pd.concat([df_ccxt, df_hist], ignore_index=True)
                .sort_values("ts")
                .drop_duplicates("ts")
                .reset_index(drop=True)
            )

        df = self.fetch_history_candles(
            okx_id=okx_id,
            timeframe=timeframe,
            since_ms=since_ms,
            until_ms=until_ms,
            max_bars=max_bars,
        )
        if len(df) >= min_bars_hint:
            return df

        logger.info(
            "History short/empty for {} ({} bars) — ccxt pagination fallback",
            okx_id,
            len(df),
        )
        df_ccxt = self._fetch_ohlcv_ccxt_range(
            ccxt_symbol=ccxt_symbol,
            timeframe=timeframe,
            since_ms=since_ms,
            until_ms=until_ms,
            max_bars=max_bars,
        )
        if df.empty:
            return df_ccxt
        if df_ccxt.empty:
            return df
        return (
            pd.concat([df, df_ccxt], ignore_index=True)
            .sort_values("ts")
            .drop_duplicates("ts")
            .reset_index(drop=True)
        )

    def fetch_funding_history(
        self,
        ccxt_symbol: str,
        since_ms: int | None = None,
        limit: int = 100,
    ) -> pd.DataFrame:
        self.load_markets()
        try:
            rows = self.exchange.fetch_funding_rate_history(ccxt_symbol, since=since_ms, limit=limit)
        except Exception as e:
            logger.warning("funding history unavailable for {}: {}", ccxt_symbol, e)
            return pd.DataFrame(columns=["ts", "funding"])
        recs = [
            {
                "ts": pd.to_datetime(r["timestamp"], unit="ms", utc=True),
                "funding": float(r.get("fundingRate") or 0.0),
            }
            for r in rows
            if r.get("timestamp") is not None
        ]
        if not recs:
            return pd.DataFrame(columns=["ts", "funding"])
        return pd.DataFrame(recs).sort_values("ts").drop_duplicates("ts").reset_index(drop=True)
