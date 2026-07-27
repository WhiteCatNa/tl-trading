"""Robustness helpers: retries, safe JSON, demo guards, numeric sanitizers."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Callable, TypeVar

import numpy as np
from loguru import logger

T = TypeVar("T")


def retry_call(
    fn: Callable[[], T],
    *,
    retries: int = 3,
    delay: float = 0.6,
    backoff: float = 1.8,
    label: str = "op",
    default: T | None = None,
    raise_on_fail: bool = False,
) -> T | None:
    """Retry transient network/API failures with exponential backoff."""
    last: Exception | None = None
    wait = delay
    for i in range(max(1, retries)):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001 — intentional broad catch at boundary
            last = e
            logger.warning("{} failed ({}/{}): {}", label, i + 1, retries, e)
            if i + 1 < retries:
                time.sleep(wait)
                wait *= backoff
    if raise_on_fail and last is not None:
        raise last
    return default


def safe_float(x: Any, default: float = 0.0) -> float:
    try:
        v = float(x)
        if not np.isfinite(v):
            return default
        return v
    except Exception:
        return default


def sanitize_weights(w: np.ndarray, n: int | None = None) -> np.ndarray:
    """Finite, fixed-length weight vector; NaN/inf → 0."""
    arr = np.asarray(w, dtype=np.float64).reshape(-1)
    if n is not None:
        n = int(n)
        if n < 0:
            n = 0
        if arr.size < n:
            arr = np.pad(arr, (0, n - arr.size))
        elif arr.size > n:
            arr = arr[:n]
    arr = np.where(np.isfinite(arr), arr, 0.0)
    return arr


def finite_or(x: Any, default: float = 0.0) -> float:
    """Alias of safe_float for call-site clarity."""
    return safe_float(x, default)


def atomic_write_json(path: str | Path, payload: Any) -> Path:
    """Write JSON atomically to avoid half-written dashboard files."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    text = json.dumps(payload, ensure_ascii=False, default=str)
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)
    return path


def assert_demo_credentials(creds: dict[str, str]) -> None:
    demo = str(creds.get("demo", "1")).lower() in ("1", "true", "yes")
    if not demo:
        raise RuntimeError("OKX_DEMO must be 1 — refusing non-demo credentials")
    if not (creds.get("apiKey") and creds.get("secret") and creds.get("password")):
        raise RuntimeError("Missing OKX_API_KEY / OKX_API_SECRET / OKX_API_PASSPHRASE")


def clip_order_notional(notional: float, *, min_n: float = 10.0, max_n: float = 50_000.0) -> float:
    """Clamp |notional| into [min_n, max_n]; floor small non-zero to min_n (keep sign).

    Zero / non-finite → 0 (no order). 0 < |n| < min_n → ±min_n. |n| > max_n → ±max_n.
    """
    v = safe_float(notional, 0.0)
    if not np.isfinite(v) or abs(v) < 1e-12:
        return 0.0
    sign = 1.0 if v >= 0 else -1.0
    n = abs(v)
    if n < float(min_n):
        n = float(min_n)
    n = min(n, float(max_n))
    return float(sign * n)
