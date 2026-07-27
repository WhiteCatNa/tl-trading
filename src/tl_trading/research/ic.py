"""Cross-sectional factor IC utilities (causal: features[t] vs returns[t])."""

from __future__ import annotations

from typing import Any

import numpy as np


def _rank_1d(x: np.ndarray) -> np.ndarray:
    """Average ranks for ties (float ranks, 0..n-1 scale)."""
    x = np.asarray(x, dtype=np.float64)
    n = x.size
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(n, dtype=np.float64)
    ranks[order] = np.arange(n, dtype=np.float64)
    # average ties
    sorted_x = x[order]
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_x[j] == sorted_x[i]:
            j += 1
        if j - i > 1:
            avg = 0.5 * (i + j - 1)
            ranks[order[i:j]] = avg
        i = j
    return ranks


def spearman_corr(a: np.ndarray, b: np.ndarray, min_n: int = 4) -> float:
    """Spearman rank correlation; NaN if insufficient finite pairs."""
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    b = np.asarray(b, dtype=np.float64).reshape(-1)
    if a.shape != b.shape:
        return float("nan")
    m = np.isfinite(a) & np.isfinite(b)
    if int(m.sum()) < min_n:
        return float("nan")
    # constant series → undefined rank corr
    aa, bb = a[m], b[m]
    if float(np.std(aa)) < 1e-15 or float(np.std(bb)) < 1e-15:
        return float("nan")
    ra = _rank_1d(aa)
    rb = _rank_1d(bb)
    ra = ra - ra.mean()
    rb = rb - rb.mean()
    den = float(np.linalg.norm(ra) * np.linalg.norm(rb)) + 1e-12
    return float(np.clip(np.dot(ra, rb) / den, -1.0, 1.0))


def _rank_rows(x: np.ndarray) -> np.ndarray:
    """Average ranks along rows, preserving NaN rows as NaN."""
    x = np.asarray(x, dtype=np.float64)
    out = np.full(x.shape, np.nan, dtype=np.float64)
    finite = np.isfinite(x)
    for i in range(x.shape[0]):
        mask = finite[i]
        if int(mask.sum()) >= 1:
            out[i, mask] = _rank_1d(x[i, mask])
    return out


def _rank_ic_matrix(scores: np.ndarray, returns: np.ndarray) -> np.ndarray:
    """Vectorized per-row Spearman IC for finite, non-constant rows."""
    s = np.asarray(scores, dtype=np.float64)
    r = np.asarray(returns, dtype=np.float64)
    if s.shape != r.shape or s.ndim != 2:
        raise ValueError(f"scores/returns shape mismatch: {s.shape} vs {r.shape}")
    valid = np.isfinite(s) & np.isfinite(r)
    enough = valid.sum(axis=1) >= 4
    sr = _rank_rows(s)
    rr = _rank_rows(r)
    sr_mean = np.divide(
        np.nansum(sr, axis=1), valid.sum(axis=1),
        out=np.zeros(s.shape[0], dtype=np.float64), where=valid.sum(axis=1) > 0,
    )
    rr_mean = np.divide(
        np.nansum(rr, axis=1), valid.sum(axis=1),
        out=np.zeros(s.shape[0], dtype=np.float64), where=valid.sum(axis=1) > 0,
    )
    sr = np.where(valid, sr - sr_mean[:, None], 0.0)
    rr = np.where(valid, rr - rr_mean[:, None], 0.0)
    den = np.linalg.norm(sr, axis=1) * np.linalg.norm(rr, axis=1)
    out = np.full(s.shape[0], np.nan, dtype=np.float64)
    good = enough & (den > 1e-12)
    out[good] = np.clip(np.sum(sr[good] * rr[good], axis=1) / den[good], -1.0, 1.0)
    return out


def rank_ic_series(
    scores: np.ndarray,
    returns: np.ndarray,
    *,
    start: int = 0,
    end: int | None = None,
) -> np.ndarray:
    """Per-bar CS rank IC: corr(scores[t], returns[t]) for t in [start, end).

    Correct label contract (do not invert):
      returns[t] = close[t+1]/close[t]-1  (earned by positions chosen on features[t])
      scores[t]  must use only info ≤ t
    """
    s = np.asarray(scores, dtype=np.float64)
    r = np.asarray(returns, dtype=np.float64)
    if s.ndim != 2 or r.ndim != 2 or s.shape != r.shape:
        raise ValueError(f"scores/returns shape mismatch: {s.shape} vs {r.shape}")
    t_end = int(end if end is not None else s.shape[0])
    t0 = max(int(start), 0)
    t1 = min(t_end, s.shape[0])
    return _rank_ic_matrix(s[t0:t1], r[t0:t1])


def factor_ic_table(
    features: np.ndarray,
    returns: np.ndarray,
    feature_names: list[str],
    *,
    start: int = 0,
    end: int | None = None,
    top_k: int | None = None,
) -> list[dict[str, Any]]:
    """Mean / hit-rate / t-stat style summary of rank IC per factor column.

    t_stat ≈ mean(IC) / (std(IC)/sqrt(n)) with sample std (ddof=1).
    Sorted by |mean_ic| descending.
    """
    X = np.asarray(features, dtype=np.float64)
    r = np.asarray(returns, dtype=np.float64)
    names = [str(n) for n in feature_names]
    if X.ndim != 3:
        raise ValueError(f"features must be (T,N,F), got {X.shape}")
    T, N, F = X.shape
    if r.shape != (T, N):
        raise ValueError(f"returns must be (T,N)={T,N}, got {r.shape}")
    if len(names) != F:
        raise ValueError(f"feature_names len {len(names)} != F={F}")

    rows: list[dict[str, Any]] = []
    for f in range(F):
        series = rank_ic_series(X[:, :, f], r, start=start, end=end)
        finite = series[np.isfinite(series)]
        n = int(finite.size)
        if n < 2:
            mean_ic = float(finite.mean()) if n else 0.0
            std_ic = 0.0
            t_stat = 0.0
            hit = 0.0
        else:
            mean_ic = float(finite.mean())
            std_ic = float(finite.std(ddof=1))
            t_stat = float(mean_ic / (std_ic / np.sqrt(n) + 1e-12))
            hit = float(np.mean(finite > 0.0))
        rows.append(
            {
                "factor": names[f],
                "mean_ic": mean_ic,
                "std_ic": std_ic,
                "t_stat": t_stat,
                "hit_rate": hit,
                "n": n,
            }
        )
    rows.sort(key=lambda d: abs(float(d["mean_ic"])), reverse=True)
    if top_k is not None and top_k > 0:
        rows = rows[: int(top_k)]
    return rows
