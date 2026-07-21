"""Cross-sectional transforms (per timestamp across assets)."""

from __future__ import annotations

import numpy as np


def cs_zscore(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """x: (T, N) or (N,) → same shape, cross-sectional z-score."""
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim == 1:
        mu = np.nanmean(arr)
        sd = np.nanstd(arr)
        return (arr - mu) / (sd + eps)
    mu = np.nanmean(arr, axis=1, keepdims=True)
    sd = np.nanstd(arr, axis=1, keepdims=True)
    return (arr - mu) / (sd + eps)


def cs_rank(x: np.ndarray) -> np.ndarray:
    """Cross-sectional rank mapped to approximately [-1, 1]."""
    arr = np.asarray(x, dtype=np.float64)

    def _rank_1d(row: np.ndarray) -> np.ndarray:
        n = row.shape[0]
        if n <= 1:
            return np.zeros_like(row)
        order = row.argsort().argsort().astype(np.float64)
        return order / (n - 1) * 2.0 - 1.0

    if arr.ndim == 1:
        return _rank_1d(arr)
    return np.vstack([_rank_1d(arr[t]) for t in range(arr.shape[0])])


def apply_cross_section(panel: np.ndarray, method: str = "zscore") -> np.ndarray:
    """Apply CS transform independently on each feature channel.

    panel: (T, N, F)
    """
    t, n, f = panel.shape
    out = np.empty_like(panel, dtype=np.float64)
    fn = cs_zscore if method == "zscore" else cs_rank
    for i in range(f):
        out[:, :, i] = fn(panel[:, :, i])
    # replace nan/inf
    out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
    return out.astype(np.float32)
