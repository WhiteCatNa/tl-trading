"""Core portfolio / meta math tuned for cross-sectional multi-agent system."""

from __future__ import annotations

import numpy as np


def project_market_neutral(
    action: np.ndarray,
    target_gross: float = 1.0,
    eps: float = 1e-8,
) -> np.ndarray:
    """Dollar-neutral projection: sum(w)≈0, sum(|w|)≈target_gross.

    Non-finite scores (NaN/inf) are zeroed before projection so a bad factor
    column cannot poison the whole book into all-NaN weights.
    """
    a = np.asarray(action, dtype=np.float64).reshape(-1)
    a = np.where(np.isfinite(a), a, 0.0)
    if a.size == 0:
        return a
    tg = float(target_gross)
    if not np.isfinite(tg) or tg < 0:
        tg = 0.0
    w = a - np.mean(a)
    l1 = float(np.sum(np.abs(w)))
    if l1 < eps or tg <= eps:
        return np.zeros_like(w)
    return (w / l1 * tg).astype(np.float64)


def smooth_weights(
    prev: np.ndarray,
    target: np.ndarray,
    alpha: float = 0.25,
    target_gross: float = 1.0,
    eps: float = 1e-8,
) -> np.ndarray:
    """EMA blend toward target then re-project to market-neutral.

    alpha=1 → full rebalance every bar (max turnover).
    alpha=0.25 → ~4-bar half-life, much lower turnover / costs.
    Non-finite entries in prev/target are treated as 0.
    """
    alpha = float(np.clip(alpha, 0.0, 1.0))
    if not np.isfinite(alpha):
        alpha = 1.0
    p = np.asarray(prev, dtype=np.float64).reshape(-1)
    t = np.asarray(target, dtype=np.float64).reshape(-1)
    p = np.where(np.isfinite(p), p, 0.0)
    t = np.where(np.isfinite(t), t, 0.0)
    if p.shape != t.shape:
        return project_market_neutral(t, target_gross=target_gross, eps=eps)
    blended = (1.0 - alpha) * p + alpha * t
    return project_market_neutral(blended, target_gross=target_gross, eps=eps)


def gate_rebalance(
    prev: np.ndarray,
    target: np.ndarray,
    min_l1: float = 0.12,
    target_gross: float = 1.0,
) -> np.ndarray:
    """Hold previous book unless L1 change exceeds min_l1 (skip noise trades)."""
    p = np.asarray(prev, dtype=np.float64).reshape(-1)
    p = np.where(np.isfinite(p), p, 0.0)
    t = project_market_neutral(target, target_gross=target_gross)
    if p.shape != t.shape:
        return t
    thr = float(min_l1) if np.isfinite(float(min_l1)) else 0.0
    if float(np.sum(np.abs(t - p))) < thr:
        return p.copy()
    return t


def project_beta_neutral(
    action: np.ndarray,
    betas: np.ndarray,
    target_gross: float = 1.0,
    eps: float = 1e-8,
) -> np.ndarray:
    """Dollar + approximate beta-neutral (residualize against beta vector)."""
    a = np.asarray(action, dtype=np.float64).reshape(-1)
    b = np.asarray(betas, dtype=np.float64).reshape(-1)
    if b.shape != a.shape:
        return project_market_neutral(a, target_gross=target_gross, eps=eps)
    # remove cash + beta components
    ones = np.ones_like(a)
    # Gram-Schmidt on [ones, b]
    u1 = ones / (np.linalg.norm(ones) + eps)
    b2 = b - np.dot(b, u1) * u1
    n2 = np.linalg.norm(b2)
    if n2 < eps:
        return project_market_neutral(a, target_gross=target_gross, eps=eps)
    u2 = b2 / n2
    w = a - np.dot(a, u1) * u1 - np.dot(a, u2) * u2
    l1 = np.sum(np.abs(w))
    if l1 < eps:
        return np.zeros_like(w)
    return (w / l1 * float(target_gross)).astype(np.float64)


def signal_correlation(w1: np.ndarray, w2: np.ndarray, eps: float = 1e-8) -> float:
    x = np.asarray(w1, dtype=np.float64).reshape(-1)
    y = np.asarray(w2, dtype=np.float64).reshape(-1)
    x = x - x.mean()
    y = y - y.mean()
    den = (np.linalg.norm(x) * np.linalg.norm(y)) + eps
    return float(np.clip(np.dot(x, y) / den, -1.0, 1.0))


def diversity_adjusted_weights(
    agent_raw: dict[str, float],
    weight_matrix: dict[str, np.ndarray],
    corr_penalty: float = 0.5,
    eps: float = 1e-8,
) -> dict[str, float]:
    """Down-weight agents whose portfolios are highly correlated with others.

    score_i' = score_i / (1 + corr_penalty * mean_j≠i max(corr_ij, 0))
    """
    names = [k for k in agent_raw if k in weight_matrix]
    if not names:
        return dict(agent_raw)
    adj: dict[str, float] = {}
    for i, ni in enumerate(names):
        corrs = []
        for j, nj in enumerate(names):
            if i == j:
                continue
            c = signal_correlation(weight_matrix[ni], weight_matrix[nj])
            corrs.append(max(c, 0.0))
        mean_pos = float(np.mean(corrs)) if corrs else 0.0
        adj[ni] = float(agent_raw[ni]) / (1.0 + corr_penalty * mean_pos + eps)
    # keep agents not in matrix unchanged
    for k, v in agent_raw.items():
        if k not in adj:
            adj[k] = float(v)
    total = sum(max(v, 0.0) for v in adj.values())
    if total < eps:
        n = max(len(adj), 1)
        return {k: 1.0 / n for k in adj}
    return {k: max(v, 0.0) / total for k, v in adj.items()}


def shrink_to_equal(weights: np.ndarray, intensity: float = 0.0) -> np.ndarray:
    """Blend toward equal long/short book for stability (intensity in [0,1])."""
    w = np.asarray(weights, dtype=np.float64).reshape(-1)
    intensity = float(np.clip(intensity, 0.0, 1.0))
    if intensity <= 0:
        return w
    n = w.shape[0]
    # equal dollar-neutral: +g/(n) on half is hard; use sign-preserving equal |w|
    target = project_market_neutral(np.linspace(1, -1, n), target_gross=float(np.sum(np.abs(w)) or 1.0))
    return (1.0 - intensity) * w + intensity * target


def bars_per_calendar_day(timeframe: str) -> int:
    """Bars in one UTC calendar day for daily-loss accounting.

    Unknown / empty timeframe → 24 (1H default). Never returns 0.
    """
    raw = str(timeframe or "").strip()
    if not raw:
        return 24
    tf = raw.upper()
    mapping = {
        "1M": 24 * 60,
        "5M": 24 * 12,
        "15M": 24 * 4,
        "30M": 24 * 2,
        "1H": 24,
        "2H": 12,
        "4H": 6,
        "6H": 4,
        "12H": 2,
        "1D": 1,
        "1W": 1,  # weekly bars: treat as 1 "day unit" for kill switch pacing
    }
    # lowercase minute forms (e.g. 15m)
    if raw.endswith("m") and not raw.endswith("M") and not raw.endswith("mo"):
        try:
            mins = int(raw[:-1])
            if mins > 0:
                return max(1, (24 * 60) // mins)
        except ValueError:
            pass
    if tf.endswith("H") and tf[:-1].isdigit():
        h = int(tf[:-1])
        if h > 0:
            return max(1, 24 // h)
    return max(1, int(mapping.get(tf, 24)))


def annualize_factor(timeframe: str) -> float:
    tf = timeframe.upper()
    mapping = {
        "1M": 252 * 24 * 60,
        "5M": 252 * 24 * 12,
        "15M": 252 * 24 * 4,
        "30M": 252 * 24 * 2,
        "1H": 252 * 24,
        "2H": 252 * 12,
        "4H": 252 * 6,
        "1D": 252,
    }
    return float(mapping.get(tf, 252 * 24))
