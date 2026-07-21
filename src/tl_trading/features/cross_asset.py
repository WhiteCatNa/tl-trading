"""Cross-asset co-movement: PCA factors, co-jumps, correlation graph features,
and cluster-based weight compression.

These capture simultaneous K-line structure across the multi-coin universe
without requiring fundamentals.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from loguru import logger


def _return_matrix(aligned: dict[str, pd.DataFrame], symbols: list[str]) -> pd.DataFrame:
    cols = {}
    for s in symbols:
        c = aligned[s]["close"].astype(float)
        cols[s] = np.log(c / c.shift(1))
    return pd.DataFrame(cols, index=aligned[symbols[0]].index)


def add_pca_loadings(
    feat_frames: dict[str, pd.DataFrame],
    aligned: dict[str, pd.DataFrame],
    n_components: int = 3,
    window: int = 168,
) -> dict[str, pd.DataFrame]:
    """Rolling PCA on the return cross-section → per-asset loadings + factor scores.

    For each time t (after warmup):
      - covariance of last ``window`` returns across assets
      - top-k eigenvectors = loadings (how much each coin loads on stat factors)
      - factor scores = r_t · loading
    """
    symbols = list(feat_frames.keys())
    if len(symbols) < 3:
        return feat_frames

    R = _return_matrix(aligned, symbols)
    T, N = R.shape
    k = int(min(n_components, N))
    # outputs
    load = {f"pca_load_{i+1}": np.full((T, N), np.nan) for i in range(k)}
    score = {f"pca_score_{i+1}": np.full((T, N), np.nan) for i in range(k)}
    # residual variance after projecting out first factor (idiosyncratic intensity)
    idio = np.full((T, N), np.nan)

    vals = R.to_numpy(dtype=np.float64)
    for t in range(window, T):
        block = vals[t - window : t]
        # drop rows with nan
        mask = np.isfinite(block).all(axis=1)
        block = block[mask]
        if block.shape[0] < max(20, window // 4):
            continue
        # center
        X = block - block.mean(axis=0, keepdims=True)
        try:
            # economy SVD on covariance via X
            # loadings from right singular vectors of X
            _, s, vt = np.linalg.svd(X, full_matrices=False)
            V = vt[:k]  # (k, N)
            # current return projection
            r = vals[t]
            if not np.isfinite(r).all():
                continue
            r0 = r - np.nanmean(r)
            for i in range(k):
                load[f"pca_load_{i+1}"][t] = V[i]
                # factor score shared + signed by loading
                f_i = float(np.dot(r0, V[i]))
                score[f"pca_score_{i+1}"][t] = f_i * V[i]
            # residual after PC1
            proj = float(np.dot(r0, V[0])) * V[0]
            idio[t] = r0 - proj
        except np.linalg.LinAlgError:
            continue

    for j, s in enumerate(symbols):
        for i in range(k):
            feat_frames[s][f"pca_load_{i+1}"] = load[f"pca_load_{i+1}"][:, j]
            feat_frames[s][f"pca_score_{i+1}"] = score[f"pca_score_{i+1}"][:, j]
        feat_frames[s]["pca_idio"] = idio[:, j]
        # absolute residual jump
        feat_frames[s]["pca_idio_abs"] = np.abs(idio[:, j])

    logger.info("PCA loadings added: k={} window={}", k, window)
    return feat_frames


def add_cojump_features(
    feat_frames: dict[str, pd.DataFrame],
    aligned: dict[str, pd.DataFrame],
    z_thresh: float = 2.0,
    window: int = 24,
) -> dict[str, pd.DataFrame]:
    """Synchronous jump / co-breakout features.

    - jump_i = |r_i| / rolling_std > z_thresh
    - cojump_frac = fraction of universe jumping same bar
    - cojump_sign = sign agreement with majority of jumpers
    - sync_up / sync_down counts
    """
    symbols = list(feat_frames.keys())
    R = _return_matrix(aligned, symbols)
    vol = R.rolling(window, min_periods=max(5, window // 2)).std()
    z = R / (vol + 1e-12)
    jump = z.abs() > z_thresh  # DataFrame bool
    n = len(symbols)
    cojump_frac = jump.sum(axis=1) / float(n)
    up = (R > 0) & jump
    down = (R < 0) & jump
    sync_up = up.sum(axis=1) / float(n)
    sync_down = down.sum(axis=1) / float(n)

    # majority sign among jumpers
    maj = up.sum(axis=1) - down.sum(axis=1)

    for s in symbols:
        feat_frames[s]["jump_z"] = z[s]
        feat_frames[s]["is_jump"] = jump[s].astype(float)
        feat_frames[s]["cojump_frac"] = cojump_frac  # market-wide, same for all
        feat_frames[s]["sync_up_frac"] = sync_up
        feat_frames[s]["sync_down_frac"] = sync_down
        # +1 if co-jumps with majority direction, -1 if opposite, 0 if no jump
        own_up = up[s].astype(float)
        own_dn = down[s].astype(float)
        agree = np.where(
            jump[s] & (maj > 0) & (own_up > 0),
            1.0,
            np.where(jump[s] & (maj < 0) & (own_dn > 0), 1.0, np.where(jump[s], -1.0, 0.0)),
        )
        feat_frames[s]["cojump_agree"] = agree

    logger.info("Co-jump features added (z_thresh={})", z_thresh)
    return feat_frames


def add_corr_graph_features(
    feat_frames: dict[str, pd.DataFrame],
    aligned: dict[str, pd.DataFrame],
    window: int = 72,
    corr_edge: float = 0.55,
) -> dict[str, pd.DataFrame]:
    """Lightweight graph features from rolling correlation.

    Coins = nodes; edge if corr > corr_edge.
      - degree: how connected is this coin
      - neighbor_resid_avg: average residual mom of neighbors (diffusion / peer pressure)
      - avg_corr: mean corr to rest of universe
      - max_corr: strongest pairwise link
    """
    symbols = list(feat_frames.keys())
    N = len(symbols)
    if N < 3:
        return feat_frames

    R = _return_matrix(aligned, symbols)
    T = len(R)
    # precompute residual mom if present else use ret
    resid = {}
    for s in symbols:
        if "resid_mom_24" in feat_frames[s].columns:
            resid[s] = feat_frames[s]["resid_mom_24"].to_numpy(dtype=np.float64)
        else:
            resid[s] = R[s].rolling(24, min_periods=8).sum().to_numpy(dtype=np.float64)

    degree = np.full((T, N), np.nan)
    avg_corr = np.full((T, N), np.nan)
    max_corr = np.full((T, N), np.nan)
    nbr_avg = np.full((T, N), np.nan)
    cluster_id = np.full((T, N), np.nan)

    vals = R.to_numpy(dtype=np.float64)
    step = max(1, window // 6)  # compute every few bars for speed, ffill later
    last_good = None
    for t in range(window, T):
        if (t - window) % step != 0 and last_good is not None:
            degree[t] = last_good["degree"]
            avg_corr[t] = last_good["avg_corr"]
            max_corr[t] = last_good["max_corr"]
            nbr_avg[t] = last_good["nbr_avg"]
            cluster_id[t] = last_good["cluster_id"]
            continue

        block = vals[t - window : t]
        mask = np.isfinite(block).all(axis=1)
        block = block[mask]
        if block.shape[0] < max(15, window // 4):
            continue
        # correlation matrix
        c = np.corrcoef(block.T)
        if not np.isfinite(c).all():
            c = np.nan_to_num(c, nan=0.0)
        np.fill_diagonal(c, 0.0)

        deg = (np.abs(c) > corr_edge).sum(axis=1).astype(float)
        ac = c.mean(axis=1)
        mc = c.max(axis=1)
        # neighbor average residual
        na = np.zeros(N)
        for i in range(N):
            nbrs = np.where(np.abs(c[i]) > corr_edge)[0]
            if len(nbrs) == 0:
                na[i] = 0.0
            else:
                na[i] = np.nanmean([resid[symbols[j]][t] for j in nbrs])

        # simple greedy clusters: connected components on |corr|>edge
        adj = np.abs(c) > corr_edge
        seen = np.zeros(N, dtype=bool)
        cid = np.full(N, -1.0)
        cl = 0
        for i in range(N):
            if seen[i]:
                continue
            stack = [i]
            seen[i] = True
            members = []
            while stack:
                u = stack.pop()
                members.append(u)
                for v in np.where(adj[u])[0]:
                    if not seen[v]:
                        seen[v] = True
                        stack.append(int(v))
            for u in members:
                cid[u] = float(cl)
            cl += 1

        degree[t] = deg
        avg_corr[t] = ac
        max_corr[t] = mc
        nbr_avg[t] = na
        cluster_id[t] = cid
        last_good = {
            "degree": deg,
            "avg_corr": ac,
            "max_corr": mc,
            "nbr_avg": na,
            "cluster_id": cid,
        }

    # ffill early nans lightly
    for j, s in enumerate(symbols):
        feat_frames[s]["corr_degree"] = pd.Series(degree[:, j], index=R.index).ffill().values
        feat_frames[s]["avg_corr"] = pd.Series(avg_corr[:, j], index=R.index).ffill().values
        feat_frames[s]["max_corr"] = pd.Series(max_corr[:, j], index=R.index).ffill().values
        feat_frames[s]["nbr_resid_avg"] = pd.Series(nbr_avg[:, j], index=R.index).ffill().values
        feat_frames[s]["cluster_id"] = pd.Series(cluster_id[:, j], index=R.index).ffill().values
        # peer-adjusted residual: own - neighbor average (graph residual)
        own = resid[s]
        feat_frames[s]["graph_resid"] = own - feat_frames[s]["nbr_resid_avg"]

    logger.info("Corr-graph features added (window={}, edge={})", window, corr_edge)
    return feat_frames


def compress_weights_by_corr(
    weights: np.ndarray,
    returns_window: np.ndarray,
    corr_thresh: float = 0.7,
    max_cluster_share: float = 0.45,
    eps: float = 1e-8,
) -> np.ndarray:
    """Compress portfolio weights within highly correlated clusters.

    Parameters
    ----------
    weights : (N,) target weights (already dollar-neutral preferred)
    returns_window : (W, N) recent returns for corr estimation
    corr_thresh : pair corr to merge into same cluster
    max_cluster_share : max fraction of gross exposure any cluster may hold

    Returns re-scaled weights, still roughly L1-preserving after renorm.
    """
    w = np.asarray(weights, dtype=np.float64).reshape(-1)
    X = np.asarray(returns_window, dtype=np.float64)
    n = w.shape[0]
    if X.ndim != 2 or X.shape[1] != n or X.shape[0] < 10:
        return w

    X = X[np.isfinite(X).all(axis=1)]
    if X.shape[0] < 10:
        return w
    c = np.corrcoef(X.T)
    c = np.nan_to_num(c, nan=0.0)
    np.fill_diagonal(c, 1.0)

    # connected components
    adj = c >= corr_thresh
    seen = np.zeros(n, dtype=bool)
    clusters: list[list[int]] = []
    for i in range(n):
        if seen[i]:
            continue
        stack = [i]
        seen[i] = True
        mem = []
        while stack:
            u = stack.pop()
            mem.append(u)
            for v in np.where(adj[u])[0]:
                if not seen[v]:
                    seen[v] = True
                    stack.append(int(v))
        clusters.append(mem)

    gross = float(np.sum(np.abs(w))) + eps
    out = w.copy()
    for mem in clusters:
        if len(mem) <= 1:
            continue
        cl_gross = float(np.sum(np.abs(out[mem])))
        share = cl_gross / gross
        if share > max_cluster_share:
            scale = max_cluster_share / (share + eps)
            out[mem] *= scale

    # renorm to original gross
    g2 = float(np.sum(np.abs(out)))
    if g2 > eps:
        out = out / g2 * gross
    # re-center for net≈0
    out = out - out.mean()
    g3 = float(np.sum(np.abs(out)))
    if g3 > eps:
        out = out / g3 * gross
    return out


def latest_corr_matrix(aligned: dict[str, pd.DataFrame], symbols: list[str], window: int = 72) -> dict[str, Any]:
    """Utility for dashboard / risk: last corr matrix + clusters."""
    R = _return_matrix(aligned, symbols)
    block = R.tail(window).dropna(how="any")
    if len(block) < 10:
        return {"symbols": symbols, "corr": [], "clusters": [], "window": window}
    c = np.nan_to_num(block.corr().to_numpy(), nan=0.0)
    # greedy clusters for UI (strict and loose)
    n = len(symbols)

    def _components(thresh: float) -> list[list[str]]:
        adj = c >= thresh
        np.fill_diagonal(adj, False)
        seen = np.zeros(n, dtype=bool)
        clusters: list[list[str]] = []
        for i in range(n):
            if seen[i]:
                continue
            stack = [i]
            seen[i] = True
            mem: list[str] = []
            while stack:
                u = stack.pop()
                mem.append(symbols[u])
                for v in np.where(adj[u])[0]:
                    if not seen[v]:
                        seen[v] = True
                        stack.append(int(v))
            clusters.append(mem)
        return clusters

    clusters = _components(0.55)
    clusters_strict = _components(0.75)
    # spectral always gives k groups even when market is one-factor
    try:
        lab = spectral_cluster_labels(c, k=min(3, n))
        spectral: dict[int, list[str]] = {}
        for s, l in zip(symbols, lab):
            spectral.setdefault(int(l), []).append(s)
        spectral_clusters = list(spectral.values())
    except Exception:
        spectral_clusters = clusters

    return {
        "symbols": symbols,
        "corr": c.tolist(),
        "clusters": spectral_clusters,  # UI default: more informative under high corr
        "clusters_greedy": clusters,
        "clusters_strict": clusters_strict,
        "spectral_clusters": spectral_clusters,
        "window": window,
    }


def add_volume_sync_features(
    feat_frames: dict[str, pd.DataFrame],
    aligned: dict[str, pd.DataFrame],
    window: int = 48,
) -> dict[str, pd.DataFrame]:
    """Market-wide volume synchronization & cross-sectional dispersion.

    - vol_share: coin volume / universe volume (participation)
    - vol_sync_z: own volume z vs peers' mean z (co-movement of activity)
    - mkt_vol_z: market total volume z-score (risk-on tape)
    - cs_ret_disp: cross-sectional std of returns (dispersion / opportunity set)
    - vol_ret_div: |own ret z| - |own vol z|  (price move without volume = fragile)
    """
    symbols = list(feat_frames.keys())
    if not symbols:
        return feat_frames

    vol = pd.DataFrame(
        {s: aligned[s]["volume"].astype(float) for s in symbols},
        index=aligned[symbols[0]].index,
    )
    ret = _return_matrix(aligned, symbols)
    total = vol.sum(axis=1).replace(0, np.nan)
    share = vol.div(total, axis=0)

    # per-asset volume z
    vol_z = (vol - vol.rolling(window, min_periods=max(5, window // 2)).mean()) / (
        vol.rolling(window, min_periods=max(5, window // 2)).std() + 1e-12
    )
    peer_z = vol_z.mean(axis=1)
    mkt_vol = total
    mkt_z = (mkt_vol - mkt_vol.rolling(window, min_periods=max(5, window // 2)).mean()) / (
        mkt_vol.rolling(window, min_periods=max(5, window // 2)).std() + 1e-12
    )
    cs_disp = ret.std(axis=1)
    ret_z = (ret - ret.rolling(window, min_periods=max(5, window // 2)).mean()) / (
        ret.rolling(window, min_periods=max(5, window // 2)).std() + 1e-12
    )

    for s in symbols:
        feat_frames[s]["vol_share"] = share[s]
        feat_frames[s]["vol_sync_z"] = vol_z[s] - peer_z
        feat_frames[s]["mkt_vol_z"] = mkt_z
        feat_frames[s]["cs_ret_disp"] = cs_disp
        feat_frames[s]["vol_ret_div"] = ret_z[s].abs() - vol_z[s].abs()
        # volume-confirmed momentum proxy
        feat_frames[s]["vol_conf_mom"] = ret[s].rolling(24, min_periods=8).sum() * (
            1.0 + vol_z[s].clip(-1, 2) * 0.25
        )

    logger.info("Volume-sync features added (window={})", window)
    return feat_frames


def spectral_cluster_labels(corr: np.ndarray, k: int = 3) -> np.ndarray:
    """Simple spectral clustering labels from a correlation matrix (numpy only)."""
    c = np.asarray(corr, dtype=np.float64)
    n = c.shape[0]
    k = int(max(1, min(k, n)))
    # affinity
    A = np.clip(c, 0.0, 1.0)
    np.fill_diagonal(A, 0.0)
    d = A.sum(axis=1)
    d_inv_sqrt = 1.0 / np.sqrt(np.maximum(d, 1e-8))
    L = np.eye(n) - (d_inv_sqrt[:, None] * A * d_inv_sqrt[None, :])
    try:
        # smallest eigenvectors of Laplacian
        w, v = np.linalg.eigh(L)
        idx = np.argsort(w)[:k]
        emb = v[:, idx]
        # k-means lite
        rng = np.random.default_rng(0)
        centers = emb[rng.choice(n, size=k, replace=False)]
        labels = np.zeros(n, dtype=int)
        for _ in range(15):
            dist = ((emb[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
            labels = dist.argmin(axis=1)
            for j in range(k):
                mem = emb[labels == j]
                if len(mem):
                    centers[j] = mem.mean(axis=0)
        return labels
    except np.linalg.LinAlgError:
        return np.zeros(n, dtype=int)
