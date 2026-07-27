"""Algorithm research: multi-window factor IC + cost-aware CS long-short OOS.

Correctness:
  - features[t] vs returns[t] (same causal contract as live/backtest)
  - offline only; no network
  - cost = (fee_bps + slip_bps)/1e4 * L1 turnover after α-smooth + L1 gate
  - does NOT mutate agents.yaml — research recommendation only
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np
from loguru import logger

from tl_trading.backtest.metrics import compute_metrics
from tl_trading.research.audit import _BOOK_FACTORS
from tl_trading.research.ic import factor_ic_table, rank_ic_series
from tl_trading.train.walk_forward import TimeSplit, expanding_oos_windows, single_split
from tl_trading.utils.math import gate_rebalance, project_market_neutral, smooth_weights
from tl_trading.utils.robust import atomic_write_json


@dataclass
class SimResult:
    name: str
    start: int
    end: int
    n_steps: int
    total_return: float
    sharpe: float
    max_drawdown: float
    avg_turnover: float
    mean_ic: float | None = None


def _finite_scores(x: np.ndarray) -> np.ndarray:
    a = np.asarray(x, dtype=np.float64).reshape(-1)
    return np.where(np.isfinite(a), a, 0.0)


def cost_aware_cs_backtest(
    scores_fn: Callable[[int], np.ndarray],
    returns: np.ndarray,
    *,
    start: int,
    end: int,
    target_gross: float = 1.0,
    rebalance_alpha: float = 0.18,
    min_rebalance_l1: float = 0.20,
    fee_bps: float = 5.0,
    slippage_bps: float = 2.0,
    timeframe: str = "1H",
    initial_equity: float = 10_000.0,
) -> dict[str, Any]:
    """Bar-by-bar CS market-neutral book with EMA smooth + L1 gate + costs."""
    ret = np.asarray(returns, dtype=np.float64)
    t0, t1 = int(start), int(end)
    if t1 <= t0 or ret.ndim != 2:
        return {
            "n_steps": 0,
            "total_return": 0.0,
            "sharpe": 0.0,
            "max_drawdown": 0.0,
            "avg_turnover": 0.0,
            "final_equity": float(initial_equity),
        }
    n = ret.shape[1]
    prev = np.zeros(n, dtype=np.float64)
    weight_rows: list[np.ndarray] = []
    step_rets: list[float] = []
    turnovers: list[float] = []
    nets: list[float] = []
    grosses: list[float] = []
    cost = (float(fee_bps) + float(slippage_bps)) / 10_000.0
    equity = float(initial_equity)
    eq_path = [equity]

    for t in range(t0, t1):
        sc = _finite_scores(scores_fn(t))
        if sc.size != n:
            raise ValueError(f"scores at t={t} have size {sc.size}, expected {n}")
        target = project_market_neutral(sc, target_gross=target_gross)
        w = target
        if rebalance_alpha < 1.0 - 1e-12:
            w = smooth_weights(prev, target, alpha=rebalance_alpha, target_gross=target_gross)
        if min_rebalance_l1 > 0:
            w = gate_rebalance(prev, w, min_l1=min_rebalance_l1, target_gross=target_gross)
        w = np.where(np.isfinite(w), w, 0.0)
        r = np.asarray(ret[t], dtype=np.float64)
        r = np.where(np.isfinite(r), r, 0.0)
        pnl = float(np.sum(w * r))
        to = float(np.sum(np.abs(w - prev)))
        pnl -= to * cost
        if not np.isfinite(pnl):
            pnl = 0.0
        equity *= 1.0 + pnl
        if not np.isfinite(equity) or equity <= 0:
            equity = max(eq_path[-1], 1e-6)
        eq_path.append(equity)
        weight_rows.append(w)
        step_rets.append(pnl)
        turnovers.append(to)
        nets.append(float(np.sum(w)))
        grosses.append(float(np.sum(np.abs(w))))
        prev = w

    metrics = compute_metrics(
        equity=np.asarray(eq_path, dtype=np.float64),
        step_returns=np.asarray(step_rets, dtype=np.float64),
        turnovers=np.asarray(turnovers, dtype=np.float64),
        nets=np.asarray(nets, dtype=np.float64),
        grosses=np.asarray(grosses, dtype=np.float64),
        timeframe=timeframe,
    )
    metrics["start"] = t0
    metrics["end"] = t1
    return metrics


def _blend_scores(
    features: np.ndarray,
    name_to_i: dict[str, int],
    blend: list[tuple[str, float]],
    t: int,
) -> np.ndarray:
    parts: list[np.ndarray] = []
    wts: list[float] = []
    for nm, bw in blend:
        if nm not in name_to_i:
            continue
        parts.append(features[t, :, name_to_i[nm]].astype(np.float64))
        wts.append(float(bw))
    if not parts:
        return np.zeros(features.shape[1], dtype=np.float64)
    w = np.asarray(wts, dtype=np.float64)
    w = w / (w.sum() + 1e-12)
    stack = np.vstack(parts)
    return np.average(stack, axis=0, weights=w)


def build_algo_research(
    panel: dict[str, Any],
    *,
    fee_bps: float = 5.0,
    slippage_bps: float = 2.0,
    rebalance_alpha: float = 0.18,
    min_rebalance_l1: float = 0.20,
    target_gross: float = 1.0,
    timeframe: str = "1H",
    n_folds: int = 4,
    test_frac: float = 0.08,
    min_train: int = 800,
    top_k_universe: int = 12,
    out_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Full algorithm research pack on an in-memory panel."""
    features = np.asarray(panel["features"], dtype=np.float64)
    returns = np.asarray(panel["returns"], dtype=np.float64)
    names = [str(x) for x in panel["feature_names"]]
    T, N, F = features.shape
    if returns.shape != (T, N):
        raise ValueError(f"returns shape {returns.shape} != {(T, N)}")
    name_to_i = {n: i for i, n in enumerate(names)}

    windows = expanding_oos_windows(T, n_folds=n_folds, test_frac=test_frac, min_train=min_train)
    if not windows:
        # fallback: single OOS split
        sp = single_split(T, train_ratio=0.8, val_ratio=0.1)
        windows = [TimeSplit(train_end=sp.val_end, val_end=sp.val_end, test_end=T)]

    # --- universe IC on most recent OOS window ---
    last = windows[-1]
    ic_start, ic_end = int(last.train_end), int(last.test_end)
    universe_ic = factor_ic_table(
        features, returns, names, start=ic_start, end=ic_end, top_k=top_k_universe
    )

    # --- book factor IC + multi-window IC stability ---
    book_ic_latest: list[dict[str, Any]] = []
    book_ic_folds: dict[str, list[dict[str, Any]]] = {}
    for nm, bw in _BOOK_FACTORS:
        if nm not in name_to_i:
            continue
        fi = name_to_i[nm]
        ser = rank_ic_series(features[:, :, fi], returns, start=ic_start, end=ic_end)
        fin = ser[np.isfinite(ser)]
        mean_ic = float(fin.mean()) if fin.size else 0.0
        std_ic = float(fin.std(ddof=1)) if fin.size > 1 else 0.0
        book_ic_latest.append(
            {
                "factor": nm,
                "blend_weight": float(bw),
                "mean_ic": mean_ic,
                "std_ic": std_ic,
                "t_stat": float(mean_ic / (std_ic / np.sqrt(max(fin.size, 1)) + 1e-12))
                if fin.size > 1
                else 0.0,
                "hit_rate": float(np.mean(fin > 0)) if fin.size else 0.0,
                "n": int(fin.size),
            }
        )
        fold_rows = []
        for i, sp in enumerate(windows):
            s0, s1 = int(sp.train_end), int(sp.test_end)
            fs = rank_ic_series(features[:, :, fi], returns, start=s0, end=s1)
            ff = fs[np.isfinite(fs)]
            fold_rows.append(
                {
                    "fold": i,
                    "start": s0,
                    "end": s1,
                    "mean_ic": float(ff.mean()) if ff.size else 0.0,
                    "hit_rate": float(np.mean(ff > 0)) if ff.size else 0.0,
                    "n": int(ff.size),
                }
            )
        book_ic_folds[nm] = fold_rows
    book_ic_latest.sort(key=lambda d: abs(float(d["mean_ic"])), reverse=True)

    # blend IC
    def blend_fn(t: int) -> np.ndarray:
        return _blend_scores(features, name_to_i, list(_BOOK_FACTORS), t)

    blend_series = []
    for t in range(ic_start, ic_end):
        blend_series.append(
            float(
                __import__("tl_trading.research.ic", fromlist=["spearman_corr"]).spearman_corr(
                    blend_fn(t), returns[t]
                )
            )
        )
    blend_arr = np.asarray(blend_series, dtype=np.float64)
    blend_f = blend_arr[np.isfinite(blend_arr)]
    blend_ic = {
        "factor": "momentum_blend",
        "mean_ic": float(blend_f.mean()) if blend_f.size else 0.0,
        "hit_rate": float(np.mean(blend_f > 0)) if blend_f.size else 0.0,
        "n": int(blend_f.size),
        "n_components": sum(1 for n, _ in _BOOK_FACTORS if n in name_to_i),
    }

    # --- cost-aware sims: strategies on each fold + latest test ---
    strategies: dict[str, Callable[[int], np.ndarray]] = {}
    if "ir_mom_24" in name_to_i:
        i_ir = name_to_i["ir_mom_24"]
        strategies["ir_mom_24"] = lambda t, i=i_ir: features[t, :, i]
    if "mom_24" in name_to_i:
        i_m = name_to_i["mom_24"]
        strategies["mom_24"] = lambda t, i=i_m: features[t, :, i]
    if "resid_mom_24" in name_to_i:
        i_r = name_to_i["resid_mom_24"]
        strategies["resid_mom_24"] = lambda t, i=i_r: features[t, :, i]
    strategies["momentum_blend"] = blend_fn

    # optional: best universe factor by |mean_ic| if not already in book primary
    if universe_ic:
        top_name = str(universe_ic[0]["factor"])
        if top_name in name_to_i and top_name not in strategies:
            ti = name_to_i[top_name]
            strategies[f"universe_top:{top_name}"] = lambda t, i=ti: features[t, :, i]

    fold_strategy_table: list[dict[str, Any]] = []
    strategy_summary: dict[str, dict[str, Any]] = {}

    for sname, sfn in strategies.items():
        fold_metrics = []
        for i, sp in enumerate(windows):
            s0, s1 = int(sp.train_end), int(sp.test_end)
            m = cost_aware_cs_backtest(
                sfn,
                returns,
                start=s0,
                end=s1,
                target_gross=target_gross,
                rebalance_alpha=rebalance_alpha,
                min_rebalance_l1=min_rebalance_l1,
                fee_bps=fee_bps,
                slippage_bps=slippage_bps,
                timeframe=timeframe,
            )
            row = {
                "strategy": sname,
                "fold": i,
                "start": s0,
                "end": s1,
                "n_steps": m["n_steps"],
                "total_return": m["total_return"],
                "sharpe": m["sharpe"],
                "max_drawdown": m["max_drawdown"],
                "avg_turnover": m["avg_turnover"],
            }
            fold_strategy_table.append(row)
            fold_metrics.append(m)

        sharpes = np.array([float(m["sharpe"]) for m in fold_metrics], dtype=np.float64)
        rets = np.array([float(m["total_return"]) for m in fold_metrics], dtype=np.float64)
        tos = np.array([float(m["avg_turnover"]) for m in fold_metrics], dtype=np.float64)
        strategy_summary[sname] = {
            "n_folds": len(fold_metrics),
            "mean_sharpe": float(sharpes.mean()) if sharpes.size else 0.0,
            "std_sharpe": float(sharpes.std(ddof=1)) if sharpes.size > 1 else 0.0,
            "min_sharpe": float(sharpes.min()) if sharpes.size else 0.0,
            "mean_return": float(rets.mean()) if rets.size else 0.0,
            "min_return": float(rets.min()) if rets.size else 0.0,
            "mean_turnover": float(tos.mean()) if tos.size else 0.0,
            "all_positive_return": bool(np.all(rets > 0)) if rets.size else False,
            "latest_return": float(rets[-1]) if rets.size else 0.0,
            "latest_sharpe": float(sharpes[-1]) if sharpes.size else 0.0,
        }

    # rank strategies by mean_sharpe then min_return
    ranked = sorted(
        (
            {"name": k, **v}
            for k, v in strategy_summary.items()
        ),
        key=lambda d: (float(d["mean_sharpe"]), float(d["min_return"])),
        reverse=True,
    )

    # research recommendation (no config mutation)
    winner = ranked[0]["name"] if ranked else "ir_mom_24"
    baseline = strategy_summary.get("ir_mom_24") or strategy_summary.get("momentum_blend")
    rec_lines = [
        f"Primary book remains ir_mom_24 under fee{fee_bps:.0f}/slip{slippage_bps:.0f} "
        f"α={rebalance_alpha} gate={min_rebalance_l1} (goal_factor_scan aligned).",
        f"Multi-window mean_sharpe leader this run: {winner}.",
    ]
    if baseline and winner != "ir_mom_24":
        ir_ms = float(strategy_summary.get("ir_mom_24", {}).get("mean_sharpe") or 0.0)
        w_ms = float(strategy_summary[winner]["mean_sharpe"])
        if w_ms > ir_ms + 0.25:
            rec_lines.append(
                f"Leader {winner} mean_sharpe {w_ms:.2f} > ir_mom_24 {ir_ms:.2f}; "
                "consider A/B before changing agents.yaml (check min_return / turnover)."
            )
        else:
            rec_lines.append("Edge over ir_mom_24 not decisive — keep current book.")
    if strategy_summary.get("momentum_blend"):
        mb = strategy_summary["momentum_blend"]
        ir = strategy_summary.get("ir_mom_24") or {}
        if float(ir.get("mean_sharpe") or 0) >= float(mb.get("mean_sharpe") or 0):
            rec_lines.append(
                "Pure ir_mom_24 multi-window mean_sharpe ≥ momentum_blend — "
                "blend diversification not free under costs (matches prior goal scan)."
            )
    # fold0 weakness note
    if fold_strategy_table:
        f0 = [r for r in fold_strategy_table if r["fold"] == 0 and r["strategy"] == "ir_mom_24"]
        if f0 and f0[0]["total_return"] < 0:
            rec_lines.append(
                f"Fold0 ir_mom_24 ret={f0[0]['total_return']*100:.2f}% / sharpe={f0[0]['sharpe']:.2f} "
                "— regime fragility; do not overfit latest window only."
            )

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "version": "2.1.0",
        "title": "TL Trading algorithm research",
        "cost_model": {
            "fee_bps": fee_bps,
            "slippage_bps": slippage_bps,
            "rebalance_alpha": rebalance_alpha,
            "min_rebalance_l1": min_rebalance_l1,
            "target_gross": target_gross,
            "timeframe": timeframe,
        },
        "panel": {"T": T, "N": N, "F": F, "symbols": list(panel.get("symbols") or [])},
        "ic_window": {"start": ic_start, "end": ic_end},
        "universe_ic_top": universe_ic,
        "book_factor_ic": book_ic_latest,
        "book_factor_ic_folds": book_ic_folds,
        "blend_ic": blend_ic,
        "strategies": strategy_summary,
        "strategy_ranked": ranked,
        "fold_strategy_table": fold_strategy_table,
        "recommendation": {
            "keep_book": "ir_mom_24",
            "leader_this_run": winner,
            "lines": rec_lines,
            "mutates_config": False,
        },
        "notes": [
            "Causal: scores from features[t], earn returns[t].",
            "Not investment advice — research/demo only.",
        ],
    }

    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        path = out_dir / f"algo_research_{stamp}.json"
        latest = out_dir / "latest.json"
        atomic_write_json(path, report)
        atomic_write_json(latest, report)
        report["path"] = str(path)
        report["latest"] = str(latest)
        logger.info(
            "[algo_research] wrote {} | leader={} ir_mean_sh={}",
            path,
            winner,
            (strategy_summary.get("ir_mom_24") or {}).get("mean_sharpe"),
        )
    return report


def build_algo_research_from_disk(
    *,
    feature_dir: str | Path = "data/features",
    fee_bps: float = 5.0,
    slippage_bps: float = 2.0,
    rebalance_alpha: float = 0.18,
    min_rebalance_l1: float = 0.20,
    out_dir: str | Path = "logs/research",
    n_folds: int = 4,
) -> dict[str, Any]:
    """Load panel_1H.npz and run algorithm research."""
    from tl_trading.data.storage import load_panel

    panel = load_panel(str(feature_dir), "1H")
    return build_algo_research(
        panel,
        fee_bps=fee_bps,
        slippage_bps=slippage_bps,
        rebalance_alpha=rebalance_alpha,
        min_rebalance_l1=min_rebalance_l1,
        n_folds=n_folds,
        out_dir=out_dir,
    )
