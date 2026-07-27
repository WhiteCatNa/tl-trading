"""Research: compare baselines under same OOS window and cost model."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

import numpy as np
from loguru import logger

from tl_trading.agents.orchestrator import MultiAgentSystem, SystemConfig
from tl_trading.backtest.engine import run_backtest_weights
from tl_trading.backtest.metrics import compute_metrics
from tl_trading.config import load_config
from tl_trading.data.storage import load_panel
from tl_trading.train.walk_forward import single_split
from tl_trading.utils.math import gate_rebalance, project_market_neutral, smooth_weights


def _idx(names: list[str], *cands: str) -> int:
    for c in cands:
        if c in names:
            return names.index(c)
    return 0


def _path_weights(
    scores: np.ndarray,
    alpha: float,
    gate: float,
    gross: float = 1.0,
) -> np.ndarray:
    prev = np.zeros(scores.shape[1])
    rows = []
    for t in range(len(scores)):
        tgt = project_market_neutral(scores[t], target_gross=gross)
        w = smooth_weights(prev, tgt, alpha=alpha, target_gross=gross)
        w = gate_rebalance(prev, w, min_l1=gate, target_gross=gross)
        rows.append(w)
        prev = w
    return np.asarray(rows)


def main() -> int:
    import argparse

    ap = argparse.ArgumentParser(description="Baseline comparison table")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--out", default="logs/baselines.json")
    ap.add_argument("--fee-bps", type=float, default=5.0)
    ap.add_argument("--slip-bps", type=float, default=2.0)
    ap.add_argument("--alpha", type=float, default=0.18)
    ap.add_argument("--gate", type=float, default=0.20)
    ap.add_argument("--model", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    panel = load_panel(Path(cfg.feature_dir) / f"panel_{cfg.timeframe}.parquet")
    feat, rets, fund, names = (
        panel["features"],
        panel["returns"],
        panel["funding"],
        panel["feature_names"],
    )
    T = feat.shape[0]
    sp = single_split(T, cfg.train.train_ratio, 0.1)
    start, end = sp.val_end, T - 1
    seg_r, seg_f = rets[start:end], fund[start:end]

    def pack(label: str, scores: np.ndarray, use_smooth: bool) -> dict[str, Any]:
        if use_smooth:
            w = _path_weights(scores, args.alpha, args.gate, cfg.target_gross)
            sim = run_backtest_weights(
                w, seg_r, seg_f, fee_bps=args.fee_bps, slippage_bps=args.slip_bps, project=False
            )
        else:
            sim = run_backtest_weights(
                scores,
                seg_r,
                seg_f,
                fee_bps=args.fee_bps,
                slippage_bps=args.slip_bps,
                project=True,
            )
        m = compute_metrics(
            sim["equity"], sim["step_returns"], sim["turnovers"], sim["nets"], sim["grosses"], cfg.timeframe
        )
        return {
            "name": label,
            "smoothed": use_smooth,
            "total_return": m["total_return"],
            "sharpe": m["sharpe"],
            "max_drawdown": m["max_drawdown"],
            "avg_turnover": m["avg_turnover"],
            "avg_gross": m["avg_gross_exposure"],
            "abs_avg_net": m["abs_avg_net"],
        }

    i_mom = _idx(names, "mom_24", "mom_24_ex1")
    i_res = _idx(names, "resid_mom_24", "mom_24")
    i_nv = _idx(names, "neg_vol", "vol_24")
    i_r1 = _idx(names, "ret_1")
    i_eff = _idx(names, "efficiency_24", "trend_consistency")
    i_acc = _idx(names, "mom_accel", "mom_24")

    scores_map = {
        "cs_mom24_raw": feat[start:end, :, i_mom],
        "cs_mom24_smooth": feat[start:end, :, i_mom],
        "resid_mom24_raw": feat[start:end, :, i_res],
        "resid_mom24_smooth": feat[start:end, :, i_res],
        "neg_vol_smooth": feat[start:end, :, i_nv] if names[i_nv] == "neg_vol" else -feat[start:end, :, i_nv],
        "rev_ret1_raw": -feat[start:end, :, i_r1],
        "efficiency_smooth": feat[start:end, :, i_eff],
        "mom_accel_smooth": feat[start:end, :, i_acc],
        "combo_resid_eff_smooth": (
            feat[start:end, :, i_res] + feat[start:end, :, i_eff] + feat[start:end, :, i_mom]
        )
        / 3.0,
    }

    rows = []
    for name, sc in scores_map.items():
        use_s = name.endswith("_smooth")
        rows.append(pack(name, sc.astype(np.float64), use_smooth=use_s))
        logger.info(
            "{} ret={:+.4f} sharpe={:+.2f} to={:.3f}",
            name,
            rows[-1]["total_return"],
            rows[-1]["sharpe"],
            rows[-1]["avg_turnover"],
        )

    # multi-agent
    for label, no_rl in [("multiagent_rules", True), ("multiagent_plus_rl", False)]:
        system = SystemConfig(
            enable_funding=False,
            enable_quality=True,
            enable_rl=not no_rl,
            model_path=args.model,
            adaptive_meta=True,
            dynamic_mix=True,
            rebalance_alpha=args.alpha,
            min_rebalance_l1=args.gate,
        )
        if no_rl:
            system.enable_rl = False
        mas = MultiAgentSystem(cfg, system=system, dry_run=True)
        m = mas.run_backtest(split="test")["metrics"]
        rows.append(
            {
                "name": label,
                "smoothed": True,
                "total_return": m["total_return"],
                "sharpe": m["sharpe"],
                "max_drawdown": m["max_drawdown"],
                "avg_turnover": m["avg_turnover"],
                "avg_gross": m["avg_gross_exposure"],
                "abs_avg_net": m["abs_avg_net"],
                "avg_agent_weights": m.get("avg_agent_weights"),
            }
        )
        logger.info(
            "{} ret={:+.4f} sharpe={:+.2f} to={:.3f}",
            label,
            m["total_return"],
            m["sharpe"],
            m["avg_turnover"],
        )

    rows_sorted = sorted(rows, key=lambda r: (r["sharpe"], r["total_return"]), reverse=True)
    payload = {
        "oos": {"start": int(start), "end": int(end), "n": int(end - start)},
        "cost": {"fee_bps": args.fee_bps, "slip_bps": args.slip_bps},
        "rebalance": {"alpha": args.alpha, "gate": args.gate},
        "panel": list(panel["features"].shape),
        "ranked": rows_sorted,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({"best": rows_sorted[0], "wrote": str(out)}, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
