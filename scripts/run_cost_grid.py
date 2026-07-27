"""Research: cost-parameter grid scan for rebalance controls."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from loguru import logger

from tl_trading.agents.orchestrator import MultiAgentSystem, SystemConfig
from tl_trading.config import AppConfig, load_config
from tl_trading.data.storage import load_panel
from tl_trading.train.walk_forward import single_split
from tl_trading.utils.math import gate_rebalance, project_market_neutral, smooth_weights
from tl_trading.backtest.engine import run_backtest_weights
from tl_trading.backtest.metrics import compute_metrics


@dataclass
class GridPoint:
    rebalance_alpha: float
    min_rebalance_l1: float
    fee_bps: float
    slip_bps: float
    total_return: float
    sharpe: float
    max_drawdown: float
    avg_turnover: float
    final_equity: float


def _resid_scores(panel: dict, start: int, end: int) -> np.ndarray:
    names = panel["feature_names"]
    for cand in ("resid_mom_24", "mom_24", "mom_24_ex1", "rel_str_24"):
        if cand in names:
            return panel["features"][start:end, :, names.index(cand)].astype(np.float64)
    return panel["features"][start:end, :, 0].astype(np.float64)


def run_factor_grid(
    panel: dict,
    start: int,
    end: int,
    alphas: list[float],
    gates: list[float],
    fee_slip: list[tuple[float, float]],
) -> list[GridPoint]:
    scores = _resid_scores(panel, start, end)
    rets = panel["returns"][start:end]
    fund = panel["funding"][start:end]
    n = scores.shape[1]
    out: list[GridPoint] = []
    for fee, slip in fee_slip:
        for a in alphas:
            for g in gates:
                prev = np.zeros(n)
                ws = []
                for t in range(len(scores)):
                    tgt = project_market_neutral(scores[t], target_gross=1.0)
                    w = smooth_weights(prev, tgt, alpha=a, target_gross=1.0)
                    w = gate_rebalance(prev, w, min_l1=g, target_gross=1.0)
                    ws.append(w)
                    prev = w
                ws = np.asarray(ws)
                sim = run_backtest_weights(
                    ws, rets, fund, fee_bps=fee, slippage_bps=slip, project=False
                )
                m = compute_metrics(
                    sim["equity"],
                    sim["step_returns"],
                    sim["turnovers"],
                    sim["nets"],
                    sim["grosses"],
                    "1H",
                )
                out.append(
                    GridPoint(
                        rebalance_alpha=a,
                        min_rebalance_l1=g,
                        fee_bps=fee,
                        slip_bps=slip,
                        total_return=float(m["total_return"]),
                        sharpe=float(m["sharpe"]),
                        max_drawdown=float(m["max_drawdown"]),
                        avg_turnover=float(m["avg_turnover"]),
                        final_equity=float(m["final_equity"]),
                    )
                )
    return out


def run_multiagent_point(
    cfg: AppConfig,
    alpha: float,
    gate: float,
    model_path: str | None = None,
    no_rl: bool = True,
) -> dict[str, Any]:
    system = SystemConfig(
        enable_funding=False,
        enable_quality=True,
        enable_rl=bool(model_path) and not no_rl,
        model_path=model_path,
        adaptive_meta=True,
        dynamic_mix=True,
        rebalance_alpha=alpha,
        min_rebalance_l1=gate,
        agent_prior={
            "momentum": 0.40,
            "mean_reversion": 0.10,
            "quality": 0.25,
            "rl": 0.25,
            "funding": 0.0,
        },
    )
    mas = MultiAgentSystem(cfg, system=system, dry_run=True, risk_cfg={})
    res = mas.run_backtest(split="test")
    return res["metrics"]


def main() -> int:
    import argparse

    ap = argparse.ArgumentParser(description="Cost control grid scan")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--out", default="logs/cost_grid.json")
    ap.add_argument("--with-multiagent", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    panel = load_panel(Path(cfg.feature_dir) / f"panel_{cfg.timeframe}.parquet")
    T = panel["features"].shape[0]
    sp = single_split(T, cfg.train.train_ratio, 0.1)
    start, end = sp.val_end, T - 1

    alphas = [0.10, 0.18, 0.25, 0.40, 1.0]
    gates = [0.0, 0.08, 0.12, 0.20]
    fee_slip = [(0.0, 0.0), (5.0, 2.0), (10.0, 5.0)]

    logger.info("Grid scan OOS [{}:{}] alphas={} gates={}", start, end, alphas, gates)
    points = run_factor_grid(panel, start, end, alphas, gates, fee_slip)
    # best under base cost 5/2 by sharpe then return
    base = [p for p in points if p.fee_bps == 5.0 and p.slip_bps == 2.0]
    base_sorted = sorted(base, key=lambda p: (p.sharpe, p.total_return), reverse=True)
    best = base_sorted[0] if base_sorted else None

    payload: dict[str, Any] = {
        "panel_shape": list(panel["features"].shape),
        "oos": {"start": start, "end": end, "n": end - start},
        "points": [asdict(p) for p in points],
        "best_fee5_slip2": asdict(best) if best else None,
    }

    if args.with_multiagent and best is not None:
        logger.info(
            "Multi-agent check at best α={} gate={}",
            best.rebalance_alpha,
            best.min_rebalance_l1,
        )
        payload["multiagent_at_best"] = run_multiagent_point(
            cfg, best.rebalance_alpha, best.min_rebalance_l1, no_rl=True
        )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload.get("best_fee5_slip2"), indent=2))
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
