#!/usr/bin/env python3
"""Cost-aware book ablation A0–A5 on expanding OOS (1H and live-matched 24h).

Does not mutate configs/agents.yaml. Writes logs/research/ablation.json.

A0  momentum only (legacy best book)
A1  mom + vol
A2  mom + mean-reversion
A3  current agents.yaml (mom + MR + vol if enabled there)
A4  mom + quality
A5  A3 agents with dynamic_mix=true
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tl_trading.agents.orchestrator import MultiAgentSystem, system_from_yaml
from tl_trading.config import load_config
from tl_trading.research.audit import (
    RESEARCH_MAX_DAILY_LOSS_PCT,
    RESEARCH_MAX_DRAWDOWN_PCT,
    apply_research_risk_overlay,
    run_window_backtest,
)
from tl_trading.train.walk_forward import expanding_oos_windows
from tl_trading.utils.logging import setup_logging
from tl_trading.utils.robust import atomic_write_json


def _prior(**weights: float) -> dict[str, float]:
    base = {
        "momentum": 0.0,
        "quality": 0.0,
        "mean_reversion": 0.0,
        "volatility": 0.0,
        "rl": 0.0,
        "funding": 0.0,
    }
    base.update(weights)
    return base


BOOK_OVERLAYS: dict[str, dict[str, Any]] = {
    "A0": {
        "enable_momentum": True,
        "enable_mean_reversion": False,
        "enable_volatility": False,
        "enable_quality": False,
        "enable_funding": False,
        "enable_rl": False,
        "dynamic_mix": False,
        "agent_prior": _prior(momentum=1.0),
    },
    "A1": {
        "enable_momentum": True,
        "enable_mean_reversion": False,
        "enable_volatility": True,
        "enable_quality": False,
        "enable_funding": False,
        "enable_rl": False,
        "dynamic_mix": False,
        "agent_prior": _prior(momentum=0.67, volatility=0.33),
    },
    "A2": {
        "enable_momentum": True,
        "enable_mean_reversion": True,
        "enable_volatility": False,
        "enable_quality": False,
        "enable_funding": False,
        "enable_rl": False,
        "dynamic_mix": False,
        "agent_prior": _prior(momentum=0.67, mean_reversion=0.33),
    },
    "A3": {},  # current yaml as-is
    "A4": {
        "enable_momentum": True,
        "enable_mean_reversion": False,
        "enable_volatility": False,
        "enable_quality": True,
        "enable_funding": False,
        "enable_rl": False,
        "dynamic_mix": False,
        "agent_prior": _prior(momentum=0.60, quality=0.40),
    },
    "A5": {
        "dynamic_mix": True,
    },
}


def _overlay(base: dict[str, Any], overlay: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    sys_block = dict(out.get("system") or {})
    sys_block.update(overlay)
    out["system"] = sys_block
    return out


def _summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {"n_folds": 0}
    sharpes = np.array([r["sharpe"] for r in rows], dtype=np.float64)
    rets = np.array([r["total_return"] for r in rows], dtype=np.float64)
    dds = np.array([r["max_drawdown"] for r in rows], dtype=np.float64)
    tos = np.array([r["avg_turnover"] for r in rows], dtype=np.float64)
    compound = float(np.prod(1.0 + rets) - 1.0)
    return {
        "n_folds": len(rows),
        "mean_sharpe": float(sharpes.mean()),
        "min_sharpe": float(sharpes.min()),
        "mean_return": float(rets.mean()),
        "min_return": float(rets.min()),
        "max_fold_drawdown": float(dds.max()),
        "mean_turnover": float(tos.mean()),
        "compound_return": compound,
        "folds": rows,
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="A0–A5 book ablation (offline, no yaml mutation)")
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--agents-config", default="configs/agents.yaml")
    p.add_argument("--folds", type=int, default=4)
    p.add_argument("--test-frac", type=float, default=0.30)
    p.add_argument("--min-train", type=int, default=800)
    p.add_argument("--books", default="A0,A1,A2,A3,A4,A5")
    p.add_argument("--strides", default="1,24", help="comma-separated decision strides")
    p.add_argument("--out", default="logs/research/ablation.json")
    args = p.parse_args(argv)

    cfg = load_config(args.config)
    setup_logging(log_dir=cfg.log_dir)
    agents_path = Path(args.agents_config)
    if not agents_path.is_absolute():
        agents_path = ROOT / agents_path
    base_raw = yaml.safe_load(agents_path.read_text(encoding="utf-8")) or {}

    books = [b.strip() for b in str(args.books).split(",") if b.strip()]
    strides = [max(1, int(s)) for s in str(args.strides).split(",") if s.strip()]

    results: dict[str, Any] = {
        "generated_from": str(agents_path),
        "decision_rule": (
            "Replace default book only if a candidate's live_24h CAGR is within 20% of A0 "
            "and max fold DD is at most 1.5× A0. Do not tune on these OOS folds."
        ),
        "research_path_risk": {
            "max_drawdown_pct": RESEARCH_MAX_DRAWDOWN_PCT,
            "max_daily_loss_pct": RESEARCH_MAX_DAILY_LOSS_PCT,
        },
        "books": {},
    }

    first_panel_t: int | None = None
    for book_id in books:
        if book_id not in BOOK_OVERLAYS:
            raise SystemExit(f"unknown book {book_id}; choose from {list(BOOK_OVERLAYS)}")
        agents_raw = _overlay(base_raw, BOOK_OVERLAYS[book_id])
        risk_raw = apply_research_risk_overlay(dict(agents_raw.get("risk") or {}))
        system = system_from_yaml(agents_raw, no_rl=True)
        mas = MultiAgentSystem(cfg, system=system, dry_run=True, risk_cfg=risk_raw)
        mas.setup(offline_execution=True)
        if first_panel_t is None:
            first_panel_t = int(mas._context["panel"]["features"].shape[0])
        panel = mas._context["panel"]
        T = int(panel["features"].shape[0])
        windows = expanding_oos_windows(
            T, n_folds=int(args.folds), test_frac=float(args.test_frac), min_train=int(args.min_train)
        )
        if not windows:
            raise RuntimeError(f"no OOS windows for T={T}")
        book_out: dict[str, Any] = {
            "agents": list(mas.signal_agents.keys()),
            "prior": system.agent_prior,
            "dynamic_mix": system.dynamic_mix,
            "strides": {},
        }
        for stride in strides:
            fold_rows: list[dict[str, Any]] = []
            for i, sp in enumerate(windows):
                start, end = int(sp.train_end), int(sp.test_end)
                m = run_window_backtest(mas, start, end, decision_stride=stride)
                fold_rows.append(
                    {
                        "fold": i,
                        "start": start,
                        "end": end,
                        "n_steps": int(m.get("n_steps") or 0),
                        "total_return": float(m.get("total_return") or 0.0),
                        "sharpe": float(m.get("sharpe") or 0.0),
                        "max_drawdown": float(m.get("max_drawdown") or 0.0),
                        "avg_turnover": float(m.get("avg_turnover") or 0.0),
                        "avg_gross": float(m.get("avg_gross_exposure") or 0.0),
                    }
                )
            label = "research_1h" if stride == 1 else f"live_{stride}h" if stride == 24 else f"stride_{stride}"
            book_out["strides"][label] = _summarize(fold_rows)
        results["books"][book_id] = book_out
        s1 = book_out["strides"].get("research_1h") or {}
        print(
            f"{book_id} agents={book_out['agents']} "
            f"sharpe={s1.get('mean_sharpe')} ret={s1.get('compound_return')} "
            f"mdd={s1.get('max_fold_drawdown')}"
        )

    results["panel_T"] = first_panel_t
    out = Path(args.out)
    if not out.is_absolute():
        out = ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(out, results)
    print(json.dumps({"path": str(out), "books": list(results["books"])}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
