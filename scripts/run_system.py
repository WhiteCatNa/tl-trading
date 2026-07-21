#!/usr/bin/env python3
"""Run the full multi-agent trading system (backtest or paper once)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tl_trading.agents.orchestrator import MultiAgentSystem, SystemConfig
from tl_trading.config import load_config
from tl_trading.utils.logging import setup_logging


def _load_system_cfg(path: str | None) -> dict:
    if not path:
        return {}
    p = Path(path)
    if not p.is_absolute():
        p = ROOT / p
    if not p.exists():
        return {}
    with p.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Multi-agent OKX market-neutral system")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--agents-config", default="configs/agents.yaml")
    parser.add_argument("--mode", choices=["backtest", "paper", "health"], default="backtest")
    parser.add_argument("--split", choices=["test", "val", "all"], default="test")
    parser.add_argument("--model", default=None, help="RL checkpoint path")
    parser.add_argument("--no-rl", action="store_true")
    parser.add_argument("--no-adaptive", action="store_true")
    parser.add_argument("--confirm", action="store_true", help="paper: send demo orders")
    parser.add_argument("--rebuild-features", action="store_true")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    setup_logging(log_dir=cfg.log_dir)
    raw = _load_system_cfg(args.agents_config)
    sys_raw = raw.get("system", {})
    risk_raw = raw.get("risk", {}) or {}

    system = SystemConfig(
        enable_momentum=bool(sys_raw.get("enable_momentum", True)),
        enable_mean_reversion=bool(sys_raw.get("enable_mean_reversion", True)),
        enable_funding=bool(sys_raw.get("enable_funding", False)),
        enable_quality=bool(sys_raw.get("enable_quality", True)),
        enable_rl=bool(sys_raw.get("enable_rl", True)) and not args.no_rl,
        enable_regime=bool(sys_raw.get("enable_regime", True)),
        adaptive_meta=bool(sys_raw.get("adaptive_meta", True)) and not args.no_adaptive,
        agent_prior=sys_raw.get("agent_prior"),
        vol_target=sys_raw.get("vol_target"),
        model_path=args.model,
        rebuild_features=args.rebuild_features or bool(sys_raw.get("rebuild_features", False)),
        refresh_data=bool(sys_raw.get("refresh_data", False)),
        corr_penalty=float(sys_raw.get("corr_penalty", 0.65)),
        meta_shrink=float(sys_raw.get("meta_shrink", 0.05)),
        rebalance_alpha=float(sys_raw.get("rebalance_alpha", 0.18)),
        min_rebalance_l1=float(sys_raw.get("min_rebalance_l1", 0.12)),
    )

    dry_run = not args.confirm
    mas = MultiAgentSystem(cfg, system=system, dry_run=dry_run, risk_cfg=risk_raw)

    if args.mode == "health":
        ctx = mas.setup()
        print(json.dumps({"n_assets": ctx["n_assets"], "features": ctx["feature_names"]}, indent=2))
        return 0

    if args.mode == "paper":
        result = mas.run_live_once()
        print(json.dumps({
            "decision": result["decision"],
            "agent_weights": result["agent_weights"],
            "fill_executed": result["fill"].get("executed"),
            "gross": result["decision"]["gross"],
            "net": result["decision"]["net"],
            "allowed": result["decision"]["allowed"],
        }, indent=2))
        return 0

    # backtest
    result = mas.run_backtest(split=args.split)
    print(json.dumps(result["metrics"], indent=2, default=str))
    print(f"report: {result['report']}")
    if result.get("dashboard"):
        print(f"dashboard: {result['dashboard']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
