#!/usr/bin/env python3
"""Paper / demo trading — unified MultiAgentSystem path (offline last-bar replay).

Semantics (absolute):
  - Default dry-run: print target weights only.
  - Uses the **last bar of the offline feature panel**, not a live feature refresh.
  - For true live paper, run collect → build_features → this script each bar.
"""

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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="OKX demo paper (offline last-bar via MultiAgentSystem)"
    )
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--agents-config", default="configs/agents.yaml")
    parser.add_argument("--model", default=None)
    parser.add_argument(
        "--confirm",
        action="store_true",
        help="Disable dry-run (attempt demo orders if API keys present)",
    )
    parser.add_argument("--no-rl", action="store_true")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    setup_logging(log_dir=cfg.log_dir)

    agents_path = Path(args.agents_config)
    if not agents_path.is_absolute():
        agents_path = ROOT / agents_path
    raw = yaml.safe_load(agents_path.read_text(encoding="utf-8")) if agents_path.exists() else {}
    sys_raw = (raw or {}).get("system", {})
    risk_raw = (raw or {}).get("risk", {}) or {}

    system = SystemConfig(
        enable_momentum=bool(sys_raw.get("enable_momentum", True)),
        enable_mean_reversion=bool(sys_raw.get("enable_mean_reversion", True)),
        enable_funding=bool(sys_raw.get("enable_funding", False)),
        enable_quality=bool(sys_raw.get("enable_quality", True)),
        enable_rl=bool(sys_raw.get("enable_rl", True)) and not args.no_rl,
        enable_regime=bool(sys_raw.get("enable_regime", True)),
        adaptive_meta=bool(sys_raw.get("adaptive_meta", True)),
        agent_prior=sys_raw.get("agent_prior"),
        vol_target=sys_raw.get("vol_target"),
        model_path=args.model,
        corr_penalty=float(sys_raw.get("corr_penalty", 0.65)),
        meta_shrink=float(sys_raw.get("meta_shrink", 0.05)),
        rebalance_alpha=float(sys_raw.get("rebalance_alpha", 0.18)),
        min_rebalance_l1=float(sys_raw.get("min_rebalance_l1", 0.12)),
    )

    dry_run = not args.confirm
    if args.confirm:
        print("WARNING: --confirm set; will attempt demo orders if API keys present.")
    print(
        "NOTE: offline last-bar replay of feature panel "
        f"(data/features/panel_{cfg.timeframe}.npz). Not a live feed."
    )

    mas = MultiAgentSystem(cfg, system=system, dry_run=dry_run, risk_cfg=risk_raw)
    result = mas.run_live_once()
    out = {
        "mode": "offline_last_bar",
        "decision": result["decision"],
        "agent_weights": result["agent_weights"],
        "regime": result.get("regime"),
        "fill_executed": result["fill"].get("executed"),
        "gross": result["decision"]["gross"],
        "net": result["decision"]["net"],
        "allowed": result["decision"]["allowed"],
        "dry_run": dry_run,
    }
    print(json.dumps(out, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
