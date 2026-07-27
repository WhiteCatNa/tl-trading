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

    # Fallbacks = best OOS book (ir_mom_24 pure mom · α0.18 · gate0.20)
    system = SystemConfig(
        enable_momentum=bool(sys_raw.get("enable_momentum", True)),
        enable_mean_reversion=bool(sys_raw.get("enable_mean_reversion", False)),
        enable_funding=bool(sys_raw.get("enable_funding", False)),
        enable_quality=bool(sys_raw.get("enable_quality", False)),
        enable_rl=bool(sys_raw.get("enable_rl", False)) and not args.no_rl,
        enable_regime=bool(sys_raw.get("enable_regime", True)),
        adaptive_meta=bool(sys_raw.get("adaptive_meta", True)),
        agent_prior=sys_raw.get("agent_prior"),
        vol_target=sys_raw.get("vol_target"),
        model_path=args.model,
        corr_penalty=float(sys_raw.get("corr_penalty", 0.0)),
        meta_shrink=float(sys_raw.get("meta_shrink", 0.0)),
        rebalance_alpha=float(sys_raw.get("rebalance_alpha", 0.18)),
        min_rebalance_l1=float(sys_raw.get("min_rebalance_l1", 0.20)),
        dynamic_mix=bool(sys_raw.get("dynamic_mix", False)),
        dyn_window=int(sys_raw.get("dyn_window", 72)),
        dyn_temperature=float(sys_raw.get("dyn_temperature", 4.0)),
    )

    dry_run = not args.confirm
    if args.confirm:
        from tl_trading.paper.broker import assert_demo_order_environment

        assert_demo_order_environment()
        print("WARNING: --confirm set; will attempt Demo orders if account checks pass.")
    print(
        "NOTE: offline last-bar replay of feature panel "
        f"(data/features/panel_{cfg.timeframe}.npz). Not a live feed."
    )

    mas = MultiAgentSystem(cfg, system=system, dry_run=dry_run, risk_cfg=risk_raw)
    result = mas.run_live_once()
    fill = result.get("fill") or {}
    out = {
        "mode": "offline_last_bar",
        "decision": result["decision"],
        "agent_weights": result["agent_weights"],
        "regime": result.get("regime"),
        "fill_executed": fill.get("executed"),
        "fill_diag": fill.get("fill_diag"),
        "why_no_fill": fill.get("why_no_fill") or fill.get("reason"),
        "gross": result["decision"]["gross"],
        "net": result["decision"]["net"],
        "allowed": result["decision"]["allowed"],
        "dry_run": dry_run,
        "notionals": result.get("notionals"),
    }
    print(json.dumps(out, indent=2, default=str))
    if out.get("why_no_fill"):
        print("\n# why no fill / skip reasons:")
        for line in out["why_no_fill"] if isinstance(out["why_no_fill"], list) else [out["why_no_fill"]]:
            print(f"  - {line}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
