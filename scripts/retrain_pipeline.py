#!/usr/bin/env python3
"""After large collect: rebuild features → train → multi-agent backtest → dashboard."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tl_trading.config import load_config
from tl_trading.data.storage import load_ohlcv, load_panel, raw_path
from tl_trading.features.pipeline import build_and_save
from tl_trading.train.trainer import train_ppo
from tl_trading.utils.logging import setup_logging


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--timesteps", type=int, default=400_000)
    ap.add_argument("--config", default="configs/train_ppo.yaml")
    ap.add_argument("--min-aligned-bars", type=int, default=3000)
    args = ap.parse_args()

    cfg = load_config(args.config)
    setup_logging(log_dir=cfg.log_dir)

    print("=== raw bar counts ===")
    for s in cfg.symbols:
        p = raw_path(cfg.raw_dir, s.okx_id, cfg.timeframe)
        n = len(load_ohlcv(p)) if Path(p).exists() else 0
        print(f"  {s.okx_id:20s} {n}")

    print("=== build features ===")
    panel_path = build_and_save(cfg)
    panel = load_panel(panel_path)
    T, N, F = panel["features"].shape
    print(f"panel T={T} N={N} F={F}")
    if T < args.min_aligned_bars:
        print(f"WARNING: aligned T={T} < {args.min_aligned_bars}; training anyway")

    print(f"=== train RecurrentPPO {args.timesteps} steps (custom extractor) ===")
    model = train_ppo(
        cfg,
        panel_path=panel_path,
        total_timesteps=args.timesteps,
        use_custom_extractor=True,
    )
    print("model", model)

    # multi-agent backtest
    from tl_trading.agents.orchestrator import MultiAgentSystem, SystemConfig

    # Align with agents.yaml best book; only attach RL if train produced a model
    agents_yaml = ROOT / "configs" / "agents.yaml"
    risk_cfg: dict = {}
    sys_raw: dict = {}
    if agents_yaml.exists():
        import yaml

        raw = yaml.safe_load(agents_yaml.read_text(encoding="utf-8")) or {}
        risk_cfg = raw.get("risk") or {}
        sys_raw = raw.get("system") or {}
    sys_cfg = SystemConfig(
        enable_momentum=bool(sys_raw.get("enable_momentum", True)),
        enable_mean_reversion=bool(sys_raw.get("enable_mean_reversion", False)),
        enable_funding=bool(sys_raw.get("enable_funding", False)),
        enable_quality=bool(sys_raw.get("enable_quality", False)),
        enable_rl=bool(sys_raw.get("enable_rl", False)) and bool(model),
        enable_regime=bool(sys_raw.get("enable_regime", True)),
        adaptive_meta=bool(sys_raw.get("adaptive_meta", True)),
        agent_prior=sys_raw.get("agent_prior"),
        model_path=str(model) if model else None,
        corr_penalty=float(sys_raw.get("corr_penalty", 0.0)),
        meta_shrink=float(sys_raw.get("meta_shrink", 0.0)),
        rebalance_alpha=float(sys_raw.get("rebalance_alpha", 0.18)),
        min_rebalance_l1=float(sys_raw.get("min_rebalance_l1", 0.20)),
        dynamic_mix=bool(sys_raw.get("dynamic_mix", False)),
        dyn_window=int(sys_raw.get("dyn_window", 72)),
        dyn_temperature=float(sys_raw.get("dyn_temperature", 4.0)),
    )
    mas = MultiAgentSystem(cfg, system=sys_cfg, dry_run=True, risk_cfg=risk_cfg)
    result = mas.run_backtest(split="test")
    print(json.dumps(result["metrics"], indent=2, default=str))
    if result.get("dashboard"):
        dash_src = Path(result["dashboard"])
        dash_dst = ROOT / "tl-desk-ui" / "public" / "dashboard.json"
        if dash_src.exists():
            dash_dst.parent.mkdir(parents=True, exist_ok=True)
            dash_dst.write_bytes(dash_src.read_bytes())
            print("dashboard ->", dash_dst)
    print("PIPELINE_DONE", model)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
