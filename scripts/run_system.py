#!/usr/bin/env python3
"""Run the full multi-agent trading system (backtest or paper once)."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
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


def _run_pytest_for_release() -> tuple[bool, int]:
    """Release status requires an executed, passing test suite."""
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "--tb=line"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    output = (result.stdout or "") + (result.stderr or "")
    print(output[-4000:])
    matches = re.findall(r"\b(\d+)\s+passed\b", output)
    passed = int(matches[-1]) if matches else 0
    return result.returncode == 0, passed


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Multi-agent OKX market-neutral system")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--agents-config", default="configs/agents.yaml")
    parser.add_argument("--mode", choices=["backtest", "paper", "health", "audit", "release"], default="backtest")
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

    # Fallbacks = best OOS book (ir_mom_24 · α0.18 · gate0.20 · pure mom)
    system = SystemConfig(
        enable_momentum=bool(sys_raw.get("enable_momentum", True)),
        enable_mean_reversion=bool(sys_raw.get("enable_mean_reversion", False)),
        enable_funding=bool(sys_raw.get("enable_funding", False)),
        enable_quality=bool(sys_raw.get("enable_quality", False)),
        enable_rl=bool(sys_raw.get("enable_rl", False)) and not args.no_rl,
        enable_regime=bool(sys_raw.get("enable_regime", True)),
        adaptive_meta=bool(sys_raw.get("adaptive_meta", True)) and not args.no_adaptive,
        agent_prior=sys_raw.get("agent_prior"),
        vol_target=sys_raw.get("vol_target"),
        model_path=args.model,
        rebuild_features=args.rebuild_features or bool(sys_raw.get("rebuild_features", False)),
        refresh_data=bool(sys_raw.get("refresh_data", False)),
        corr_penalty=float(sys_raw.get("corr_penalty", 0.0)),
        meta_shrink=float(sys_raw.get("meta_shrink", 0.0)),
        rebalance_alpha=float(sys_raw.get("rebalance_alpha", 0.18)),
        min_rebalance_l1=float(sys_raw.get("min_rebalance_l1", 0.20)),
        dynamic_mix=bool(sys_raw.get("dynamic_mix", False)),
        dyn_window=int(sys_raw.get("dyn_window", 72)),
        dyn_temperature=float(sys_raw.get("dyn_temperature", 4.0)),
    )

    if args.mode == "paper" and args.confirm:
        from tl_trading.paper.broker import assert_demo_order_environment

        assert_demo_order_environment()

    dry_run = not args.confirm
    risk_for_run = dict(risk_raw)
    # Research OOS equity must not be crushed by demo USDT notional caps
    # (those caps are for live ~5k accounts; on 10k research equity they pin gross≈0.28).
    if args.mode == "backtest":
        for k in ("max_gross_notional", "max_side_notional", "max_name_notional"):
            risk_for_run[k] = 0.0
    mas = MultiAgentSystem(cfg, system=system, dry_run=dry_run, risk_cfg=risk_for_run)

    if args.mode == "health":
        ctx = mas.setup()
        print(json.dumps({"n_assets": ctx["n_assets"], "features": ctx["feature_names"]}, indent=2))
        return 0

    if args.mode == "audit":
        from tl_trading.research.audit import build_release_audit

        report = build_release_audit(cfg, raw, n_folds=4, test_frac=0.08, min_train=800)
        print(
            json.dumps(
                {
                    "version": report.get("version"),
                    "summary": report.get("summary"),
                    "pass_gate": report.get("pass_gate"),
                    "windows": report.get("windows"),
                    "path": report.get("path"),
                },
                indent=2,
                default=str,
            )
        )
        gates = report.get("pass_gate") or {}
        return 0 if all(gates.values()) else 2

    if args.mode == "release":
        from tl_trading.research.audit import build_release_audit
        from tl_trading.research.release import build_release_manifest

        pytest_ok, pytest_n_passed = _run_pytest_for_release()
        report = build_release_audit(cfg, raw, n_folds=4, test_frac=0.08, min_train=800)
        manifest = build_release_manifest(
            log_dir=cfg.log_dir,
            data_dir=getattr(cfg, "data_dir", "data"),
            pytest_ok=pytest_ok,
            pytest_n_passed=pytest_n_passed,
            extra={"audit_path": report.get("path")},
        )
        print(
            json.dumps(
                {
                    "package_version": manifest.get("package_version"),
                    "release_ok": manifest.get("release_ok"),
                    "release_gates": manifest.get("release_gates"),
                    "audit_gates": report.get("pass_gate"),
                    "path": manifest.get("path"),
                },
                indent=2,
                default=str,
            )
        )
        return 0 if manifest.get("release_ok") else 2

    if args.mode == "paper":
        result = mas.run_live_once()
        fill = result.get("fill") or {}
        payload = {
            "decision": result["decision"],
            "agent_weights": result["agent_weights"],
            "fill_executed": fill.get("executed"),
            "fill_diag": fill.get("fill_diag"),
            "why_no_fill": fill.get("why_no_fill") or fill.get("reason"),
            "gross": result["decision"]["gross"],
            "net": result["decision"]["net"],
            "allowed": result["decision"]["allowed"],
            "notionals": result.get("notionals"),
        }
        print(json.dumps(payload, indent=2, default=str))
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
