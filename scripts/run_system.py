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

from tl_trading.agents.orchestrator import MultiAgentSystem, system_from_yaml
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
    risk_raw = raw.get("risk", {}) or {}

    system = system_from_yaml(
        raw,
        no_rl=args.no_rl,
        no_adaptive=args.no_adaptive,
        model_path=args.model,
        rebuild_features=args.rebuild_features,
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

        report = build_release_audit(cfg, raw, n_folds=4, test_frac=0.30, min_train=800)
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
        return 0 if report.get("all_gates_pass") else 2

    if args.mode == "release":
        from tl_trading.research.audit import build_release_audit
        from tl_trading.research.release import build_release_manifest

        pytest_ok, pytest_n_passed = _run_pytest_for_release()
        report = build_release_audit(cfg, raw, n_folds=4, test_frac=0.30, min_train=800)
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
