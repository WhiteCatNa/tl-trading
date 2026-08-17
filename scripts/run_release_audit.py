#!/usr/bin/env python3
"""v1.0 release audit CLI — multi-window OOS + factor IC (offline)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tl_trading.config import load_config
from tl_trading.research.audit import build_release_audit
from tl_trading.utils.logging import setup_logging


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="TL Trading release audit (multi-window OOS + IC)")
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--agents-config", default="configs/agents.yaml")
    p.add_argument("--folds", type=int, default=4)
    p.add_argument("--test-frac", type=float, default=0.30)
    p.add_argument("--min-train", type=int, default=800)
    p.add_argument("--ic-top", type=int, default=15)
    p.add_argument("--out-dir", default=None)
    p.add_argument("--decision-stride", type=int, default=1, help="1=every 1H bar; 24=live-matched daily")
    args = p.parse_args(argv)

    cfg = load_config(args.config)
    setup_logging(log_dir=cfg.log_dir)
    agents_path = Path(args.agents_config)
    if not agents_path.is_absolute():
        agents_path = ROOT / agents_path
    agents_raw = yaml.safe_load(agents_path.read_text(encoding="utf-8")) or {}

    report = build_release_audit(
        cfg,
        agents_raw,
        n_folds=args.folds,
        test_frac=args.test_frac,
        min_train=args.min_train,
        ic_top_k=args.ic_top,
        out_dir=args.out_dir or Path(cfg.log_dir) / "audit",
        decision_stride=max(1, int(args.decision_stride)),
    )
    # compact stdout
    out = {
        "version": report.get("version"),
        "summary": report.get("summary"),
        "pass_gate": report.get("pass_gate"),
        "windows": report.get("windows"),
        "factor_ic_top5": (report.get("factor_ic_top") or [])[:5],
        "path": report.get("path"),
    }
    print(json.dumps(out, indent=2, default=str))
    return 0 if report.get("all_gates_pass") else 2


if __name__ == "__main__":
    raise SystemExit(main())
