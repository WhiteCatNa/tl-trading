#!/usr/bin/env python3
"""Backtest a trained policy or CS-momentum baseline."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tl_trading.backtest.engine import (
    baseline_cs_momentum,
    run_policy_backtest,
    save_backtest_report,
)
from tl_trading.config import load_config
from tl_trading.data.storage import load_panel
from tl_trading.train.walk_forward import single_split
from tl_trading.utils.logging import setup_logging


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Backtest policy")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--model", default=None, help="Path to RecurrentPPO zip")
    parser.add_argument("--baseline", action="store_true", help="Run CS momentum baseline")
    parser.add_argument("--split", choices=["test", "val", "all"], default="test")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    setup_logging(log_dir=cfg.log_dir)
    panel = load_panel(Path(cfg.feature_dir) / f"panel_{cfg.timeframe}.parquet")
    n = panel["features"].shape[0]
    split = single_split(n, train_ratio=cfg.train.train_ratio, val_ratio=0.1)

    if args.split == "test":
        start, end = split.val_end, split.test_end - 1
    elif args.split == "val":
        start, end = split.train_end, split.val_end - 1
    else:
        start, end = 0, n - 1

    if args.baseline or not args.model:
        result = baseline_cs_momentum(panel, cfg, start=start, end=end)
    else:
        result = run_policy_backtest(args.model, panel, cfg, start=start, end=end)

    path = save_backtest_report(result, cfg.log_dir)
    print(result["metrics"])
    print(f"Report: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
