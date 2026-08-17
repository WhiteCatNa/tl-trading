#!/usr/bin/env python3
"""Collect OKX USDT-SWAP OHLCV (+ funding) into parquet."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# allow running without install
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tl_trading.config import load_config
from tl_trading.data.collector import collect_universe
from tl_trading.data.okx_client import OkxClient
from tl_trading.utils.logging import setup_logging


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Collect OKX perpetual OHLCV data")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--lookback-days", type=int, default=None)
    parser.add_argument("--five-years", action="store_true", help="collect the minimum five-year audit horizon")
    parser.add_argument(
        "--full",
        action="store_true",
        help="refetch from lookback start; ignore existing parquet (slow)",
    )
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    if args.lookback_days is not None:
        cfg.lookback_days = args.lookback_days
    if args.five_years:
        cfg.lookback_days = max(cfg.lookback_days, 1825)
    setup_logging(log_dir=cfg.log_dir)

    client = OkxClient(demo=True)
    paths = collect_universe(cfg, client=client, full_refresh=bool(args.full))
    print(f"Collected {len(paths)} symbols:")
    for k, v in paths.items():
        print(f"  {k}: {v}")
    return 0 if paths else 1


if __name__ == "__main__":
    raise SystemExit(main())
