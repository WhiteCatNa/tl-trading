#!/usr/bin/env python3
"""Build cross-sectional feature panel from raw parquet."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tl_trading.config import load_config
from tl_trading.features.pipeline import build_and_save
from tl_trading.utils.logging import setup_logging


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build feature panel")
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    setup_logging(log_dir=cfg.log_dir)
    path = build_and_save(cfg)
    print(f"Feature panel saved: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
