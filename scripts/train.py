#!/usr/bin/env python3
"""Train RecurrentPPO + LSTM on feature panel."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tl_trading.config import load_config
from tl_trading.train.trainer import train_ppo
from tl_trading.utils.logging import setup_logging


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train LSTM-PPO policy")
    parser.add_argument("--config", default="configs/train_ppo.yaml")
    parser.add_argument("--timesteps", type=int, default=None)
    parser.add_argument("--panel", default=None)
    parser.add_argument(
        "--custom-extractor",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use custom cross-sectional extractor (default: on)",
    )
    parser.add_argument(
        "--extractor",
        choices=["attn", "cnn", "none"],
        default="attn",
        help="attn=SharedCrossSectional, cnn=CNNCrossSectional (LSTM-PPO-CNN)",
    )
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    setup_logging(log_dir=cfg.log_dir)
    extractor = "none" if not args.custom_extractor else args.extractor
    out = train_ppo(
        cfg,
        panel_path=args.panel,
        total_timesteps=args.timesteps,
        use_custom_extractor=bool(args.custom_extractor) and extractor != "none",
        extractor=extractor if extractor != "none" else "attn",
    )
    print(f"Model saved: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
