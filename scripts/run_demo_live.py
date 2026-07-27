#!/usr/bin/env python3
"""OKX *demo* live-once / loop: multi-agent → risk → paper broker → reconcile.

Safety:
  - Requires OKX_DEMO=1 in .env
  - Default is dry-run; pass --confirm to send simulated-trading orders
  - Never commits .env

Loop sequence (each bar):
  1) sync equity + exchange positions → seed meta book
  2) signal → risk → place orders
  3) re-fetch positions → residual try-orders → ALIGNED check
  4) only then sleep / next iter

Examples:
  python scripts/run_demo_live.py --once
  python scripts/run_demo_live.py --once --confirm
  python scripts/run_demo_live.py --loop --confirm          # default: 24h rebalance
  python scripts/run_demo_live.py --loop --interval 3600 --confirm  # override to 1H
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import yaml
from loguru import logger

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tl_trading.agents.orchestrator import MultiAgentSystem, SystemConfig
from tl_trading.config import load_config
from tl_trading.paper.broker import assert_demo_order_environment
from tl_trading.utils.logging import setup_logging


def _agents_cfg(path: str) -> tuple[dict, dict]:
    p = Path(path)
    if not p.is_absolute():
        p = ROOT / p
    raw = yaml.safe_load(p.read_text(encoding="utf-8")) if p.exists() else {}
    return (raw or {}).get("system", {}) or {}, (raw or {}).get("risk", {}) or {}


def _build_system(cfg, agents_path: str, model: str | None, dry_run: bool, no_rl: bool) -> MultiAgentSystem:
    sys_raw, risk_raw = _agents_cfg(agents_path)
    # Fallbacks = best OOS book (ir_mom_24 pure mom · α0.18 · gate0.20)
    system = SystemConfig(
        enable_momentum=bool(sys_raw.get("enable_momentum", True)),
        enable_mean_reversion=bool(sys_raw.get("enable_mean_reversion", False)),
        enable_funding=bool(sys_raw.get("enable_funding", False)),
        enable_quality=bool(sys_raw.get("enable_quality", False)),
        enable_rl=bool(sys_raw.get("enable_rl", False)) and not no_rl and bool(model),
        enable_regime=bool(sys_raw.get("enable_regime", True)),
        adaptive_meta=bool(sys_raw.get("adaptive_meta", True)),
        agent_prior=sys_raw.get("agent_prior"),
        vol_target=sys_raw.get("vol_target"),
        model_path=model,
        corr_penalty=float(sys_raw.get("corr_penalty", 0.0)),
        meta_shrink=float(sys_raw.get("meta_shrink", 0.0)),
        rebalance_alpha=float(sys_raw.get("rebalance_alpha", 0.18)),
        min_rebalance_l1=float(sys_raw.get("min_rebalance_l1", 0.20)),
        dynamic_mix=bool(sys_raw.get("dynamic_mix", False)),
        dyn_window=int(sys_raw.get("dyn_window", 72)),
        dyn_temperature=float(sys_raw.get("dyn_temperature", 4.0)),
    )
    return MultiAgentSystem(cfg, system=system, dry_run=dry_run, risk_cfg=risk_raw)


def _assert_demo_only() -> None:
    assert_demo_order_environment()


def _sync_book(mas: MultiAgentSystem) -> dict:
    """Pre-step: pull exchange positions into execution + meta (try/except, never raise)."""
    out: dict = {"equity": None, "n_pos": 0, "positions": {}}
    try:
        broker = mas.execution.broker
        if broker is None:
            return out
        try:
            eq = float(broker.fetch_equity())
            if eq > 0:
                mas.execution.set_equity(eq)
                if hasattr(mas.risk, "sync_equity"):
                    mas.risk.sync_equity(eq)
                else:
                    mas.risk.update_equity(eq)
                out["equity"] = eq
        except Exception as e:  # noqa: BLE001
            logger.warning("pre-sync equity failed: {}", e)
        try:
            book = mas.execution.sync_book_from_exchange()
            if book is not None:
                # Strategy-gross seed (not raw risk-scaled book) — see MultiAgentSystem._meta_prev_from_book
                mas.meta._prev_weights = mas._meta_prev_from_book(book)
            pos = broker.fetch_positions_contracts()
            open_pos = {k: v for k, v in pos.items() if abs(float(v)) > 1e-8}
            out["positions"] = open_pos
            out["n_pos"] = len(open_pos)
        except Exception as e:  # noqa: BLE001
            logger.warning("pre-sync positions failed: {}", e)
    except Exception as e:  # noqa: BLE001
        logger.warning("pre-sync failed: {}", e)
    return out


def _extra_reconcile(mas: MultiAgentSystem, max_rounds: int = 2) -> dict:
    """Post-step safety: another reconcile pass if still misaligned."""
    try:
        broker = mas.execution.broker
        if broker is None or mas.execution.dry_run or mas.execution.offline:
            return {"aligned": True, "note": "skip"}
        rep = broker.reconcile_positions(
            order_type=mas.cfg.paper.order_type,
            max_rounds=max_rounds,
        )
        try:
            book = mas.execution.sync_book_from_exchange()
            if book is not None:
                mas.meta._prev_weights = mas._meta_prev_from_book(book)
        except Exception as e:  # noqa: BLE001
            logger.debug("post-reconcile book sync: {}", e)
        return rep
    except Exception as e:  # noqa: BLE001
        logger.exception("extra reconcile failed: {}", e)
        return {"aligned": False, "errors": [str(e)]}


def run_once(mas: MultiAgentSystem, *, do_setup: bool = False) -> dict:
    """One bar: sync book → trade → reconcile → report aligned."""
    if do_setup or not mas._ready:
        mas.setup()

    pre = _sync_book(mas)
    if pre.get("equity"):
        logger.info("Demo equity USDT≈{:.2f} | open_pos={}", pre["equity"], pre["n_pos"])

    result = mas.run_live_once()
    fill = result.get("fill") or {}
    diag = fill.get("fill_diag") or {}
    why = fill.get("why_no_fill") or diag.get("reasons") or []
    if why:
        logger.warning("Fill diagnostics: {}", why)

    # If execute-path reconcile said not aligned, try one more residual pass
    rec = result.get("reconcile") or fill.get("reconcile") or {}
    aligned = bool(result.get("aligned") if "aligned" in result else fill.get("aligned"))
    if not aligned and not mas.execution.dry_run:
        logger.warning("Not aligned after fill — running extra reconcile…")
        extra = _extra_reconcile(mas, max_rounds=2)
        rec = {**rec, "extra": {
            "aligned": extra.get("aligned"),
            "rounds": extra.get("rounds"),
            "misaligned": extra.get("misaligned"),
            "n_corrective": len(extra.get("corrective_orders") or []),
            "errors": extra.get("errors"),
        }}
        aligned = bool(extra.get("aligned"))
        result["aligned"] = aligned
        result["reconcile"] = rec

    # Final positions snapshot (source of truth)
    pos = result.get("exchange_positions") or {}
    try:
        if mas.execution.broker is not None:
            pos = mas.execution.broker.fetch_positions_contracts()
    except Exception as e:  # noqa: BLE001
        logger.warning("final position fetch failed: {}", e)
    open_pos = {k: v for k, v in (pos or {}).items() if abs(float(v)) > 1e-8}
    logger.info(
        "Open positions ({}) aligned={} : {}",
        len(open_pos),
        aligned,
        open_pos,
    )

    out = {
        "mode": "demo_live_once",
        "equity": pre.get("equity"),
        "regime": result.get("regime"),
        "allowed": result["decision"]["allowed"],
        "decision_reasons": result["decision"].get("reasons"),
        "gross": result["decision"]["gross"],
        "net": result["decision"]["net"],
        "agent_weights": result["agent_weights"],
        "weights": result["decision"]["weights"],
        "fill_executed": fill.get("executed"),
        "aligned": aligned,
        "dry_run": fill.get("dry_run", mas.execution.dry_run),
        "fill_diag": diag,
        "reconcile": rec,
        "why_no_fill": why,
        "notionals": result.get("notionals"),
        "exchange_positions": open_pos,
        "pre_sync_positions": pre.get("positions") or {},
        "orders": fill.get("orders", []),
    }
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="OKX demo multi-agent live runner")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--agents-config", default="configs/agents.yaml")
    ap.add_argument("--model", default=None, help="Optional RL zip (usually leave off)")
    ap.add_argument("--no-rl", action="store_true", default=True)
    ap.add_argument("--confirm", action="store_true", help="Send DEMO orders (not dry-run)")
    ap.add_argument("--once", action="store_true", default=True)
    ap.add_argument("--loop", action="store_true", help="Repeat every --interval seconds")
    ap.add_argument(
        "--interval",
        type=int,
        default=None,
        help="Loop interval seconds (default: configs paper.poll_seconds, usually 86400=24h)",
    )
    ap.add_argument("--max-iters", type=int, default=0, help="0 = infinite when --loop")
    ap.add_argument("--refresh-features", action="store_true", help="Rebuild feature panel each iter")
    ap.add_argument(
        "--align-retry-sec",
        type=int,
        default=15,
        help="If not aligned after bar, wait this many seconds and re-reconcile once before sleep",
    )
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    setup_logging(log_dir=cfg.log_dir)
    _assert_demo_only()

    # Live cadence from paper.poll_seconds (strategy default 24h)
    if args.interval is None:
        args.interval = int(getattr(cfg.paper, "poll_seconds", 86400) or 86400)
    args.interval = max(300, int(args.interval))

    dry_run = not args.confirm
    if args.confirm:
        logger.warning("CONFIRM: placing OKX *simulated-trading* orders (demo). Not live mainnet.")
    else:
        logger.info("Dry-run mode (no orders). Pass --confirm to trade on demo.")

    mas = _build_system(cfg, args.agents_config, args.model, dry_run=dry_run, no_rl=args.no_rl)

    from tl_trading.paper.broker import PaperBroker

    broker = PaperBroker(cfg.symbols, dry_run=True)
    eq = broker.fetch_equity()
    logger.info("Connected demo account equity≈{:.4f} USDT (keys ok={})", eq, broker._has_keys)

    iters = 0
    first = True
    while True:
        if args.refresh_features:
            from tl_trading.features.pipeline import build_and_save

            logger.info("Rebuilding features…")
            try:
                build_and_save(cfg)
            except Exception as e:  # noqa: BLE001
                logger.exception("feature rebuild failed (continue with old panel): {}", e)
            else:
                mas = _build_system(
                    cfg, args.agents_config, args.model, dry_run=dry_run, no_rl=args.no_rl
                )
                first = True

        try:
            out = run_once(mas, do_setup=first)
        except Exception as e:  # noqa: BLE001 — loop must survive one bad bar
            logger.exception("run_once crashed: {}", e)
            out = {"aligned": False, "error": str(e), "exchange_positions": {}}
        first = False

        # Loop: if still misaligned, brief pause + one more residual pass
        if args.loop and not out.get("aligned") and not dry_run:
            wait = max(5, int(args.align_retry_sec))
            logger.warning("Bar not aligned — wait {}s then residual reconcile", wait)
            time.sleep(wait)
            try:
                extra = _extra_reconcile(mas, max_rounds=2)
                out["aligned"] = bool(extra.get("aligned"))
                out.setdefault("reconcile", {})["loop_retry"] = {
                    "aligned": extra.get("aligned"),
                    "misaligned": extra.get("misaligned"),
                    "n_corrective": len(extra.get("corrective_orders") or []),
                }
                if mas.execution.broker is not None:
                    pos = mas.execution.broker.fetch_positions_contracts()
                    out["exchange_positions"] = {
                        k: v for k, v in pos.items() if abs(float(v)) > 1e-8
                    }
                logger.info(
                    "Loop retry aligned={} positions={}",
                    out["aligned"],
                    out.get("exchange_positions"),
                )
            except Exception as e:  # noqa: BLE001
                logger.exception("loop align retry failed: {}", e)

        print(json.dumps(out, indent=2, default=str)[:5000])
        log_path = Path(cfg.log_dir) / "demo" / f"live_{int(time.time())}.json"
        try:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            log_path.write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
            logger.info(
                "Wrote {} | aligned={} n_pos={}",
                log_path,
                out.get("aligned"),
                len(out.get("exchange_positions") or {}),
            )
        except Exception as e:  # noqa: BLE001
            logger.warning("write log failed: {}", e)

        if not args.loop:
            break
        iters += 1
        if args.max_iters and iters >= args.max_iters:
            break
        logger.info(
            "Sleeping {}s until next bar (last aligned={})…",
            args.interval,
            out.get("aligned"),
        )
        # floor 60s so misconfigured --interval=0 doesn't spin
        time.sleep(max(60, int(args.interval)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
