#!/usr/bin/env python3
"""Local desk API for multi-page UI: positions, OHLCV, live orders (demo only).

Safety:
  - OKX_DEMO=1 required for any order
  - Default dry_run unless confirm=true
  - Binds 127.0.0.1 only
"""

from __future__ import annotations

import json
import sys
import threading
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from loguru import logger

from tl_trading.config import load_config, okx_credentials
from tl_trading.data.storage import load_ohlcv, load_panel, raw_path
from tl_trading.paper.broker import PaperBroker

app = FastAPI(title="TL Desk API", version="2.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://127.0.0.1:5173", "http://localhost:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)

CFG = load_config(str(ROOT / "configs" / "default.yaml"))
HISTORY: list[dict[str, Any]] = []

# In-process release audit job (offline only; never touches OKX order path)
_AUDIT_JOB: dict[str, Any] = {
    "running": False,
    "started": None,
    "finished": None,
    "error": None,
    "path": None,
    "all_gates_pass": None,
    "summary": None,
}
_AUDIT_LOCK = threading.Lock()


def _dashboard() -> dict:
    p = ROOT / "logs" / "dashboard" / "latest.json"
    if not p.exists():
        return {}
    return json.loads(p.read_text(encoding="utf-8"))


class OrderReq(BaseModel):
    symbol: str = Field(..., description="e.g. BTC-USDT-SWAP or BTC/USDT:USDT")
    side: str = Field(..., pattern="^(buy|sell)$")
    notional_usdt: float = Field(..., gt=0, le=50_000)
    confirm: bool = False
    dry_run: bool = True


class LiveReq(BaseModel):
    confirm: bool = False
    refresh_features: bool = False
    retrain: bool = False
    timesteps: int = 50_000


@app.get("/api/health")
def health() -> dict:
    """Ops health: package version + demo keys + audit/release snapshot."""
    from tl_trading import __version__
    from tl_trading.research.release import load_audit_snapshot

    creds = okx_credentials()
    demo = str(creds.get("demo", "1"))
    has_keys = bool(creds.get("apiKey") and creds.get("secret") and creds.get("password"))
    audit = load_audit_snapshot(ROOT / "logs")
    release_path = ROOT / "logs" / "release" / "latest.json"
    release_meta: dict[str, Any] = {}
    if release_path.exists():
        try:
            release_meta = json.loads(release_path.read_text(encoding="utf-8"))
        except Exception:
            release_meta = {}
    ok = True
    reasons: list[str] = []
    if demo not in ("1", "true", "True", "yes"):
        ok = False
        reasons.append("OKX_DEMO not set — refusing non-demo posture")
    return {
        "ok": ok,
        "version": __version__,
        "api": "2.0.0",
        "demo": demo,
        "has_keys": has_keys,
        "reasons": reasons,
        "audit": {
            "present": audit is not None,
            "all_gates_pass": (audit or {}).get("all_gates_pass"),
            "n_folds": ((audit or {}).get("summary") or {}).get("n_folds"),
            "mean_sharpe": ((audit or {}).get("summary") or {}).get("mean_sharpe"),
            "blend_mean_ic": ((audit or {}).get("summary") or {}).get("blend_mean_ic"),
        },
        "release": {
            "present": bool(release_meta),
            "release_ok": release_meta.get("release_ok"),
            "package_version": release_meta.get("package_version"),
            "gates": release_meta.get("release_gates"),
        },
        "time": time.time(),
    }


@app.get("/api/release")
def release_latest() -> dict:
    """Latest v2 release manifest (pytest + audit + panel)."""
    p = ROOT / "logs" / "release" / "latest.json"
    if not p.exists():
        return {
            "ok": False,
            "message": "no release yet — run: python scripts/run_release_2.py",
            "version": "2.0.0",
        }
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except Exception as e:
        raise HTTPException(500, f"release parse failed: {e}") from e
    return {"ok": True, "path": str(p), **data}


@app.get("/api/system")
def system_status() -> dict:
    """Institutional ops snapshot: strategy · safety · book · cadence."""
    import yaml

    creds = okx_credentials()
    demo_ok = str(creds.get("demo", "1")).lower() in ("1", "true", "yes")
    agents_path = ROOT / "configs" / "agents.yaml"
    agents: dict[str, Any] = {}
    try:
        agents = yaml.safe_load(agents_path.read_text(encoding="utf-8")) or {}
    except Exception as e:
        logger.warning("agents.yaml load: {}", e)
    sys_cfg = agents.get("system") or {}
    risk_cfg = agents.get("risk") or {}
    paper = getattr(CFG, "paper", None)

    br = PaperBroker(CFG.symbols, dry_run=True)
    eq = 0.0
    free = 0.0
    pos: dict[str, float] = {}
    book_source = "exchange"
    try:
        eq = float(br.fetch_equity())
        free = float(br.fetch_free_usdt()) if hasattr(br, "fetch_free_usdt") else eq
        pos = br.fetch_positions_contracts()
        # OKX outage / fallback: fetch_equity returns 10k default with empty book
        open_now = {k: float(v) for k, v in (pos or {}).items() if abs(float(v)) > 1e-8}
        if not open_now and abs(eq - 10_000.0) < 1e-6:
            raise RuntimeError("exchange book empty with default equity — use last live snapshot")
    except Exception as e:
        logger.warning("system_status book: {}", e)
        book_source = "last_live_snapshot"
        try:
            demo_dir = ROOT / "logs" / "demo"
            files = sorted(demo_dir.glob("live_*.json"), key=lambda p: p.stat().st_mtime)
            if files:
                snap = json.loads(files[-1].read_text(encoding="utf-8"))
                eq = float(snap.get("equity") or eq or 0.0)
                free = eq
                pos = {
                    k: float(v)
                    for k, v in (snap.get("exchange_positions") or {}).items()
                    if abs(float(v)) > 1e-8
                }
        except Exception as e2:
            logger.warning("snapshot fallback: {}", e2)
    open_pos = {k: float(v) for k, v in (pos or {}).items() if abs(float(v)) > 1e-8}

    # latest live decision
    last_live: dict[str, Any] = {}
    demo_dir = ROOT / "logs" / "demo"
    try:
        files = sorted(demo_dir.glob("live_*.json"), key=lambda p: p.stat().st_mtime)
        if files:
            last_live = json.loads(files[-1].read_text(encoding="utf-8"))
    except Exception:
        last_live = {}

    loop_meta: dict[str, Any] = {}
    pid_path = ROOT / "logs" / "demo_loop.pid"
    if pid_path.exists():
        try:
            loop_meta = json.loads(pid_path.read_text(encoding="utf-8"))
        except Exception:
            loop_meta = {}

    enabled = [
        k.replace("enable_", "")
        for k, v in sys_cfg.items()
        if str(k).startswith("enable_") and bool(v)
    ]
    return {
        "ok": True,
        "safety": {
            "demo_only": demo_ok,
            "has_keys": bool(creds.get("apiKey") and creds.get("secret") and creds.get("password")),
            "bind": "127.0.0.1",
            "min_notional_usdt": float(getattr(paper, "min_notional_usdt", 10.0) or 10.0),
            "min_rebalance_l1": float(getattr(paper, "min_rebalance_l1", 0.20) or 0.20),
            "poll_seconds": int(getattr(paper, "poll_seconds", 86400) or 86400),
            "hold_gate": True,
            "reconcile_after_fill": True,
            "single_loop_enforced": True,
            "loop_interval_floor_sec": 300,
        },
        "strategy": {
            "name": "ir_mom_24 (best OOS fee5/slip2)",
            "factor": "ir_mom_24",
            "enabled_agents": enabled,
            "agent_prior": sys_cfg.get("agent_prior") or {"momentum": 1.0},
            "rebalance_alpha": float(sys_cfg.get("rebalance_alpha", 0.18) or 0.18),
            "min_rebalance_l1": float(sys_cfg.get("min_rebalance_l1", 0.20) or 0.20),
            "fee_bps": float(CFG.backtest.fee_bps),
            "slippage_bps": float(CFG.backtest.slippage_bps),
            "poll_seconds": int(getattr(paper, "poll_seconds", 86400) or 86400),
            "dynamic_mix": bool(sys_cfg.get("dynamic_mix", False)),
            "enable_rl": bool(sys_cfg.get("enable_rl", False)),
            "enable_quality": bool(sys_cfg.get("enable_quality", False)),
            "enable_mean_reversion": bool(sys_cfg.get("enable_mean_reversion", False)),
            "oos_note": "goal_factor_scan: Sharpe~6.5 ret~10% MDD~2.3% under 5+2bps",
        },
        "risk": {
            "max_gross": risk_cfg.get("max_gross"),
            "max_weight": risk_cfg.get("max_weight"),
            "max_daily_loss_pct": risk_cfg.get("max_daily_loss_pct"),
            "max_net": risk_cfg.get("max_net"),
            "max_gross_notional": risk_cfg.get("max_gross_notional"),
            "max_side_notional": risk_cfg.get("max_side_notional"),
            "max_name_notional": risk_cfg.get("max_name_notional"),
            "corr_compress": risk_cfg.get("corr_compress"),
            "leverage": risk_cfg.get("leverage", 1.0),
        },
        "book": {
            "equity": eq,
            "free_usdt": free,
            "n_positions": len(open_pos),
            "positions": open_pos,
            "source": book_source,
        },
        "loop": {
            "running": bool(loop_meta.get("pid")),
            "meta": loop_meta,
            "default_interval_sec": 86400,
        },
        "last_live": {
            "aligned": last_live.get("aligned"),
            "fill_executed": last_live.get("fill_executed"),
            "gross": last_live.get("gross"),
            "n_pos": len(last_live.get("exchange_positions") or {}),
            "why_no_fill": last_live.get("why_no_fill"),
            "fill_diag": last_live.get("fill_diag"),
        },
        "release": _release_snapshot(),
        "time": time.time(),
    }


def _release_snapshot() -> dict[str, Any]:
    """Compact audit + version for ops strip / research page."""
    from tl_trading import __version__

    out: dict[str, Any] = {
        "package_version": __version__,
        "api_version": "2.0.0",
        "audit": None,
        "audit_job": {
            "running": bool(_AUDIT_JOB.get("running")),
            "started": _AUDIT_JOB.get("started"),
            "finished": _AUDIT_JOB.get("finished"),
            "error": _AUDIT_JOB.get("error"),
        },
    }
    p = ROOT / "logs" / "audit" / "latest.json"
    if not p.exists():
        return out
    try:
        full = json.loads(p.read_text(encoding="utf-8"))
        s = full.get("summary") or {}
        out["audit"] = {
            "version": full.get("version"),
            "generated_at": full.get("generated_at"),
            "mean_sharpe": s.get("mean_sharpe"),
            "std_sharpe": s.get("std_sharpe"),
            "min_return": s.get("min_return"),
            "mean_return": s.get("mean_return"),
            "n_folds": s.get("n_folds"),
            "blend_mean_ic": s.get("blend_mean_ic"),
            "pass_gate": full.get("pass_gate"),
            "all_gates_pass": full.get("all_gates_pass"),
            "path": str(p),
        }
    except Exception as e:
        logger.warning("release snapshot: {}", e)
    return out


@app.get("/api/dashboard")
def dashboard() -> dict:
    d = _dashboard()
    if not d:
        raise HTTPException(404, "dashboard missing — run backtest first")
    return d


@app.get("/api/account")
def account() -> dict:
    """Live demo account + unrealized PnL (polled by desk)."""
    br = PaperBroker(CFG.symbols, dry_run=True)
    try:
        snap = br.fetch_account_pnl()
    except Exception as e:
        logger.warning("account snapshot: {}", e)
        snap = {
            "equity": br.fetch_equity(),
            "free_usdt": 0.0,
            "used_usdt": 0.0,
            "unrealized_pnl": 0.0,
            "long_notional": 0.0,
            "short_notional": 0.0,
            "gross_notional": 0.0,
            "n_positions": 0,
            "positions": [],
            "positions_contracts": br.fetch_positions_contracts(),
            "has_keys": br._has_keys,
            "demo": True,
            "ts": time.time(),
            "error": str(e),
        }

    # Day PnL baseline: first equity of UTC day (persisted)
    day_path = ROOT / "logs" / "demo" / "day_start_equity.json"
    day_key = time.strftime("%Y-%m-%d", time.gmtime())
    day_start = None
    try:
        day_path.parent.mkdir(parents=True, exist_ok=True)
        if day_path.exists():
            meta = json.loads(day_path.read_text(encoding="utf-8"))
            if meta.get("day") == day_key and meta.get("equity"):
                day_start = float(meta["equity"])
        eq = float(snap.get("equity") or 0.0)
        if day_start is None and eq > 0 and abs(eq - 10_000.0) > 1e-6:
            day_start = eq
            day_path.write_text(
                json.dumps({"day": day_key, "equity": day_start, "ts": time.time()}),
                encoding="utf-8",
            )
        elif day_start is None:
            day_start = eq
    except Exception as e:
        logger.debug("day_start equity: {}", e)
        day_start = float(snap.get("equity") or 0.0)

    eq = float(snap.get("equity") or 0.0)
    day_pnl = eq - float(day_start or eq) if day_start else 0.0
    snap["day_start_equity"] = float(day_start or eq)
    snap["day_pnl"] = float(day_pnl)
    snap["day_pnl_pct"] = float(day_pnl / day_start * 100.0) if day_start and day_start > 0 else 0.0
    return snap


@app.get("/api/ohlcv")
def ohlcv(symbol: str = "BTC-USDT-SWAP", limit: int = 200) -> dict:
    limit = max(20, min(int(limit), 1000))
    # normalize
    okx_id = symbol if "SWAP" in symbol else symbol.replace("/", "-").replace(":USDT", "") + "-SWAP"
    if not okx_id.endswith("-USDT-SWAP") and "USDT" in okx_id:
        okx_id = okx_id.replace("USDT", "USDT-SWAP") if "SWAP" not in okx_id else okx_id
    path = raw_path(CFG.raw_dir, okx_id if okx_id.endswith("SWAP") else f"{symbol}-USDT-SWAP", CFG.timeframe)
    # try common forms
    candidates = [
        path,
        raw_path(CFG.raw_dir, symbol, CFG.timeframe),
        raw_path(CFG.raw_dir, f"{symbol}-USDT-SWAP", CFG.timeframe),
    ]
    df = None
    for p in candidates:
        if Path(p).exists():
            df = load_ohlcv(p)
            break
    if df is None or df.empty:
        raise HTTPException(404, f"no ohlcv for {symbol}")
    tail = df.tail(limit)
    bars = []
    for _, r in tail.iterrows():
        bars.append(
            {
                "t": str(r["ts"]),
                "o": float(r["open"]),
                "h": float(r["high"]),
                "l": float(r["low"]),
                "c": float(r["close"]),
                "v": float(r.get("volume", 0.0)),
            }
        )
    return {"symbol": symbol, "bars": bars}


@app.get("/api/history")
def history(limit: int = 100) -> dict:
    # merge in-memory + demo logs
    dem = ROOT / "logs" / "demo"
    rows = list(HISTORY)
    if dem.exists():
        for f in sorted(dem.glob("live_*.json"))[-limit:]:
            try:
                rows.append(json.loads(f.read_text(encoding="utf-8")))
            except Exception:
                pass
    return {"items": rows[-limit:]}


@app.post("/api/order")
def place_order(req: OrderReq) -> dict:
    """Manual single-name order: query book first, only residual on that name.

    Correct logic:
      1) assert demo credentials
      2) clip notional
      3) broker.top_up_symbol → only delta on that coin (never touch others)
    """
    from tl_trading.utils.robust import assert_demo_credentials, clip_order_notional

    creds = okx_credentials()
    try:
        assert_demo_credentials(creds)
    except RuntimeError as e:
        raise HTTPException(403, str(e)) from e
    dry = bool(req.dry_run) and not bool(req.confirm)
    if req.confirm and not dry:
        if str(creds.get("demo", "1")) not in ("1", "true", "True"):
            raise HTTPException(403, "refusing non-demo order")

    signed_notional = float(clip_order_notional(req.notional_usdt, min_n=10.0, max_n=50_000.0))
    if signed_notional <= 0:
        raise HTTPException(400, "notional too small after clip")
    if req.side == "sell":
        signed_notional = -signed_notional

    ccxt_sym = req.symbol
    okx_id = req.symbol
    if "SWAP" in req.symbol and "/" not in req.symbol:
        base = req.symbol.replace("-USDT-SWAP", "")
        ccxt_sym = f"{base}/USDT:USDT"
        okx_id = req.symbol
    # normalize to okx_id if possible
    for s in CFG.symbols:
        if s.okx_id == okx_id or s.ccxt_symbol == ccxt_sym or s.ccxt_symbol == req.symbol:
            okx_id = s.okx_id
            break

    br = PaperBroker(list(CFG.symbols), dry_run=dry)
    try:
        eq = float(br.fetch_equity())
    except Exception:
        eq = 10_000.0

    try:
        result = br.top_up_symbol(
            okx_id,
            signed_notional,
            order_type=getattr(CFG.paper, "order_type", "market") or "market",
            min_notional=float(getattr(CFG.paper, "min_notional_usdt", 10.0) or 10.0),
        )
    except Exception as e:
        logger.exception("top_up_symbol failed: {}", e)
        raise HTTPException(500, f"order failed: {e}") from e

    rec = {
        "ts": time.time(),
        "type": "manual_order",
        "ok": bool(result.get("ok")),
        "status": result.get("status"),
        "message": result.get("message"),
        "request": req.model_dump(),
        "equity": eq,
        "existing_positions": result.get("existing_positions"),
        "mode": result.get("mode"),
        "current_contracts": result.get("current_contracts"),
        "target_contracts": result.get("target_contracts"),
        "target_notional": result.get("target_notional"),
        "residual_notional": result.get("residual_notional"),
        "orders": result.get("orders") or [],
        "dry_run": dry,
        "fill_diag": result.get("fill_diag")
        or {
            "n_orders": len(result.get("orders") or []),
            "n_ok": 0,
            "n_err": 0,
            "n_hold": 0,
            "errors": [],
        },
    }
    HISTORY.append(rec)
    return rec


@app.post("/api/live")
def live_once(req: LiveReq) -> dict:
    """Run multi-agent once; optional feature rebuild + light retrain."""
    import subprocess

    if req.refresh_features:
        subprocess.check_call(
            [sys.executable, str(ROOT / "scripts" / "build_features.py"), "--config", "configs/default.yaml"],
            cwd=str(ROOT),
        )
    if req.retrain:
        # light retrain for adaptivity (non-blocking would be better; sync short train)
        subprocess.Popen(
            [
                sys.executable,
                str(ROOT / "scripts" / "train.py"),
                "--config",
                "configs/train_ppo.yaml",
                "--timesteps",
                str(max(10_000, min(req.timesteps, 200_000))),
            ],
            cwd=str(ROOT),
        )
        logger.info("spawned retrain timesteps={}", req.timesteps)

    # run demo live
    cmd = [sys.executable, str(ROOT / "scripts" / "run_demo_live.py"), "--once"]
    if req.confirm:
        cmd.append("--confirm")
    out = subprocess.check_output(cmd, cwd=str(ROOT), text=True, stderr=subprocess.STDOUT)
    # Extract last complete JSON object from mixed log+json stdout
    data: dict[str, Any] = {"raw": out[-4000:]}
    try:
        # scan for balanced {...} from the end
        end = out.rfind("}")
        if end >= 0:
            depth = 0
            start = None
            for i in range(end, -1, -1):
                ch = out[i]
                if ch == "}":
                    depth += 1
                elif ch == "{":
                    depth -= 1
                    if depth == 0:
                        start = i
                        break
            if start is not None:
                data = json.loads(out[start : end + 1])
    except Exception as e:
        logger.warning("live_once JSON parse: {}", e)
        data = {"raw": out[-4000:], "parse_error": str(e)}
    HISTORY.append({"ts": time.time(), "type": "live_once", "result": data})
    # Human-readable order result for UI banner
    try:
        diag = data.get("fill_diag") or {}
        n_ok = int(diag.get("n_ok") or 0)
        n_err = int(diag.get("n_err") or 0)
        n_orders = int(diag.get("n_orders") or 0)
        why = data.get("why_no_fill") or diag.get("reasons") or []
        dry = bool(data.get("dry_run", not req.confirm))
        aligned = data.get("aligned")
        if diag.get("hold"):
            ok, status = True, "hold"
            message = "HOLD：相对交易所仓位变化不足门槛，本轮未下单"
        elif dry and n_err == 0:
            ok, status = True, "dry_run_ok"
            message = f"DRY-RUN 决策完成：模拟 {n_ok}/{n_orders or n_ok} 腿"
        elif not dry and n_err == 0 and n_ok > 0:
            ok, status = True, "success"
            message = f"下单成功：{n_ok}/{n_orders or n_ok} 腿已提交 Demo"
            if aligned is False:
                message += "（仓位尚未完全对齐，已 reconcile）"
            elif aligned:
                message += " · 已对齐"
        elif not dry and n_ok > 0 and n_err > 0:
            ok, status = False, "partial"
            message = f"部分成功：{n_ok} 成 / {n_err} 败"
        elif not dry and n_err > 0:
            ok, status = False, "failed"
            message = f"下单失败：{n_err} 腿被拒"
        elif n_orders == 0:
            ok, status = True, "no_orders"
            message = "决策完成，无订单（hold 或空仓）"
        else:
            ok, status = bool(data.get("fill_executed")), "unknown"
            message = "决策已执行，请查看明细"
        if why and status in ("failed", "partial", "hold", "no_orders"):
            message += " — " + str(why[0])[:80]
        data = {
            **data,
            "ok": ok,
            "status": status,
            "message": message,
        }
    except Exception as e:
        logger.warning("live result summary: {}", e)
        data = {**data, "ok": False, "status": "error", "message": f"结果解析异常: {e}"}
    return data


@app.get("/api/markers")
def markers(symbol: str = "BTC-USDT-SWAP", limit: int = 50) -> dict:
    """Buy/sell markers from recent live decisions / orders for candle chart."""
    items = []
    dem = ROOT / "logs" / "demo"
    if dem.exists():
        for f in sorted(dem.glob("live_*.json"))[-limit:]:
            try:
                rec = json.loads(f.read_text(encoding="utf-8"))
            except Exception:
                continue
            ts = rec.get("ts") or f.stem.replace("live_", "")
            # orders from fill
            orders = rec.get("orders") or (rec.get("fill") or {}).get("orders") or []
            for o in orders:
                okx = o.get("okx_id") or o.get("symbol") or ""
                if symbol.replace("-USDT-SWAP", "") not in str(okx) and symbol not in str(okx):
                    # also match base
                    base = symbol.replace("-USDT-SWAP", "").replace("/USDT:USDT", "")
                    if base not in str(okx):
                        continue
                side = o.get("side") or "hold"
                if side == "hold":
                    continue
                items.append(
                    {
                        "time": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(float(ts) if str(ts).isdigit() else time.time())),
                        "side": "buy" if side == "buy" else "sell",
                        "text": f"{side} {float(o.get('amount') or o.get('delta_contracts') or 0):.3g}",
                        "price": o.get("price"),
                        "weight": o.get("weight"),
                        "notional": o.get("approx_notional") or o.get("target_notional"),
                    }
                )
    # in-memory history
    for rec in HISTORY[-limit:]:
        for o in rec.get("orders") or []:
            okx = str(o.get("okx_id") or o.get("symbol") or "")
            base = symbol.replace("-USDT-SWAP", "")
            if base not in okx and symbol not in okx:
                continue
            side = o.get("side") or "hold"
            if side == "hold":
                continue
            items.append(
                {
                    "time": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(rec.get("ts") or time.time())),
                    "side": "buy" if side == "buy" else "sell",
                    "text": side,
                    "price": o.get("price"),
                }
            )
    return {"symbol": symbol, "markers": items[-limit:]}


@app.post("/api/loop/start")
def loop_start(
    interval: int = 86400,
    confirm: bool = False,
    retrain_every: int = 0,
    max_iters: int = 0,
) -> dict:
    """Start background decision→order loop (demo). Default cadence: 24h.

    Absolute rules:
      - default interval=86400 (not 60 — 60s rebalance was burning demo with churn)
      - min interval floor 300s (5 min) to prevent accidental machine-gun orders
      - stop any existing loop first (single writer)
    """
    import subprocess

    if str(okx_credentials().get("demo", "1")) not in ("1", "true", "True"):
        raise HTTPException(403, "demo only")
    # stop previous loop if any
    try:
        loop_stop()
    except Exception:
        pass
    # 24h default; never allow sub-5min live order spam
    sec = int(interval) if interval and int(interval) > 0 else 86400
    sec = max(300, sec)
    cmd = [
        sys.executable,
        str(ROOT / "scripts" / "run_demo_live.py"),
        "--loop",
        "--interval",
        str(sec),
    ]
    if confirm:
        cmd.append("--confirm")
    if max_iters > 0:
        cmd.extend(["--max-iters", str(max_iters)])
    logf = open(ROOT / "logs" / "demo_loop.log", "a", encoding="utf-8")
    proc = subprocess.Popen(cmd, cwd=str(ROOT), stdout=logf, stderr=subprocess.STDOUT)
    meta = {
        "pid": proc.pid,
        "interval": sec,
        "confirm": confirm,
        "retrain_every": retrain_every,
        "started": time.time(),
    }
    (ROOT / "logs" / "demo_loop.pid").write_text(json.dumps(meta), encoding="utf-8")
    HISTORY.append({"ts": time.time(), "type": "loop_start", **meta})
    return meta


@app.post("/api/loop/stop")
def loop_stop() -> dict:
    import os
    import signal

    pid_path = ROOT / "logs" / "demo_loop.pid"
    if not pid_path.exists():
        return {"stopped": False, "reason": "no pid file"}
    try:
        meta = json.loads(pid_path.read_text(encoding="utf-8"))
        pid = int(meta.get("pid"))
        os.kill(pid, signal.SIGTERM)
        pid_path.unlink(missing_ok=True)
        HISTORY.append({"ts": time.time(), "type": "loop_stop", "pid": pid})
        return {"stopped": True, "pid": pid}
    except Exception as e:
        return {"stopped": False, "error": str(e)}


@app.get("/api/loop/status")
def loop_status() -> dict:
    pid_path = ROOT / "logs" / "demo_loop.pid"
    if not pid_path.exists():
        return {"running": False}
    try:
        meta = json.loads(pid_path.read_text(encoding="utf-8"))
        return {"running": True, **meta}
    except Exception:
        return {"running": False}


@app.get("/api/journal")
def journal(limit: int = 40) -> dict:
    """Recent decision journal rows (strategy weights + fill status)."""
    from tl_trading.research.journal import DecisionJournal

    path = ROOT / "logs" / "journal" / "decisions.jsonl"
    j = DecisionJournal(path)
    rows = j.tail(max(1, min(int(limit), 200)))
    latest_path = path.with_name("decisions_latest.json")
    latest = {}
    if latest_path.exists():
        try:
            latest = json.loads(latest_path.read_text(encoding="utf-8"))
        except Exception:
            latest = rows[-1] if rows else {}
    return {
        "ok": True,
        "n": len(rows),
        "path": str(path) if path.exists() else None,
        "latest": latest,
        "rows": rows,
    }


@app.get("/api/audit")
def audit_latest() -> dict:
    """Latest multi-window OOS + factor IC release audit (offline research)."""
    p = ROOT / "logs" / "audit" / "latest.json"
    if not p.exists():
        return {
            "ok": False,
            "message": "no audit yet — POST /api/audit/run or python scripts/run_release_audit.py",
            "version": "1.2.0",
            "job": dict(_AUDIT_JOB),
        }
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except Exception as e:
        raise HTTPException(500, f"audit parse failed: {e}") from e
    return {"ok": True, "path": str(p), "job": dict(_AUDIT_JOB), **data}


@app.get("/api/audit/status")
def audit_status() -> dict:
    """Poll background release-audit job."""
    return {"ok": True, **dict(_AUDIT_JOB), "release": _release_snapshot()}


@app.post("/api/audit/run")
def audit_run(folds: int = 4, test_frac: float = 0.08, min_train: int = 800) -> dict:
    """Start offline multi-window audit in a background thread (bind 127.0.0.1 only).

    Safety:
      - no exchange orders
      - single flight (lock)
      - folds clamped to [1, 4]
    """
    import yaml

    n_folds = max(1, min(int(folds or 4), 4))
    tf = float(test_frac or 0.08)
    tf = min(max(tf, 0.04), 0.20)
    mt = max(200, int(min_train or 800))

    with _AUDIT_LOCK:
        if _AUDIT_JOB.get("running"):
            return {
                "ok": False,
                "running": True,
                "message": "audit already running",
                "started": _AUDIT_JOB.get("started"),
            }
        _AUDIT_JOB.update(
            {
                "running": True,
                "started": time.time(),
                "finished": None,
                "error": None,
                "path": None,
                "all_gates_pass": None,
                "summary": None,
                "folds": n_folds,
            }
        )

    def _worker() -> None:
        try:
            from tl_trading.research.audit import build_release_audit

            agents_path = ROOT / "configs" / "agents.yaml"
            agents_raw = yaml.safe_load(agents_path.read_text(encoding="utf-8")) or {}
            report = build_release_audit(
                CFG,
                agents_raw,
                n_folds=n_folds,
                test_frac=tf,
                min_train=mt,
                out_dir=ROOT / "logs" / "audit",
            )
            with _AUDIT_LOCK:
                _AUDIT_JOB.update(
                    {
                        "running": False,
                        "finished": time.time(),
                        "error": None,
                        "path": report.get("path"),
                        "all_gates_pass": report.get("all_gates_pass"),
                        "summary": report.get("summary"),
                    }
                )
            HISTORY.append(
                {
                    "ts": time.time(),
                    "type": "audit_run",
                    "path": report.get("path"),
                    "all_gates_pass": report.get("all_gates_pass"),
                }
            )
        except Exception as e:  # noqa: BLE001
            logger.exception("audit_run failed: {}", e)
            with _AUDIT_LOCK:
                _AUDIT_JOB.update(
                    {
                        "running": False,
                        "finished": time.time(),
                        "error": str(e),
                    }
                )

    threading.Thread(target=_worker, name="tl-audit", daemon=True).start()
    return {
        "ok": True,
        "running": True,
        "message": f"audit started (folds={n_folds}) — poll GET /api/audit/status",
        "started": _AUDIT_JOB.get("started"),
        "folds": n_folds,
    }


@app.post("/api/journal/seed")
def journal_seed() -> dict:
    """Offline one-bar decision → append DecisionJournal (no exchange orders).

    Uses last panel bar, pure-mom system config, offline_execution=True.
    """
    import yaml

    from tl_trading.agents.orchestrator import MultiAgentSystem, SystemConfig
    from tl_trading.research.journal import DecisionJournal

    agents_path = ROOT / "configs" / "agents.yaml"
    try:
        raw = yaml.safe_load(agents_path.read_text(encoding="utf-8")) or {}
    except Exception:
        raw = {}
    sys_raw = raw.get("system") or {}
    risk_raw = dict(raw.get("risk") or {})
    for k in ("max_gross_notional", "max_side_notional", "max_name_notional"):
        risk_raw[k] = 0.0

    try:
        system = SystemConfig(
            enable_momentum=bool(sys_raw.get("enable_momentum", True)),
            enable_mean_reversion=bool(sys_raw.get("enable_mean_reversion", False)),
            enable_funding=bool(sys_raw.get("enable_funding", False)),
            enable_quality=bool(sys_raw.get("enable_quality", False)),
            enable_rl=False,
            enable_regime=bool(sys_raw.get("enable_regime", True)),
            adaptive_meta=bool(sys_raw.get("adaptive_meta", True)),
            agent_prior=sys_raw.get("agent_prior"),
            rebalance_alpha=float(sys_raw.get("rebalance_alpha", 0.18)),
            min_rebalance_l1=float(sys_raw.get("min_rebalance_l1", 0.20)),
            dynamic_mix=bool(sys_raw.get("dynamic_mix", False)),
            rebuild_features=False,
            refresh_data=False,
        )
        mas = MultiAgentSystem(CFG, system=system, dry_run=True, risk_cfg=risk_raw)
        mas.setup(offline_execution=True)
        panel = mas._context.get("panel") or {}
        feats = panel.get("features")
        if feats is None or getattr(feats, "shape", (0,))[0] < 2:
            raise HTTPException(400, "panel missing or too short for journal seed")
        mas.journal_enabled = True
        jpath = ROOT / "logs" / "journal" / "decisions.jsonl"
        mas.journal = DecisionJournal(jpath)
        t = int(feats.shape[0]) - 1
        out = mas.step(t)
        rows = mas.journal.tail(1)
        HISTORY.append({"ts": time.time(), "type": "journal_seed", "t": t})
        return {
            "ok": True,
            "t": t,
            "gross": out.get("decision", {}).get("gross"),
            "net": out.get("decision", {}).get("net"),
            "allowed": out.get("decision", {}).get("allowed"),
            "agent_weights": out.get("agent_weights"),
            "path": str(jpath),
            "latest": rows[-1] if rows else None,
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("journal_seed failed: {}", e)
        raise HTTPException(500, f"journal seed failed: {e}") from e


@app.get("/api/version")
def api_version() -> dict:
    from tl_trading import __version__

    return {
        "ok": True,
        "version": __version__,
        "api": "2.0.0",
        "package": "tl-trading",
        "demo_only": True,
        "release": _release_snapshot(),
    }


def main() -> None:
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8787, log_level="info")


if __name__ == "__main__":
    main()
