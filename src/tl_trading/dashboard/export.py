"""Export dashboard JSON payload for the frontend (algorithm-native fields)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np


# Validated dataviz categorical (light): blue, orange, aqua, violet
AGENT_COLORS = {
    "momentum": "#2a78d6",
    "mean_reversion": "#eb6834",
    "quality": "#1baf7a",
    "rl": "#4a3aa7",
    "funding": "#eda100",
}

AGENT_LABELS_ZH = {
    "momentum": "动量",
    "mean_reversion": "均值回归",
    "quality": "质量因子",
    "rl": "强化学习",
    "funding": "资金费率",
}

REGIME_LABELS_ZH = {
    "trend": "趋势",
    "chop": "震荡",
    "stress": "压力",
    "n/a": "未知",
}


def _ts_list(panel: dict, start: int, end: int) -> list[str]:
    ts = panel.get("timestamps")
    if ts is None:
        return [str(i) for i in range(start, end)]
    out = []
    for i in range(start, end):
        v = ts[i]
        try:
            out.append(np.datetime_as_string(np.datetime64(v), unit="m"))
        except Exception:
            out.append(str(v))
    return out


def _symbol_short(sym: str) -> str:
    return (
        str(sym)
        .replace("-USDT-SWAP", "")
        .replace("/USDT:USDT", "")
        .replace("-USDT", "")
    )


def export_dashboard_payload(
    *,
    panel: dict,
    metrics: dict[str, Any],
    equity: np.ndarray,
    step_returns: np.ndarray,
    turnovers: np.ndarray,
    nets: np.ndarray,
    grosses: np.ndarray,
    weights: np.ndarray,
    step_logs: list[dict[str, Any]],
    symbols: list[str],
    start: int,
    end: int,
    out_dir: str | Path,
    initial_equity: float = 10_000.0,
    per_symbol: list[dict] | None = None,
    trade_history: list[dict] | None = None,
) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    times = _ts_list(panel, start, end)
    eq = np.asarray(equity, dtype=float).tolist()
    eq_times = times[:1] + times if times else [str(i) for i in range(len(eq))]
    if len(eq_times) > len(eq):
        eq_times = eq_times[: len(eq)]
    elif len(eq_times) < len(eq):
        eq_times = eq_times + [str(i) for i in range(len(eq_times), len(eq))]

    agent_keys = sorted({k for s in step_logs for k in s.get("agent_weights", {})})
    agent_series = {
        k: [float(s.get("agent_weights", {}).get(k, 0.0)) for s in step_logs] for k in agent_keys
    }

    attr_keys = sorted({k for s in step_logs for k in s.get("attribution", {})})
    attr_cum: dict[str, list[float]] = {k: [] for k in attr_keys}
    run: dict[str, float] = {k: 0.0 for k in attr_keys}
    for s in step_logs:
        for k in attr_keys:
            run[k] += float(s.get("attribution", {}).get(k, 0.0))
            attr_cum[k].append(run[k])

    last_w = weights[-1].tolist() if len(weights) else [0.0] * len(symbols)
    prev_w = weights[-2].tolist() if len(weights) > 1 else [0.0] * len(symbols)
    regimes = [s.get("regime", "n/a") for s in step_logs]
    last_regime = regimes[-1] if regimes else "n/a"
    last_aw = step_logs[-1].get("agent_weights", {}) if step_logs else {}
    last_attr = step_logs[-1].get("attribution", {}) if step_logs else {}
    last_allowed = bool(step_logs[-1].get("allowed", True)) if step_logs else True
    last_gross = float(step_logs[-1].get("gross", 0.0)) if step_logs else 0.0
    last_net = float(step_logs[-1].get("net", 0.0)) if step_logs else 0.0

    # Concrete operations: target rebalance tickets (latest bar)
    equity_now = float(eq[-1]) if eq else float(initial_equity)
    operations = []
    for i, sym in enumerate(symbols):
        tw = float(last_w[i]) if i < len(last_w) else 0.0
        pw = float(prev_w[i]) if i < len(prev_w) else 0.0
        delta = tw - pw
        notional = tw * equity_now
        delta_notional = delta * equity_now
        if abs(tw) < 1e-8 and abs(delta) < 1e-8:
            action = "观望"
        elif abs(delta) < 1e-8:
            action = "持有"
        elif delta > 0:
            action = "加多" if tw >= 0 else "减空"
        else:
            action = "加空" if tw <= 0 else "减多"
        operations.append(
            {
                "symbol": sym,
                "symbol_short": _symbol_short(sym),
                "side": "多头" if tw >= 0 else "空头",
                "action": action,
                "weight": tw,
                "prev_weight": pw,
                "delta_weight": delta,
                "notional_usdt": notional,
                "delta_notional_usdt": delta_notional,
                "rank": i + 1,
            }
        )
    # sort by |weight| desc for readability
    operations_sorted = sorted(operations, key=lambda x: abs(x["weight"]), reverse=True)

    # Step-by-step action log (last 12 bars) — concrete ops narrative
    action_log = []
    for s in step_logs[-12:]:
        t_idx = int(s.get("t", 0))
        rel = t_idx - start
        ts = times[rel] if 0 <= rel < len(times) else str(t_idx)
        action_log.append(
            {
                "time": ts,
                "regime": REGIME_LABELS_ZH.get(str(s.get("regime")), str(s.get("regime"))),
                "regime_key": s.get("regime"),
                "gross": float(s.get("gross", 0.0)),
                "net": float(s.get("net", 0.0)),
                "allowed": bool(s.get("allowed", True)),
                "agent_weights": {
                    AGENT_LABELS_ZH.get(k, k): float(v)
                    for k, v in (s.get("agent_weights") or {}).items()
                },
                "attribution": {
                    AGENT_LABELS_ZH.get(k, k): float(v)
                    for k, v in (s.get("attribution") or {}).items()
                },
                "status": "已放行" if s.get("allowed", True) else "风控拦截",
            }
        )

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "locale": "zh-CN",
        "title": "TL Desk · ir_mom_24 截面中性",
        "subtitle": "纯动量 · fee5/slip2 · α0.18 × gate0.20 · Live 24h · OKX Demo",
        "palette": {
            "agents": AGENT_COLORS,
            "series": ["#2a78d6", "#eb6834", "#1baf7a", "#4a3aa7"],
            "diverging": {"neg": "#e34948", "mid": "#f0efec", "pos": "#2a78d6"},
            "status": {"good": "#1baf7a", "warning": "#eda100", "critical": "#e34948"},
        },
        "labels": {
            "agents": AGENT_LABELS_ZH,
            "regimes": REGIME_LABELS_ZH,
        },
        "symbols": list(symbols),
        "metrics": metrics,
        "equity": {"t": eq_times, "v": eq},
        "step": {
            "t": times,
            "returns": np.asarray(step_returns, dtype=float).tolist(),
            "turnover": np.asarray(turnovers, dtype=float).tolist(),
            "net": np.asarray(nets, dtype=float).tolist(),
            "gross": np.asarray(grosses, dtype=float).tolist(),
            "regimes": regimes,
        },
        "agent_weights": {"t": times, "series": agent_series},
        "attribution_cum": {"t": times, "series": attr_cum},
        "latest_weights": {
            "symbols": list(symbols),
            "weights": last_w,
        },
        "avg_agent_weights": metrics.get("avg_agent_weights", {}),
        # Concrete operations for the UI
        "operations": {
            "as_of": times[-1] if times else None,
            "equity_usdt": equity_now,
            "regime": last_regime,
            "regime_zh": REGIME_LABELS_ZH.get(str(last_regime), str(last_regime)),
            "allowed": last_allowed,
            "gross": last_gross,
            "net": last_net,
            "agent_weights": last_aw,
            "attribution": last_attr,
            "tickets": operations_sorted,
            "summary": {
                "n_long": sum(1 for o in operations if o["weight"] > 1e-8),
                "n_short": sum(1 for o in operations if o["weight"] < -1e-8),
                "n_rebalance": sum(1 for o in operations if abs(o["delta_weight"]) > 1e-6),
                "long_notional": sum(o["notional_usdt"] for o in operations if o["weight"] > 0),
                "short_notional": sum(o["notional_usdt"] for o in operations if o["weight"] < 0),
            },
        },
        "action_log": action_log,
        "algorithm": {
            "neutralization": "美元中性：权重去均值后 L1 归一到目标总敞口",
            "meta": "先验 × 置信度 ×（可选）收益动态配权 × 多样性 × EMA平滑/门槛调仓",
            "regime": "趋势 / 震荡 / 压力 三态调节 Agent 先验",
            "rl": "默认关闭；RecurrentPPO 需在当前 F 面板重训后再开",
            "cost_control": "fee 5 + slip 2 bps · rebalance_alpha=0.18 · min_rebalance_l1=0.20",
            "live_safety": "OKX_DEMO only · 真实权益 sizing · 交易所持仓 hold-gate · 下单后 reconcile",
            "best_book": "ir_mom_24 单因子（goal scan OOS 最优）",
            "agents": list(agent_keys),
            "pipeline": [
                "1. 特征截面标准化 + 多周期动量/IR 动量",
                "2. 币间联系（PCA / 共跳 / 相关图）— 风控簇压缩",
                "3. 信号（默认动量 ir_mom_24）",
                "4. Regime 状态机调节先验",
                "5. Meta EMA 平滑 + L1 门槛",
                "6. 名义预算 + 日亏熔断 + 簇压缩",
                "7. 交易所持仓对齐 → 下单 → 再查仓 reconcile",
            ],
        },
        "institutional": {
            "profile": "research_demo",
            "disclaimer": "研究/模拟用途。仅 Demo。不保证盈利。非投资建议。",
            "cost_model": {"fee_bps": 5.0, "slippage_bps": 2.0},
            "rebalance": {"alpha": 0.18, "gate_l1": 0.20, "default_cadence_sec": 86400},
            "data_layers": [
                "OHLCV panel",
                "cross-sectional factors",
                "agent weights / attribution",
                "per-symbol PnL",
                "trade history",
                "live exchange positions",
                "fill diagnostics + reconcile",
            ],
        },
    }

    # Profitability verdict for UI banner
    tr = float(metrics.get("total_return", 0.0) or 0.0)
    sh = float(metrics.get("sharpe", 0.0) or 0.0)
    to = float(metrics.get("avg_turnover", 0.0) or 0.0)
    if tr > 0 and sh > 0:
        verdict = "盈利（研究 OOS）"
        verdict_detail = (
            f"样本外约 {metrics.get('n_steps', len(step_logs))} 根 1H："
            f"收益 {tr * 100:.2f}% · 夏普 {sh:.2f} · 换手 {to:.3f}。"
            "含 5+2bps 成本模型；非实盘保证。"
        )
        verdict_level = "good"
    elif tr > -0.02:
        verdict = "接近打平"
        verdict_detail = f"收益 {tr * 100:.2f}% · 夏普 {sh:.2f}。边缘/噪声区间。"
        verdict_level = "warn"
    else:
        verdict = "亏损（研究 OOS）"
        verdict_detail = (
            f"收益 {tr * 100:.2f}% · 夏普 {sh:.2f}。"
            "常见原因：换手过高或因子失效；优先查成本控制参数。"
        )
        verdict_level = "bad"
    payload["profitability"] = {
        "verdict": verdict,
        "level": verdict_level,
        "detail": verdict_detail,
        "total_return": tr,
        "sharpe": sh,
        "max_drawdown": float(metrics.get("max_drawdown", 0.0) or 0.0),
        "avg_turnover": to,
        "n_steps": int(metrics.get("n_steps", len(step_logs)) or 0),
        "diagnosis": "零成本截面动量/残差动量常有 alpha；每小时全调仓会被 5+2bps 吃光。"
        "EMA 平滑 + L1 门槛调仓后，研究 OOS 可由负转正。",
    }

    # Research artifacts if present
    for key, fname in (("baselines", "baselines.json"), ("cost_grid", "cost_grid.json")):
        for cand in [Path("logs") / fname, Path(out_dir).resolve().parents[1] / "logs" / fname]:
            if cand.exists():
                try:
                    research = json.loads(cand.read_text(encoding="utf-8"))
                    if key == "baselines":
                        ranked = research.get("ranked") or []
                        payload["research_baselines"] = ranked[:8]
                    else:
                        payload["research_cost_grid_best"] = research.get("best_fee5_slip2")
                except Exception:
                    pass
                break

    # attach correlation heatmap if factors meta is present
    payload["corr_matrix"] = {}
    for cand in [
        Path("data/features/panel_1H_factors.json"),
        Path(out_dir).resolve().parents[1] / "data" / "features" / "panel_1H_factors.json",
    ]:
        if cand.exists():
            try:
                meta = json.loads(cand.read_text(encoding="utf-8"))
                payload["corr_matrix"] = meta.get("corr_snapshot", {}) or {}
                payload["feature_names"] = meta.get("feature_names") or []
                payload["panel_meta"] = {
                    "T": meta.get("T"),
                    "F": meta.get("F"),
                    "N": len(meta.get("symbols") or symbols),
                }
            except Exception:
                payload["corr_matrix"] = {}
            break

    # Per-symbol contribution / win-rate / payoff + trade history
    payload["per_symbol"] = list(per_symbol or [])
    payload["trade_history"] = list(trade_history or [])
    payload["pages"] = ["overview", "performance", "positions", "symbols", "research", "live"]

    # Lightweight equity "kline" proxy for UI (full OHLCV via desk API)
    try:
        rets = np.asarray(step_returns, dtype=float)
        eq_arr = np.asarray(equity, dtype=float)
        closes = eq_arr[1:] if len(eq_arr) > 1 else eq_arr
        if len(closes) == 0:
            closes = np.array([initial_equity], dtype=float)
        # synthetic OHLC around equity path for charting
        kline = []
        for i, c in enumerate(closes):
            prev = float(closes[i - 1]) if i > 0 else float(c)
            o, cl = prev, float(c)
            hi = max(o, cl) * (1.0 + abs(float(rets[i])) * 0.5 if i < len(rets) else 1.0)
            lo = min(o, cl) * (1.0 - abs(float(rets[i])) * 0.5 if i < len(rets) else 1.0)
            kline.append(
                {
                    "t": times[i] if i < len(times) else str(i),
                    "o": o,
                    "h": hi,
                    "l": lo,
                    "c": cl,
                }
            )
        payload["equity_kline"] = kline[-240:]  # last 240 bars for chart
    except Exception:
        payload["equity_kline"] = []

    # v2.0: embed multi-window OOS audit if present (Desk research + overview)
    try:
        from tl_trading import __version__ as _pkg_ver
        from tl_trading.research.release import load_audit_snapshot

        payload["package_version"] = _pkg_ver
        log_root = Path(out_dir).resolve().parent  # .../logs
        audit_snap = load_audit_snapshot(log_root)
        if audit_snap is None:
            audit_snap = load_audit_snapshot(Path("logs"))
        if audit_snap is not None:
            payload["release_audit"] = audit_snap
            payload["release"] = {
                "package_version": _pkg_ver,
                "major": 2,
                "audit_gates_pass": audit_snap.get("all_gates_pass"),
                "audit_mean_sharpe": (audit_snap.get("summary") or {}).get("mean_sharpe"),
            }
    except Exception:
        pass

    from tl_trading.utils.robust import atomic_write_json

    path = out_dir / "latest.json"
    atomic_write_json(path, payload)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    path2 = out_dir / f"dashboard_{stamp}.json"
    atomic_write_json(path2, payload)
    return path
