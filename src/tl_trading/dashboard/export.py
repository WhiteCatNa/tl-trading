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
        "title": "多 Agent 市场中性交易台",
        "subtitle": "OKX USDT 永续 · 横截面多空 · Meta 混合 · 状态机 · LSTM-PPO",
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
            "meta": "先验 × 置信度 × EWMA 表现 × 相关性多样性惩罚",
            "regime": "趋势 / 震荡 / 压力 三态调节 Agent 先验",
            "rl": "RecurrentPPO + 共享截面注意力编码器",
            "agents": list(agent_keys),
            "pipeline": [
                "1. 特征截面标准化",
                "2. 币间联系（PCA / 共跳 / 相关图 / 量能同步）",
                "3. 多路信号并行（动量/回归/质量/RL）",
                "4. 状态机调节先验",
                "5. Meta 多样性混合",
                "6. 相关簇压缩 + 风控闸门",
                "7. 生成调仓指令",
            ],
        },
    }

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
            except Exception:
                payload["corr_matrix"] = {}
            break


    path = out_dir / "latest.json"
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    path2 = out_dir / f"dashboard_{stamp}.json"
    with path2.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False)
    return path
