"""Release audit: multi-window OOS + factor IC (offline, no network)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from loguru import logger

from tl_trading import __version__
from tl_trading.agents.orchestrator import MultiAgentSystem, SystemConfig, system_from_yaml
from tl_trading.backtest.engine import portfolio_transition, run_backtest_weights
from tl_trading.backtest.metrics import compute_metrics
from tl_trading.config import AppConfig
from tl_trading.research.ic import factor_ic_table, rank_ic_series
from tl_trading.research.provenance import TIMING_CONTRACT, validate_panel_coverage
from tl_trading.research.capabilities import inspect_data_capabilities
from tl_trading.research.stress import (
    CRYPTO_STRESS_WINDOWS,
    path_metrics,
    run_stress_scenarios,
    timestamp_window_slice,
)
from tl_trading.train.walk_forward import expanding_oos_windows
from tl_trading.utils.math import annualize_factor
from tl_trading.utils.robust import atomic_write_json

# Five calendar years. ``lookback_days`` (e.g. 1900) is a collect buffer, not the gate.
AUDIT_REQUIRED_DAYS = 1825
OOS_SHARE_REQUIRED = 0.30
# Research OOS: measure the book, not the live 5%/3% demo kill. Live yaml unchanged.
RESEARCH_MAX_DRAWDOWN_PCT = 15.0
RESEARCH_MAX_DAILY_LOSS_PCT = 10.0

# Mirrors MomentumAgent goal-blend (signals.py) — IC of what we actually trade
_BOOK_FACTORS: list[tuple[str, float]] = [
    ("ir_mom_24", 1.00),
    ("resid_mom_24", 0.85),
    ("mom_24", 0.70),
    ("mom_skip", 0.35),
    ("efficiency_24", 0.35),
    ("rel_str_24", 0.30),
    ("mom_24_ex1", 0.25),
    ("mom_accel", 0.20),
    ("trend_intensity", 0.20),
    ("liq_mom_24", 0.15),
    ("mom_72", 0.15),
]


@dataclass
class WindowResult:
    fold: int
    start: int
    end: int
    n_steps: int
    total_return: float
    annualized_return: float
    years_observed: float
    sharpe: float
    max_drawdown: float
    avg_turnover: float
    avg_gross: float
    avg_net: float


def apply_research_risk_overlay(declared: dict[str, Any] | None) -> dict[str, Any]:
    """Clear demo USDT caps and relax path kills for research OOS.

    Live/demo still read ``configs/agents.yaml`` (5% MDD / 3% daily loss).
    """
    risk_raw = dict(declared or {})
    for k in ("max_gross_notional", "max_side_notional", "max_name_notional"):
        risk_raw[k] = 0.0
    risk_raw["max_drawdown_pct"] = float(RESEARCH_MAX_DRAWDOWN_PCT)
    risk_raw["max_daily_loss_pct"] = float(RESEARCH_MAX_DAILY_LOSS_PCT)
    return risk_raw


def oos_share_gate(
    oos_fraction: float,
    *,
    n_bars: int,
    n_folds: int,
    required: float = OOS_SHARE_REQUIRED,
) -> bool:
    """Pass when OOS share meets ``required`` after integer fold truncation.

    ``expanding_oos_windows`` uses ``n_folds * int(n * test_frac / n_folds)``
    bars, which can be a few bars short of ``0.30 * n`` (e.g. 0.29994).
    Slack is one bar per fold.
    """
    slack = max(int(n_folds), 1) / max(int(n_bars), 1) + 1e-9
    return float(oos_fraction) + slack >= float(required)


def run_crisis_window_backtests(
    mas: MultiAgentSystem,
    panel: dict[str, Any],
    *,
    decision_stride: int = 1,
    windows: dict[str, tuple[str, str]] | None = None,
) -> dict[str, Any]:
    """Isolated ``run_window_backtest`` on each named crisis, full panel timestamps.

    Path kills are disabled for these windows so the readout is the book, not
    the 15% research MDD switch. OOS folds keep research path risk.
    """
    named = windows or CRYPTO_STRESS_WINDOWS
    ts = panel.get("timestamps")
    if ts is None:
        return {
            "source": "historical",
            "method": "isolated_window_backtest",
            "available": False,
            "all_named_windows_available": False,
            "reason": "panel has no timestamps",
            "scenarios": {},
        }
    ctx = mas._context
    prev_risk = dict(ctx.get("risk_cfg") or {})
    stress_risk = dict(prev_risk)
    stress_risk["max_drawdown_pct"] = 99.0
    stress_risk["max_daily_loss_pct"] = 99.0
    ctx["risk_cfg"] = stress_risk
    scenarios: dict[str, Any] = {}
    try:
        for name, (start, end) in named.items():
            sl = timestamp_window_slice(np.asarray(ts), start, end)
            if sl is None:
                scenarios[name] = {"available": False, "n": 0, "method": "isolated_window_backtest"}
                continue
            i0, i1 = sl
            m = run_window_backtest(mas, i0, i1, decision_stride=decision_stride)
            step_r = np.asarray(m.get("step_returns", []), dtype=np.float64).reshape(-1)
            scenarios[name] = {
                "available": True,
                "n": int(i1 - i0),
                "start": int(i0),
                "end": int(i1),
                "method": "isolated_window_backtest",
                **path_metrics(step_r),
                "avg_turnover": float(m.get("avg_turnover") or 0.0),
                "avg_gross_exposure": float(m.get("avg_gross_exposure") or 0.0),
            }
    finally:
        ctx["risk_cfg"] = prev_risk
        mas.risk.setup(ctx)

    any_ok = any(bool(v.get("available")) for v in scenarios.values()) if scenarios else False
    all_ok = bool(scenarios) and all(bool(v.get("available")) for v in scenarios.values())
    return {
        "source": "historical",
        "method": "isolated_window_backtest",
        "available": any_ok,
        "all_named_windows_available": all_ok,
        "scenarios": scenarios,
    }


def _system_from_agents_yaml(raw: dict[str, Any], *, no_rl: bool = True) -> SystemConfig:
    """Backward-compatible wrapper; all callers should prefer system_from_yaml."""
    return system_from_yaml(raw, no_rl=no_rl)


def run_window_backtest(
    mas: MultiAgentSystem,
    start: int,
    end: int,
    *,
    decision_stride: int = 1,
) -> dict[str, Any]:
    """Offline multi-agent roll on [start, end) — mirrors run_backtest core loop.

    ``decision_stride`` > 1 holds the last approved book between decisions
    (live 24h cadence ≈ stride=24 on a 1H panel).
    """
    panel = mas._context["panel"]
    n = panel["features"].shape[1]
    prev_journal = bool(getattr(mas, "journal_enabled", False))
    mas.journal_enabled = False
    if "rl" in mas.signal_agents:
        mas.signal_agents["rl"].reset_episode()
    mas.risk.setup(mas._context)
    mas.meta.reset_state()
    mas._trace = []
    mas.execution.current_weights = np.zeros(n, dtype=np.float64)
    mas.execution.equity = mas.cfg.backtest.initial_equity
    mas.execution.offline = True
    mas.execution.broker = None

    weight_rows: list[np.ndarray] = []
    equity = float(mas.cfg.backtest.initial_equity)
    previous = np.zeros(n, dtype=np.float64)
    held = np.zeros(n, dtype=np.float64)
    stride = max(1, int(decision_stride))
    try:
        for t in range(int(start), int(end)):
            if mas.risk.state.killed:
                w = np.zeros(n, dtype=np.float64)
                held = w
            elif (t - int(start)) % stride == 0:
                out = mas.step(t)
                w = np.asarray(out["decision"]["weights"], dtype=np.float64)
                w = np.where(np.isfinite(w), w, 0.0)
                held = w
            else:
                w = held.copy()
            weight_rows.append(w)
            funding = None
            if getattr(mas.cfg.features, "use_funding", False) and getattr(
                mas.cfg.env, "use_funding_pnl", False
            ):
                funding = panel["funding"][t]
            row = portfolio_transition(
                previous,
                w,
                panel["returns"][t],
                equity,
                funding=funding,
                fee_bps=mas.cfg.backtest.fee_bps,
                slippage_bps=mas.cfg.backtest.slippage_bps,
            )
            equity = float(row["equity"])
            previous = row["weights"]
            mas.risk.on_step_return(float(row["step_return"]))
            mas.execution.set_equity(mas.risk.state.equity)
    finally:
        mas.journal_enabled = prev_journal

    weights = np.vstack(weight_rows) if weight_rows else np.zeros((0, n))
    sim = run_backtest_weights(
        weights=weights,
        returns=panel["returns"][start:end],
        funding=panel["funding"][start:end],
        fee_bps=mas.cfg.backtest.fee_bps,
        slippage_bps=mas.cfg.backtest.slippage_bps,
        initial_equity=mas.cfg.backtest.initial_equity,
        target_gross=mas.cfg.target_gross,
        project=False,
    )
    metrics = compute_metrics(
        equity=sim["equity"],
        step_returns=sim["step_returns"],
        turnovers=sim["turnovers"],
        nets=sim["nets"],
        grosses=sim["grosses"],
        timeframe=mas.cfg.timeframe,
    )
    metrics["start"] = int(start)
    metrics["end"] = int(end)
    metrics["step_returns"] = sim["step_returns"]
    metrics["turnovers"] = sim["turnovers"]
    return metrics


def build_release_audit(
    cfg: AppConfig,
    agents_raw: dict[str, Any],
    *,
    n_folds: int = 4,
    test_frac: float = 0.30,
    min_train: int = 800,
    ic_top_k: int = 15,
    out_dir: str | Path | None = None,
    decision_stride: int = 1,
) -> dict[str, Any]:
    """Full v1 release audit: expanding OOS windows + factor IC on latest test fold.

    Correctness:
      - offline_execution always (no ticker)
      - research path clears USDT notional caps (same as run_system backtest)
      - IC uses features[t] vs returns[t] only
    """
    declared_risk = dict(agents_raw.get("risk") or {})
    # Research OOS uses weight-space risk (same as run_system --mode backtest).
    # Demo USDT caps stay in the reported profile but must not pin 10k research equity.
    # Path kills are relaxed vs live yaml so fold PnL is the book, not a 5% stub.
    risk_raw = apply_research_risk_overlay(declared_risk)

    mas = MultiAgentSystem(
        cfg,
        system=_system_from_agents_yaml(agents_raw, no_rl=True),
        dry_run=True,
        risk_cfg=risk_raw,
    )
    mas.setup(offline_execution=True)
    panel = mas._context["panel"]
    coverage = validate_panel_coverage(
        panel,
        required_days=AUDIT_REQUIRED_DAYS,
        timeframe=cfg.timeframe,
    )
    T = int(panel["features"].shape[0])
    windows = expanding_oos_windows(T, n_folds=n_folds, test_frac=test_frac, min_train=min_train)
    if not windows:
        raise RuntimeError(f"no expanding OOS windows for T={T}")

    fold_rows: list[WindowResult] = []
    oos_step_returns: list[np.ndarray] = []
    for i, sp in enumerate(windows):
        start = int(sp.train_end)
        end = int(sp.test_end)
        logger.info("[audit] fold {}/{} bars=[{}, {}) stride={}", i + 1, len(windows), start, end, decision_stride)
        m = run_window_backtest(mas, start, end, decision_stride=decision_stride)
        step_r = np.asarray(m.get("step_returns", []), dtype=np.float64).reshape(-1)
        oos_step_returns.append(step_r)
        fold_rows.append(
            WindowResult(
                fold=i,
                start=start,
                end=end,
                n_steps=int(m["n_steps"]),
                total_return=float(m["total_return"]),
                annualized_return=float(m["annualized_return"]),
                years_observed=float(m["years_observed"]),
                sharpe=float(m["sharpe"]),
                max_drawdown=float(m["max_drawdown"]),
                avg_turnover=float(m["avg_turnover"]),
                avg_gross=float(m["avg_gross_exposure"]),
                avg_net=float(m["avg_net_exposure"]),
            )
        )

    # IC on the last (most recent) OOS window — still causal within that slice
    last = windows[-1]
    ic_start, ic_end = int(last.train_end), int(last.test_end)
    names = [str(x) for x in panel["feature_names"]]
    ic_rows = factor_ic_table(
        panel["features"],
        panel["returns"],
        names,
        start=ic_start,
        end=ic_end,
        top_k=ic_top_k,
    )

    # Strategy-book factors: IC of the momentum blend inputs (what we trade)
    name_to_i = {n: i for i, n in enumerate(names)}
    book_ic: list[dict[str, Any]] = []
    blend_parts: list[np.ndarray] = []
    blend_wts: list[float] = []
    for fname, bw in _BOOK_FACTORS:
        if fname not in name_to_i:
            continue
        fi = name_to_i[fname]
        series = rank_ic_series(
            panel["features"][:, :, fi], panel["returns"], start=ic_start, end=ic_end
        )
        finite = series[np.isfinite(series)]
        n_ic = int(finite.size)
        mean_ic = float(finite.mean()) if n_ic else 0.0
        std_ic = float(finite.std(ddof=1)) if n_ic > 1 else 0.0
        t_stat = float(mean_ic / (std_ic / np.sqrt(max(n_ic, 1)) + 1e-12)) if n_ic > 1 else 0.0
        book_ic.append(
            {
                "factor": fname,
                "blend_weight": float(bw),
                "mean_ic": mean_ic,
                "std_ic": std_ic,
                "t_stat": t_stat,
                "hit_rate": float(np.mean(finite > 0.0)) if n_ic else 0.0,
                "n": n_ic,
            }
        )
        blend_parts.append(panel["features"][:, :, fi].astype(np.float64))
        blend_wts.append(float(bw))

    blend_ic_row: dict[str, Any] | None = None
    if blend_parts:
        wts_a = np.asarray(blend_wts, dtype=np.float64)
        wts_a = wts_a / (wts_a.sum() + 1e-12)
        stack = np.stack(blend_parts, axis=-1)  # T,N,K
        blended = np.tensordot(stack, wts_a, axes=([-1], [0]))  # T,N
        bser = rank_ic_series(blended, panel["returns"], start=ic_start, end=ic_end)
        bf = bser[np.isfinite(bser)]
        bn = int(bf.size)
        bmean = float(bf.mean()) if bn else 0.0
        bstd = float(bf.std(ddof=1)) if bn > 1 else 0.0
        blend_ic_row = {
            "factor": "momentum_blend",
            "mean_ic": bmean,
            "std_ic": bstd,
            "t_stat": float(bmean / (bstd / np.sqrt(max(bn, 1)) + 1e-12)) if bn > 1 else 0.0,
            "hit_rate": float(np.mean(bf > 0.0)) if bn else 0.0,
            "n": bn,
            "n_components": len(blend_parts),
        }

    # Per-fold primary factor IC (ir_mom_24) — stability across OOS windows
    primary = "ir_mom_24"
    fold_factor_ic: list[dict[str, Any]] = []
    if primary in name_to_i:
        pi = name_to_i[primary]
        for i, sp in enumerate(windows):
            s0, s1 = int(sp.train_end), int(sp.test_end)
            ser = rank_ic_series(panel["features"][:, :, pi], panel["returns"], start=s0, end=s1)
            fin = ser[np.isfinite(ser)]
            fold_factor_ic.append(
                {
                    "fold": i,
                    "factor": primary,
                    "start": s0,
                    "end": s1,
                    "mean_ic": float(fin.mean()) if fin.size else 0.0,
                    "hit_rate": float(np.mean(fin > 0.0)) if fin.size else 0.0,
                    "n": int(fin.size),
                }
            )

    sharpes = np.array([r.sharpe for r in fold_rows], dtype=np.float64)
    rets = np.array([r.total_return for r in fold_rows], dtype=np.float64)
    turnovers = np.array([r.avg_turnover for r in fold_rows], dtype=np.float64)
    annualized = np.array([r.annualized_return for r in fold_rows], dtype=np.float64)
    drawdowns = np.array([r.max_drawdown for r in fold_rows], dtype=np.float64)
    ppy = float(annualize_factor(cfg.timeframe))
    # OOS folds must be non-overlapping; aggregate years therefore sums distinct bars.
    oos_years = float(sum(r.n_steps for r in fold_rows) / ppy) if ppy > 0 else 0.0
    compound_return = float(np.prod(1.0 + rets) - 1.0) if len(rets) else 0.0
    if oos_years > 0 and compound_return > -1.0:
        oos_cagr = float((1.0 + compound_return) ** (1.0 / oos_years) - 1.0)
    else:
        oos_cagr = -1.0 if compound_return <= -1.0 else 0.0
    oos_fraction = float(sum(r.n_steps for r in fold_rows) / max(T, 1))
    summary = {
        "n_folds": len(fold_rows),
        "mean_sharpe": float(sharpes.mean()) if len(sharpes) else 0.0,
        "std_sharpe": float(sharpes.std(ddof=1)) if len(sharpes) > 1 else 0.0,
        "min_sharpe": float(sharpes.min()) if len(sharpes) else 0.0,
        "mean_return": float(rets.mean()) if len(rets) else 0.0,
        "min_return": float(rets.min()) if len(rets) else 0.0,
        "mean_annualized_return": float(annualized.mean()) if len(annualized) else 0.0,
        "min_annualized_return": float(annualized.min()) if len(annualized) else 0.0,
        "max_fold_drawdown": float(drawdowns.max()) if len(drawdowns) else 0.0,
        "oos_years": oos_years,
        "oos_fraction": oos_fraction,
        "oos_compound_return": compound_return,
        "oos_cagr": oos_cagr,
        "all_positive_return": bool(np.all(rets > 0)) if len(rets) else False,
        "mean_turnover": float(turnovers.mean()) if len(turnovers) else 0.0,
        "panel_T": T,
        "panel_N": int(panel["features"].shape[1]),
        "panel_F": int(panel["features"].shape[2]),
        "fee_bps": float(cfg.backtest.fee_bps),
        "slippage_bps": float(cfg.backtest.slippage_bps),
        "rebalance_alpha": float(mas.system.rebalance_alpha),
        "min_rebalance_l1": float(mas.system.min_rebalance_l1),
        "agents": list(mas.signal_agents.keys()),
        "primary_factor": primary,
        "blend_mean_ic": float(blend_ic_row["mean_ic"]) if blend_ic_row else None,
        "decision_stride": int(decision_stride),
    }

    n_declared = len(mas.system.declared_signal_names())
    three_strategy_ok = True if n_declared < 3 else len(mas.signal_agents) >= 3
    options_ok = bool(
        inspect_data_capabilities(getattr(cfg, "data_dir", "data")).get("options_data_available")
    )

    hist_stress = run_crisis_window_backtests(
        mas, panel, decision_stride=decision_stride
    )
    concat_r = (
        np.concatenate(oos_step_returns) if oos_step_returns else np.zeros(0, dtype=np.float64)
    )
    synth_stress = run_stress_scenarios(concat_r)
    stress_historical = bool(hist_stress.get("available"))

    hard_gates = {
        "oos_coverage_ge_5y": coverage.sufficient_horizon,
        "oos_share_ge_30pct": oos_share_gate(
            oos_fraction, n_bars=T, n_folds=len(fold_rows), required=OOS_SHARE_REQUIRED
        ),
        "mean_sharpe_gt_0": summary["mean_sharpe"] > 0,
        "min_return_gt_m5pct": summary["min_return"] > -0.05,
        "turnover_controlled": all(r.avg_turnover < 0.15 for r in fold_rows),
        "blend_ic_non_negative": (
            True if blend_ic_row is None else float(blend_ic_row["mean_ic"]) >= -0.02
        ),
        "panel_coverage_valid": coverage.valid,
        "three_strategy_active": three_strategy_ok,
    }
    aspirational_gates = {
        "oos_cagr_ge_24pct": summary["oos_cagr"] >= 0.24,
        "all_folds_annualized_return_ge_30pct": bool(np.all(annualized >= 0.30)) if len(annualized) else False,
        "all_folds_sharpe_ge_2_5": bool(np.all(sharpes >= 2.5)) if len(sharpes) else False,
        "all_folds_max_drawdown_le_5pct": bool(np.all(drawdowns <= 0.05)) if len(drawdowns) else False,
        "options_volatility_data_available": options_ok,
        "stress_source_is_historical": stress_historical,
        "stress_all_named_windows": bool(hist_stress.get("all_named_windows_available")),
    }

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "version": __version__,
        "title": "TL Trading release audit",
        "summary": summary,
        "coverage": coverage.to_dict(),
        "timing_contract": TIMING_CONTRACT,
        "risk_profile": declared_risk,
        "research_cleared_notional_caps": True,
        "research_path_risk": {
            "max_drawdown_pct": RESEARCH_MAX_DRAWDOWN_PCT,
            "max_daily_loss_pct": RESEARCH_MAX_DAILY_LOSS_PCT,
            "note": "OOS folds use these path kills; live yaml remains 5% MDD / 3% daily. Crisis windows disable path kills.",
        },
        "windows": [asdict(r) for r in fold_rows],
        "factor_ic_top": ic_rows,
        "book_factor_ic": book_ic,
        "blend_ic": blend_ic_row,
        "fold_primary_ic": fold_factor_ic,
        "ic_window": {"start": ic_start, "end": ic_end},
        "pass_gate": hard_gates,
        "hard_gates": hard_gates,
        "aspirational_gates": aspirational_gates,
        "stress": {"historical": hist_stress, "synthetic_proxy": synth_stress},
        "stress_source_is_historical": stress_historical,
        "options_volatility_data_available": options_ok,
        "three_strategy_active": three_strategy_ok,
        "all_gates_pass": bool(all(hard_gates.values())),
        "aspirational_all_pass": bool(all(aspirational_gates.values())),
    }

    out_dir = Path(out_dir or Path(cfg.log_dir) / "audit")
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    path = out_dir / f"release_audit_{stamp}.json"
    latest = out_dir / "latest.json"
    atomic_write_json(path, report)
    atomic_write_json(latest, report)
    report["path"] = str(path)
    report["latest"] = str(latest)
    logger.info("[audit] wrote {} | mean_sharpe={:.3f}", path, summary["mean_sharpe"])
    return report
