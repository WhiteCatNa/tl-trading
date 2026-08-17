"""Phase-0 hardening: shared SystemConfig factory, VaR scale, gates, stride, stress."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml

from tl_trading.agents.base import PortfolioDecision
from tl_trading.agents.orchestrator import MultiAgentSystem, SystemConfig, system_from_yaml
from tl_trading.agents.regime_agent import RegimeAgent
from tl_trading.agents.risk_agent import RiskAgent
from tl_trading.config import AppConfig, SymbolSpec
from tl_trading.data.storage import save_panel
from tl_trading.research.audit import (
    AUDIT_REQUIRED_DAYS,
    RESEARCH_MAX_DAILY_LOSS_PCT,
    RESEARCH_MAX_DRAWDOWN_PCT,
    build_release_audit,
    oos_share_gate,
    run_window_backtest,
)
from tl_trading.research.stress import CRYPTO_STRESS_WINDOWS, run_historical_windows, timestamp_window_slice
from tl_trading.utils.math import project_market_neutral


def _cfg(n: int = 4) -> AppConfig:
    cfg = AppConfig()
    cfg.symbols = [
        SymbolSpec(okx_id=f"C{i}-USDT-SWAP", ccxt_symbol=f"C{i}/USDT:USDT") for i in range(n)
    ]
    cfg.target_gross = 1.0
    cfg.timeframe = "1H"
    cfg.backtest.initial_equity = 10_000.0
    cfg.paper.max_weight = 0.5
    return cfg


def test_system_from_yaml_reads_volatility_from_agents_file():
    raw = yaml.safe_load(Path("configs/agents.yaml").read_text(encoding="utf-8"))
    system = system_from_yaml(raw, no_rl=True)
    assert system.enable_volatility is True
    assert system.enable_mean_reversion is True
    assert "volatility" in system.declared_signal_names()
    assert system.enable_rl is False
    mas = MultiAgentSystem(_cfg(), system=system, dry_run=True)
    assert "volatility" in mas.signal_agents
    assert "mean_reversion" in mas.signal_agents
    assert "momentum" in mas.signal_agents


def test_system_from_yaml_accepts_system_block_and_no_rl():
    system = system_from_yaml(
        {"enable_momentum": True, "enable_rl": True, "enable_volatility": True},
        no_rl=True,
        require_model_for_rl=True,
    )
    assert system.enable_momentum is True
    assert system.enable_volatility is True
    assert system.enable_rl is False


def test_regime_scales_include_volatility():
    cfg = _cfg(5)
    names = ["ret_1", "mom_24", "vol_24"]
    T, N, F = 40, 5, 3
    rng = np.random.default_rng(0)
    panel = {
        "features": rng.normal(size=(T, N, F)).astype(np.float32),
        "feature_names": names,
        "returns": rng.normal(scale=0.01, size=(T, N)).astype(np.float32),
        "funding": np.zeros((T, N), dtype=np.float32),
        "symbols": [s.okx_id for s in cfg.symbols],
    }
    panel["features"][:, :, 2] = 3.0  # high CS |vol| → stress
    reg = RegimeAgent()
    reg.setup({"panel": panel, "feature_names": names})
    state, scales = reg.detect(30)
    assert "volatility" in scales
    if state == "stress":
        assert scales["volatility"] > 1.0


def test_var_breach_scales_instead_of_kill():
    cfg = _cfg()
    risk = RiskAgent(cfg)
    risk.setup(
        {
            "initial_equity": 10_000.0,
            "risk_cfg": {
                "var_limit_pct": 3.0,
                "max_drawdown_pct": 99.0,
                "max_daily_loss_pct": 99.0,
                "var_window": 20,
                "max_weight": 0.5,
            },
        }
    )
    for _ in range(20):
        risk.on_step_return(-0.04)
    assert not risk.state.killed
    assert risk._var_scale < 1.0
    assert risk._var_scale >= 0.25
    w = project_market_neutral(np.array([1.0, -1.0, 0.5, -0.5]), target_gross=1.0)
    out = risk.filter(PortfolioDecision(weights=w, gross=1.0, net=float(w.sum()), allowed=True))
    assert out.allowed
    assert out.risk_scale <= 0.75 + 1e-9
    assert out.gross <= 0.75 + 1e-6


def test_mdd_still_kills():
    cfg = _cfg()
    risk = RiskAgent(cfg)
    risk.setup({"initial_equity": 10_000.0, "risk_cfg": {"max_drawdown_pct": 5.0, "max_daily_loss_pct": 100.0}})
    for ret in [-0.03, -0.03]:
        risk.on_step_return(ret)
    assert risk.state.killed


def test_historical_stress_any_window_marks_available():
    n = 48
    ts = np.datetime64("2022-05-01T00:00:00") + np.arange(n).astype("timedelta64[h]")
    r = np.full(n, -0.001, dtype=np.float64)
    out = run_historical_windows(r, ts, CRYPTO_STRESS_WINDOWS)
    assert out["available"] is True
    assert out["scenarios"]["2022_luna"]["available"] is True
    assert out["all_named_windows_available"] is False
    assert out["scenarios"]["2020_covid"]["available"] is False


def _inject_panel(mas: MultiAgentSystem, panel: dict) -> None:
    mas.feature_agent.setup = lambda ctx: ctx.update(  # type: ignore[method-assign]
        panel=panel, feature_names=panel["feature_names"]
    )
    mas.data_agent.setup = lambda ctx: None  # type: ignore[method-assign]


def test_decision_stride_holds_between_rebalances(tmp_path: Path):
    cfg = _cfg()
    cfg.log_dir = str(tmp_path)
    mas = MultiAgentSystem(
        cfg,
        system=SystemConfig(
            enable_momentum=True,
            enable_mean_reversion=False,
            enable_volatility=False,
            enable_quality=False,
            enable_rl=False,
            enable_regime=False,
            enable_funding=False,
            rebalance_alpha=1.0,
            min_rebalance_l1=0.0,
            agent_prior={"momentum": 1.0},
        ),
        dry_run=True,
        risk_cfg={"max_drawdown_pct": 99.0, "max_daily_loss_pct": 99.0, "var_limit_pct": 99.0},
    )
    T, N, F = 48, 4, 3
    rng = np.random.default_rng(1)
    panel = {
        "features": rng.normal(size=(T, N, F)).astype(np.float32),
        "feature_names": ["ir_mom_24", "mom_24", "vol_24"],
        "returns": rng.normal(scale=0.002, size=(T, N)).astype(np.float32),
        "funding": np.zeros((T, N), dtype=np.float32),
        "symbols": [s.okx_id for s in cfg.symbols],
        "timestamps": np.arange(T),
    }
    _inject_panel(mas, panel)
    mas.setup(offline_execution=True)
    sim = run_window_backtest(mas, 0, 48, decision_stride=24)
    to = np.asarray(sim["turnovers"], dtype=np.float64)
    assert to[1:24].max() < 1e-9
    assert to[25:48].max() < 1e-9
    assert to[0] > 0.0


def test_audit_hard_gates_exclude_options_and_cagr_wishes(tmp_path: Path):
    cfg = _cfg()
    cfg.feature_dir = str(tmp_path)
    cfg.log_dir = str(tmp_path)
    cfg.data_dir = str(tmp_path)
    cfg.lookback_days = 1900
    T, N, F = 400, 4, 6
    rng = np.random.default_rng(2)
    names = ["ir_mom_24", "resid_mom_24", "mom_24", "vol_24", "rev_strength", "ret_1"]
    panel = {
        "features": rng.normal(size=(T, N, F)).astype(np.float32),
        "returns": rng.normal(scale=0.002, size=(T, N)).astype(np.float32),
        "funding": np.zeros((T, N), dtype=np.float32),
        "timestamps": np.datetime64("2024-01-01") + np.arange(T).astype("timedelta64[h]"),
        "symbols": [s.okx_id for s in cfg.symbols],
        "feature_names": names,
    }
    save_panel(Path(tmp_path) / "panel_1H.parquet", panel)
    agents_raw = {
        "system": {
            "enable_momentum": True,
            "enable_mean_reversion": True,
            "enable_volatility": True,
            "enable_quality": False,
            "enable_rl": False,
            "enable_regime": False,
            "agent_prior": {"momentum": 0.34, "mean_reversion": 0.33, "volatility": 0.33},
            "rebalance_alpha": 1.0,
            "min_rebalance_l1": 0.0,
        },
        "risk": {"max_drawdown_pct": 99.0, "max_daily_loss_pct": 99.0, "var_limit_pct": 99.0},
    }
    report = build_release_audit(
        cfg,
        agents_raw,
        n_folds=2,
        test_frac=0.40,
        min_train=80,
        out_dir=tmp_path / "audit",
    )
    hard = report["hard_gates"]
    wish = report["aspirational_gates"]
    assert "options_volatility_data_available" not in hard
    assert "oos_cagr_ge_24pct" not in hard
    assert "stress_source_is_historical" not in hard
    assert "options_volatility_data_available" in wish
    assert wish["options_volatility_data_available"] is False
    assert report["all_gates_pass"] == all(hard.values())
    assert report["three_strategy_active"] is True
    assert set(report["summary"]["agents"]) >= {"momentum", "mean_reversion", "volatility"}
    assert report["research_cleared_notional_caps"] is True
    assert report["coverage"]["required_days"] == AUDIT_REQUIRED_DAYS
    assert report["research_path_risk"]["max_drawdown_pct"] == RESEARCH_MAX_DRAWDOWN_PCT
    assert report["research_path_risk"]["max_daily_loss_pct"] == RESEARCH_MAX_DAILY_LOSS_PCT
    assert report["risk_profile"]["max_drawdown_pct"] == 99.0
    assert "historical" in report["stress"]
    assert "synthetic_proxy" in report["stress"]
    assert report["stress"]["historical"].get("method") == "isolated_window_backtest"


def test_oos_share_gate_allows_integer_truncation():
    assert oos_share_gate(0.2999427590154551, n_bars=45422, n_folds=4) is True
    assert oos_share_gate(0.25, n_bars=45422, n_folds=4) is False
    assert oos_share_gate(0.30, n_bars=400, n_folds=2) is True


def test_timestamp_window_slice_luna():
    n = 48
    ts = np.datetime64("2022-05-01T00:00:00") + np.arange(n).astype("timedelta64[h]")
    sl = timestamp_window_slice(ts, *CRYPTO_STRESS_WINDOWS["2022_luna"])
    assert sl == (0, n)
    assert timestamp_window_slice(ts, *CRYPTO_STRESS_WINDOWS["2020_covid"]) is None


def test_audit_isolated_crisis_backtest(tmp_path: Path):
    cfg = _cfg()
    cfg.feature_dir = str(tmp_path)
    cfg.log_dir = str(tmp_path)
    cfg.data_dir = str(tmp_path)
    T, N, F = 800, 4, 6
    rng = np.random.default_rng(3)
    names = ["ir_mom_24", "resid_mom_24", "mom_24", "vol_24", "rev_strength", "ret_1"]
    panel = {
        "features": rng.normal(size=(T, N, F)).astype(np.float32),
        "returns": rng.normal(scale=0.002, size=(T, N)).astype(np.float32),
        "funding": np.zeros((T, N), dtype=np.float32),
        "timestamps": np.datetime64("2022-05-01") + np.arange(T).astype("timedelta64[h]"),
        "symbols": [s.okx_id for s in cfg.symbols],
        "feature_names": names,
    }
    save_panel(Path(tmp_path) / "panel_1H.parquet", panel)
    agents_raw = {
        "system": {
            "enable_momentum": True,
            "enable_mean_reversion": False,
            "enable_volatility": False,
            "enable_quality": False,
            "enable_rl": False,
            "enable_regime": False,
            "agent_prior": {"momentum": 1.0},
            "rebalance_alpha": 1.0,
            "min_rebalance_l1": 0.0,
        },
        "risk": {"max_drawdown_pct": 5.0, "max_daily_loss_pct": 3.0},
    }
    report = build_release_audit(
        cfg,
        agents_raw,
        n_folds=2,
        test_frac=0.40,
        min_train=80,
        out_dir=tmp_path / "audit",
    )
    hist = report["stress"]["historical"]
    assert hist["method"] == "isolated_window_backtest"
    assert hist["available"] is True
    assert hist["scenarios"]["2022_luna"]["available"] is True
    assert hist["scenarios"]["2022_luna"]["n"] >= 2
    assert hist["scenarios"]["2020_covid"]["available"] is False
    assert hist["all_named_windows_available"] is False
    assert report["stress_source_is_historical"] is True
    assert report["aspirational_gates"]["stress_source_is_historical"] is True


def test_incremental_collect_merges_existing(tmp_path: Path):
    import pandas as pd

    from tl_trading.data.collector import collect_symbol

    existing = pd.DataFrame(
        {
            "ts": pd.date_range("2026-07-01", periods=10, freq="h", tz="UTC"),
            "open": 1.0,
            "high": 1.0,
            "low": 1.0,
            "close": 1.0,
            "volume": 1.0,
        }
    )
    raw = tmp_path / "raw"
    raw.mkdir()
    from tl_trading.data.storage import raw_path, save_ohlcv

    spec = SymbolSpec(okx_id="BTC-USDT-SWAP", ccxt_symbol="BTC/USDT:USDT")
    save_ohlcv(existing, raw_path(raw, spec.okx_id, "1H"))

    new = pd.DataFrame(
        {
            "ts": pd.date_range("2026-07-01 08:00", periods=6, freq="h", tz="UTC"),
            "open": 2.0,
            "high": 2.0,
            "low": 2.0,
            "close": 2.0,
            "volume": 2.0,
        }
    )

    class _Fake:
        def fetch_ohlcv_range(self, **kwargs):
            return new.copy()

        def fetch_funding_history(self, *args, **kwargs):
            return pd.DataFrame()

    path = collect_symbol(
        client=_Fake(),  # type: ignore[arg-type]
        symbol=spec,
        timeframe="1H",
        since_ms=int(pd.Timestamp("2026-01-01", tz="UTC").timestamp() * 1000),
        raw_dir=raw,
        use_funding=False,
    )
    out = pd.read_parquet(path)
    assert len(out) == 14  # 10 existing + 4 new hours after overlap
    assert pd.to_datetime(out["ts"], utc=True).is_monotonic_increasing
    assert not pd.to_datetime(out["ts"], utc=True).duplicated().any()
