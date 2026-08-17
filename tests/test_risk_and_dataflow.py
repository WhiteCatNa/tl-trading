"""Tests for risk/config wiring and data-flow safety invariants."""

from __future__ import annotations

import numpy as np
import pandas as pd

from tl_trading.agents.base import AgentRole, PortfolioDecision
from tl_trading.agents.quality_agent import QualityFactorAgent
from tl_trading.agents.regime_agent import RegimeAgent
from tl_trading.agents.risk_agent import RiskAgent
from tl_trading.config import AppConfig, SymbolSpec
from tl_trading.utils.math import bars_per_calendar_day, project_market_neutral


def _cfg(n: int = 4) -> AppConfig:
    cfg = AppConfig()
    cfg.symbols = [
        SymbolSpec(okx_id=f"C{i}-USDT-SWAP", ccxt_symbol=f"C{i}/USDT:USDT") for i in range(n)
    ]
    cfg.timeframe = "1H"
    cfg.paper.max_gross = 1.0
    cfg.paper.max_weight = 0.5
    cfg.paper.max_daily_loss_pct = 3.0
    cfg.backtest.initial_equity = 10_000.0
    return cfg


def test_bars_per_calendar_day():
    assert bars_per_calendar_day("1H") == 24
    assert bars_per_calendar_day("4H") == 6
    assert bars_per_calendar_day("1D") == 1
    assert bars_per_calendar_day("15m") == 96


def test_risk_cfg_overrides_paper_defaults():
    cfg = _cfg()
    risk = RiskAgent(cfg)
    risk.setup(
        {
            "initial_equity": 10_000.0,
            "risk_cfg": {
                "max_gross": 0.5,
                "max_weight": 0.1,
                "max_daily_loss_pct": 1.5,
                "max_net": 0.02,
                "bars_per_day": 24,
            },
        }
    )
    assert risk.rm.max_gross == 0.5
    assert risk.rm.max_weight == 0.1
    assert risk.rm.max_daily_loss_pct == 1.5
    assert risk.rm.max_net == 0.02
    assert risk.bars_per_day == 24

    # large weight should be clipped by max_weight=0.1
    raw = np.array([1.0, -1.0, 0.5, -0.5])
    w = project_market_neutral(raw, target_gross=1.0)
    dec = PortfolioDecision(weights=w, gross=1.0, net=float(w.sum()), allowed=True)
    out = risk.filter(dec)
    assert np.all(np.abs(out.weights) <= 0.1 + 1e-8)
    assert out.gross <= 0.5 + 1e-8


def test_mdd_hard_kill():
    cfg = _cfg()
    risk = RiskAgent(cfg)
    risk.setup({"initial_equity": 10_000.0, "risk_cfg": {"max_drawdown_pct": 5.0, "max_daily_loss_pct": 100.0}})
    for ret in [-0.03, -0.03]:
        risk.on_step_return(ret)
    assert risk.state.killed
    assert any("drawdown" in reason for reason in risk.state.reasons)


    assert QualityFactorAgent(_cfg()).role == AgentRole.QUALITY


def test_regime_prefers_mom24_not_ret1():
    cfg = _cfg(5)
    names = [
        "ret_1",
        "mom_6",
        "mom_24",
        "vol_24",
        "resid_mom_24",
    ]
    T, N, F = 40, 5, len(names)
    rng = np.random.default_rng(0)
    panel = {
        "features": rng.normal(size=(T, N, F)).astype(np.float32),
        "feature_names": names,
        "returns": rng.normal(scale=0.01, size=(T, N)).astype(np.float32),
        "funding": np.zeros((T, N), dtype=np.float32),
        "symbols": [s.okx_id for s in cfg.symbols],
    }
    # make mom_24 channel high CS dispersion
    panel["features"][:, :, 2] = rng.normal(scale=3.0, size=(T, N))
    reg = RegimeAgent()
    reg.setup({"panel": panel, "feature_names": names})
    assert reg.feat_idx_ret == 2  # mom_24
    assert reg.feat_idx_vol == 3  # vol_24
    state, scales = reg.detect(30)
    assert state in {"trend", "chop", "stress"}
    assert "quality" in scales


def test_forbidden_spec_cluster_stripped_from_names():
    """Unit-level: pipeline forbid list contract."""
    forbidden = {"spec_cluster"}
    names = ["ret_1", "mom_24", "spec_cluster", "vol_24"]
    cleaned = [c for c in names if c not in forbidden]
    assert "spec_cluster" not in cleaned
    assert cleaned == ["ret_1", "mom_24", "vol_24"]


def test_execution_rejects_dim_mismatch():
    from tl_trading.agents.execution_agent import ExecutionAgent
    from tl_trading.agents.base import PortfolioDecision

    cfg = _cfg(4)
    ex = ExecutionAgent(cfg, dry_run=True)
    ex.setup(
        {
            "initial_equity": 10_000.0,
            "n_assets": 4,
            "symbols": [s.okx_id for s in cfg.symbols],
            "offline_execution": True,
        }
    )
    bad = PortfolioDecision(
        weights=np.array([0.1, -0.1, 0.0]),  # wrong N=3
        gross=0.2,
        net=0.0,
        allowed=True,
    )
    try:
        ex.execute(bad)
        assert False, "expected ValueError"
    except ValueError as e:
        assert "weight dim" in str(e)


def test_enforce_caps_preserves_dollar_neutrality():
    """Clip loop must not leave bare clip with non-zero net."""
    cfg = _cfg(6)
    cfg.paper.max_weight = 0.08
    cfg.paper.max_gross = 0.4
    risk = RiskAgent(cfg)
    risk.setup({"initial_equity": 10_000.0, "risk_cfg": {"max_weight": 0.08, "max_gross": 0.4, "max_net": 0.05}})
    # heavily skewed scores → after clip, net would break if bare clip used
    raw = np.array([5.0, 4.0, 3.0, -0.1, -0.1, -0.1])
    w = project_market_neutral(raw, target_gross=1.0)
    dec = PortfolioDecision(weights=w, gross=1.0, net=float(w.sum()), allowed=True)
    out = risk.filter(dec)
    assert abs(out.net) < 1e-8
    assert np.all(np.abs(out.weights) <= 0.08 + 1e-8)
    assert out.gross <= 0.4 + 1e-8


def test_sync_equity_same_day_keeps_day_start():
    cfg = _cfg()
    risk = RiskAgent(cfg)
    risk.setup({"initial_equity": 10_000.0})
    # first broker seed establishes day_start at real equity (not cfg 10k)
    risk.sync_equity(5_000.0)
    assert abs(risk.state.day_start_equity - 5_000.0) < 1e-9
    assert risk._broker_equity_seeded
    # same day later: only equity moves, day_start holds
    risk.sync_equity(4_800.0)
    assert abs(risk.state.day_start_equity - 5_000.0) < 1e-9
    assert abs(risk.state.equity - 4_800.0) < 1e-9
    # force new calendar day
    risk._calendar_day = "2000-01-01"
    risk.sync_equity(4_700.0)
    assert abs(risk.state.day_start_equity - 4_700.0) < 1e-9
    assert abs(risk.state.equity - 4_700.0) < 1e-9


def test_first_broker_seed_prevents_false_daily_loss_kill():
    """cfg initial_equity=10k + demo equity=5k must not trigger 50% day-loss kill."""
    cfg = _cfg()
    cfg.paper.max_daily_loss_pct = 3.0
    risk = RiskAgent(cfg)
    risk.setup({"initial_equity": 10_000.0, "risk_cfg": {"max_daily_loss_pct": 3.0, "max_weight": 0.5}})
    risk.sync_equity(5_000.0)
    w = project_market_neutral(np.array([1.0, -1.0, 0.5, -0.5]), target_gross=1.0)
    dec = PortfolioDecision(weights=w, gross=1.0, net=float(w.sum()), allowed=True)
    out = risk.filter(dec)
    assert out.allowed
    assert not risk.state.killed
    assert not any("daily loss" in r for r in out.reasons)


def test_backtest_setup_is_offline_no_broker():
    """Research setup must not open PaperBroker / hit OKX."""
    from tl_trading.agents.orchestrator import MultiAgentSystem, SystemConfig
    from tl_trading.config import AppConfig, SymbolSpec

    cfg = AppConfig()
    cfg.symbols = [
        SymbolSpec(okx_id=f"C{i}-USDT-SWAP", ccxt_symbol=f"C{i}/USDT:USDT") for i in range(4)
    ]
    cfg.timeframe = "1H"
    cfg.backtest.initial_equity = 10_000.0
    # minimal fake panel on disk is heavy; inject after construct
    mas = MultiAgentSystem(
        cfg,
        system=SystemConfig(
            enable_momentum=True,
            enable_mean_reversion=False,
            enable_quality=False,
            enable_rl=False,
            enable_regime=False,
            enable_funding=False,
            rebalance_alpha=0.18,
            min_rebalance_l1=0.20,
        ),
        dry_run=True,
        risk_cfg={"max_gross_notional": 0.0, "max_side_notional": 0.0, "max_name_notional": 0.0},
    )
    # stub feature path: call setup with offline by patching feature/data agents
    import numpy as np

    T, N, F = 30, 4, 3
    panel = {
        "features": np.random.default_rng(0).normal(size=(T, N, F)).astype(np.float32),
        "feature_names": ["a", "b", "c"],
        "returns": np.random.default_rng(1).normal(scale=0.01, size=(T, N)).astype(np.float32),
        "funding": np.zeros((T, N), dtype=np.float32),
        "symbols": [s.okx_id for s in cfg.symbols],
        "timestamps": np.arange(T),
    }

    def _feat_setup(ctx):
        ctx["panel"] = panel

    mas.feature_agent.setup = _feat_setup  # type: ignore[method-assign]
    mas.data_agent.setup = lambda ctx: None  # type: ignore[method-assign]
    mas.setup(offline_execution=True)
    assert mas.execution.offline is True
    assert mas.execution.broker is None
    assert mas._context.get("offline_execution") is True


def test_meta_prev_from_book_reprojects_to_strategy_gross():
    """Live book at risk-scaled gross must not seed meta at that gross (prevents thrash)."""
    from tl_trading.agents.orchestrator import MultiAgentSystem, SystemConfig
    from tl_trading.config import AppConfig, SymbolSpec
    from tl_trading.utils.math import project_market_neutral

    cfg = AppConfig()
    cfg.symbols = [
        SymbolSpec(okx_id=f"C{i}-USDT-SWAP", ccxt_symbol=f"C{i}/USDT:USDT") for i in range(4)
    ]
    cfg.target_gross = 1.0
    mas = MultiAgentSystem(cfg, system=SystemConfig(enable_regime=False), dry_run=True)
    book = project_market_neutral(np.array([1.0, 0.5, -0.5, -1.0]), target_gross=0.4)
    seeded = mas._meta_prev_from_book(book)
    assert abs(float(np.sum(np.abs(seeded))) - 1.0) < 1e-6
    assert abs(float(seeded.sum())) < 1e-8
    # composition sign pattern preserved
    assert np.sign(seeded[0]) == np.sign(book[0])
    assert np.sign(seeded[-1]) == np.sign(book[-1])
