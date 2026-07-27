"""Robustness regression: NaN/inf, zero-prior, no-setup, OOB bar, journal lock."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from tl_trading.agents.base import PortfolioDecision, SignalPacket
from tl_trading.agents.execution_agent import ExecutionAgent
from tl_trading.agents.meta_agent import MetaAgent
from tl_trading.agents.risk_agent import RiskAgent
from tl_trading.config import AppConfig, SymbolSpec
from tl_trading.utils.math import gate_rebalance, project_market_neutral, smooth_weights
from tl_trading.utils.robust import sanitize_weights


def _cfg(n: int = 4) -> AppConfig:
    cfg = AppConfig()
    cfg.symbols = [
        SymbolSpec(okx_id=f"C{i}-USDT-SWAP", ccxt_symbol=f"C{i}/USDT:USDT") for i in range(n)
    ]
    cfg.target_gross = 1.0
    cfg.paper.max_gross = 1.0
    cfg.paper.max_weight = 0.4
    return cfg


def test_project_market_neutral_nan_inf_to_zero():
    w = project_market_neutral(np.array([np.nan, 1.0, -1.0, np.inf]), target_gross=1.0)
    assert np.all(np.isfinite(w))
    assert abs(float(w.sum())) < 1e-8
    assert abs(float(np.sum(np.abs(w))) - 1.0) < 1e-6 or float(np.sum(np.abs(w))) == 0.0


def test_project_all_nan_returns_flat():
    w = project_market_neutral(np.array([np.nan, np.nan, np.nan]), target_gross=1.0)
    assert np.all(w == 0.0)


def test_smooth_and_gate_tolerate_nan_target():
    prev = project_market_neutral(np.array([1.0, 0.5, -0.5, -1.0]), 1.0)
    target = np.array([np.nan, 1.0, -1.0, 0.0])
    sm = smooth_weights(prev, target, alpha=0.18, target_gross=1.0)
    g = gate_rebalance(prev, target, min_l1=0.20, target_gross=1.0)
    assert np.all(np.isfinite(sm))
    assert np.all(np.isfinite(g))


def test_meta_nan_scores_produce_finite_book():
    cfg = _cfg()
    meta = MetaAgent(
        cfg,
        prior={"momentum": 1.0},
        adaptive=False,
        rebalance_alpha=1.0,
        min_rebalance_l1=0.0,
    )
    meta.setup({})
    scores = np.array([np.nan, 1.0, -1.0, np.inf])
    # deliberately feed already-poisoned weights (pre-sanitize path)
    bad_w = scores  # not projected
    pkt = SignalPacket(agent="momentum", scores=scores, weights=bad_w, confidence=0.8)
    d = meta.combine({"momentum": pkt})
    assert np.all(np.isfinite(d.weights))
    assert np.isfinite(d.gross) and np.isfinite(d.net)


def test_meta_zero_prior_does_not_equal_split():
    cfg = _cfg()
    meta = MetaAgent(
        cfg,
        prior={"momentum": 0.0, "quality": 0.0},
        adaptive=False,
        rebalance_alpha=1.0,
        min_rebalance_l1=0.0,
    )
    meta.setup({})
    s = np.array([1.0, 0.5, -0.5, -1.0])
    signals = {
        "momentum": SignalPacket("momentum", s, project_market_neutral(s, 1.0), 0.8),
        "quality": SignalPacket("quality", -s, project_market_neutral(-s, 1.0), 0.8),
    }
    d = meta.combine(signals)
    assert d.agent_weights == {}
    assert abs(d.gross) < 1e-12
    assert "no positive-prior" in " ".join(d.reasons)


def test_execution_without_setup_does_not_assert():
    cfg = _cfg()
    ex = ExecutionAgent(cfg, dry_run=True)
    # no setup() — previously AssertionError on current_weights
    w = project_market_neutral(np.array([1.0, -1.0, 0.5, -0.5]), 1.0)
    dec = PortfolioDecision(weights=w, gross=1.0, net=0.0, allowed=True)
    # active_symbols still from cfg; offline broker None path
    ex.offline = True
    ex.broker = None
    out = ex.execute(dec)
    assert out.get("executed") is True or out.get("status") == "offline" or out.get("offline") or out.get("ok")


def test_risk_filter_nan_weights():
    cfg = _cfg()
    risk = RiskAgent(cfg)
    risk.setup({"initial_equity": 5_000.0})
    dec = PortfolioDecision(
        weights=np.array([np.nan, 1.0, -1.0, 0.0]),
        gross=1.0,
        net=0.0,
        allowed=True,
    )
    out = risk.filter(dec)
    assert np.all(np.isfinite(out.weights))


def test_sanitize_weights_negative_n():
    w = sanitize_weights(np.array([1.0, 2.0]), n=-1)
    assert w.size == 0


def test_journal_concurrent_append(tmp_path: Path):
    from concurrent.futures import ThreadPoolExecutor

    from tl_trading.research.journal import DecisionJournal

    j = DecisionJournal(tmp_path / "j.jsonl")

    def _one(i: int) -> None:
        j.append({"t": i, "gross": 0.1 * i, "weights": [0.1, -0.1]})

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(_one, range(40)))
    lines = (tmp_path / "j.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 40


def test_step_oob_does_not_crash(tmp_path: Path):
    from tl_trading.agents.orchestrator import MultiAgentSystem, SystemConfig

    cfg = _cfg()
    cfg.log_dir = str(tmp_path)
    mas = MultiAgentSystem(
        cfg,
        system=SystemConfig(
            enable_momentum=True,
            enable_regime=False,
            enable_rl=False,
            enable_quality=False,
            enable_mean_reversion=False,
            enable_funding=False,
        ),
        dry_run=True,
    )
    T, N, F = 15, 4, 3
    rng = np.random.default_rng(0)
    panel = {
        "features": rng.normal(size=(T, N, F)).astype(np.float32),
        "feature_names": ["ir_mom_24", "mom_24", "vol_24"],
        "returns": rng.normal(scale=0.01, size=(T, N)).astype(np.float32),
        "funding": np.zeros((T, N), dtype=np.float32),
        "symbols": [s.okx_id for s in cfg.symbols],
        "timestamps": np.arange(T),
    }
    mas.feature_agent.setup = lambda ctx: ctx.update(panel=panel)  # type: ignore[method-assign]
    mas.data_agent.setup = lambda ctx: None  # type: ignore[method-assign]
    mas.setup(offline_execution=True)
    out = mas.step(10_000)
    assert out["decision"]["allowed"] is False
    assert "out of range" in " ".join(out["decision"].get("reasons") or [])
