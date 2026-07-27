"""Tests for dynamic agent mix driven by recent returns."""

from __future__ import annotations

import numpy as np

from tl_trading.agents.base import SignalPacket
from tl_trading.agents.meta_agent import MetaAgent
from tl_trading.config import AppConfig, SymbolSpec
from tl_trading.utils.math import project_market_neutral


def _cfg() -> AppConfig:
    cfg = AppConfig()
    cfg.symbols = [
        SymbolSpec(okx_id=f"C{i}-USDT-SWAP", ccxt_symbol=f"C{i}/USDT:USDT") for i in range(4)
    ]
    cfg.target_gross = 1.0
    return cfg


def _pkt(name: str, scores: np.ndarray) -> SignalPacket:
    w = project_market_neutral(scores, target_gross=1.0)
    return SignalPacket(agent=name, scores=scores, weights=w, confidence=0.8)


def test_dynamic_mix_shifts_toward_winning_agent():
    cfg = _cfg()
    meta = MetaAgent(
        cfg,
        prior={"momentum": 0.4, "quality": 0.3, "mean_reversion": 0.3},
        adaptive=True,
        dynamic_mix=True,
        dyn_window=20,
        dyn_temperature=12.0,
        rebalance_alpha=1.0,
        min_rebalance_l1=0.0,
        corr_penalty=0.0,
    )
    meta.setup({})
    # feed strong quality pnl, weak momentum
    for _ in range(30):
        meta.update_performance("quality", 0.01)
        meta.update_performance("momentum", -0.005)
        meta.update_performance("mean_reversion", 0.0)

    scores = np.array([1.0, 0.5, -0.5, -1.0])
    signals = {
        "momentum": _pkt("momentum", scores),
        "quality": _pkt("quality", scores[::-1]),
        "mean_reversion": _pkt("mean_reversion", -scores),
    }
    d = meta.combine(signals)
    # quality should receive more mix mass than momentum after wins
    assert d.agent_weights["quality"] > d.agent_weights["momentum"]
    assert abs(sum(d.agent_weights.values()) - 1.0) < 1e-6
    assert abs(d.net) < 1e-6


def test_dynamic_mix_disabled_keeps_stable_order():
    cfg = _cfg()
    meta = MetaAgent(
        cfg,
        prior={"momentum": 0.5, "quality": 0.3, "mean_reversion": 0.2},
        adaptive=False,
        dynamic_mix=False,
        rebalance_alpha=1.0,
        min_rebalance_l1=0.0,
        corr_penalty=0.0,
    )
    meta.setup({})
    for _ in range(20):
        meta.update_performance("quality", 0.05)
        meta.update_performance("momentum", -0.05)
    scores = np.linspace(1, -1, 4)
    signals = {
        "momentum": _pkt("momentum", scores),
        "quality": _pkt("quality", scores),
        "mean_reversion": _pkt("mean_reversion", -scores),
    }
    d = meta.combine(signals)
    # with adaptive off, prior order momentum > quality should hold approximately
    assert d.agent_weights["momentum"] >= d.agent_weights["quality"] - 1e-6


def test_attribution_is_mix_weighted_and_updates_raw_perf():
    cfg = _cfg()
    meta = MetaAgent(
        cfg,
        prior={"momentum": 0.6, "quality": 0.4},
        adaptive=False,
        dynamic_mix=False,
        rebalance_alpha=1.0,
        min_rebalance_l1=0.0,
        corr_penalty=0.0,
    )
    meta.setup({})
    scores = np.array([1.0, 0.5, -0.5, -1.0])
    signals = {
        "momentum": _pkt("momentum", scores),
        "quality": _pkt("quality", scores),
    }
    d = meta.combine(signals)
    ret = np.array([0.01, 0.02, -0.01, -0.02])
    attr = meta.attribution(ret)
    # mix-weighted: reported = raw * agent_weight
    raw_m = float(np.sum(signals["momentum"].weights * ret))
    assert abs(attr["momentum"] - raw_m * d.agent_weights["momentum"]) < 1e-9
    # skill EWMA still ingested raw unit-gross pnl
    assert abs(meta._perf_ewma["momentum"] - meta._alpha * raw_m) < 1e-9


def test_zero_prior_agent_gets_no_mix_mass():
    """prior=0 must not leak via min_agent_weight floor (pure-momentum book)."""
    cfg = _cfg()
    meta = MetaAgent(
        cfg,
        prior={"momentum": 1.0, "quality": 0.0, "mean_reversion": 0.0},
        adaptive=False,
        dynamic_mix=False,
        rebalance_alpha=1.0,
        min_rebalance_l1=0.0,
        corr_penalty=0.0,
        min_agent_weight=0.03,
    )
    meta.setup({})
    scores = np.array([1.0, 0.5, -0.5, -1.0])
    signals = {
        "momentum": _pkt("momentum", scores),
        "quality": _pkt("quality", scores[::-1]),
        "mean_reversion": _pkt("mean_reversion", -scores),
    }
    d = meta.combine(signals)
    assert d.agent_weights.get("quality", 0.0) == 0.0
    assert d.agent_weights.get("mean_reversion", 0.0) == 0.0
    assert abs(d.agent_weights.get("momentum", 0.0) - 1.0) < 1e-9
    assert abs(sum(d.agent_weights.values()) - 1.0) < 1e-9
