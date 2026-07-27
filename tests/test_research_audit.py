"""Tests for research IC, expanding windows, decision journal, audit wiring."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from tl_trading.research.ic import factor_ic_table, rank_ic_series, spearman_corr
from tl_trading.research.journal import DecisionJournal
from tl_trading.train.walk_forward import expanding_oos_windows


def test_spearman_perfect_and_anti():
    x = np.array([1.0, 2.0, 3.0, 4.0])
    assert abs(spearman_corr(x, x) - 1.0) < 1e-9
    assert abs(spearman_corr(x, -x) + 1.0) < 1e-9


def test_rank_ic_series_causal_shape():
    rng = np.random.default_rng(0)
    T, N = 30, 6
    scores = rng.normal(size=(T, N))
    # returns partially aligned with scores → positive mean IC
    ret = scores * 0.5 + rng.normal(scale=0.2, size=(T, N))
    series = rank_ic_series(scores, ret, start=5, end=25)
    assert series.shape == (20,)
    assert np.nanmean(series) > 0.2


def test_factor_ic_table_orders_by_abs_mean():
    rng = np.random.default_rng(1)
    T, N, F = 40, 5, 3
    features = rng.normal(size=(T, N, F))
    # factor 2 strongly predicts next-bar style returns
    returns = features[:, :, 2] * 0.8 + rng.normal(scale=0.1, size=(T, N))
    names = ["a", "b", "signal"]
    rows = factor_ic_table(features, returns, names, start=2, end=T)
    assert rows[0]["factor"] == "signal"
    assert rows[0]["mean_ic"] > rows[-1]["mean_ic"] - 1e-9


def test_expanding_oos_windows_chronological_no_overlap():
    wins = expanding_oos_windows(1000, n_folds=4, test_frac=0.1, min_train=200)
    assert len(wins) >= 2
    # chronological: each test_end non-decreasing
    ends = [w.test_end for w in wins]
    assert ends == sorted(ends)
    # non-overlapping interiors
    for a, b in zip(wins, wins[1:]):
        assert a.test_end <= b.train_end + 1e-9 or a.test_end == b.train_end


def test_decision_journal_append_and_tail(tmp_path: Path):
    j = DecisionJournal(tmp_path / "decisions.jsonl")
    j.from_step(
        t=10,
        regime="trend",
        decision={
            "weights": [0.1, -0.1],
            "gross": 0.2,
            "net": 0.0,
            "allowed": True,
            "agent_weights": {"momentum": 1.0},
            "risk_scale": 1.0,
            "reasons": [],
        },
        fill={"status": "hold", "ok": True, "aligned": True, "turnover": 0.0},
        attribution={"momentum": 0.001},
        symbols=["BTC-USDT-SWAP", "ETH-USDT-SWAP"],
        mode="live",
    )
    rows = j.tail(5)
    assert len(rows) == 1
    assert rows[0]["t"] == 10
    assert rows[0]["regime"] == "trend"
    assert abs(rows[0]["gross"] - 0.2) < 1e-9
    assert (tmp_path / "decisions_latest.json").exists()


def test_book_factor_list_matches_momentum_agent():
    """Audit book IC factors must stay aligned with MomentumAgent blend."""
    from tl_trading.research.audit import _BOOK_FACTORS

    names = [n for n, _ in _BOOK_FACTORS]
    assert names[0] == "ir_mom_24"
    assert "mom_24" in names
    assert sum(w for _, w in _BOOK_FACTORS) > 1.0  # relative weights, not required to sum 1


def test_audit_job_state_helpers_are_importable():
    """desk_api audit job dict shape (import without starting uvicorn)."""
    import importlib.util
    from pathlib import Path

    p = Path(__file__).resolve().parents[1] / "scripts" / "desk_api.py"
    spec = importlib.util.spec_from_file_location("desk_api_mod", p)
    assert spec and spec.loader
    # loading may bind FastAPI app — ok for unit shape check
    mod = importlib.util.module_from_spec(spec)
    # avoid running side effects that need network: only check source constants via read
    text = p.read_text(encoding="utf-8")
    assert "POST /api/audit/run" in text or "def audit_run" in text
    assert "def journal_seed" in text
    assert "def audit_status" in text
    assert "_AUDIT_LOCK" in text
    assert "1.2.0" in text


def test_meta_prev_and_journal_smoke_with_mas(tmp_path: Path):
    """Offline mini backtest step writes journal when enabled."""
    from tl_trading.agents.orchestrator import MultiAgentSystem, SystemConfig
    from tl_trading.config import AppConfig, SymbolSpec

    cfg = AppConfig()
    cfg.symbols = [
        SymbolSpec(okx_id=f"C{i}-USDT-SWAP", ccxt_symbol=f"C{i}/USDT:USDT") for i in range(4)
    ]
    cfg.target_gross = 1.0
    cfg.log_dir = str(tmp_path)
    cfg.backtest.initial_equity = 10_000.0
    mas = MultiAgentSystem(
        cfg,
        system=SystemConfig(
            enable_momentum=True,
            enable_mean_reversion=False,
            enable_quality=False,
            enable_rl=False,
            enable_regime=False,
            enable_funding=False,
            rebalance_alpha=1.0,
            min_rebalance_l1=0.0,
        ),
        dry_run=True,
        risk_cfg={},
    )
    T, N, F = 20, 4, 3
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
    mas.journal_enabled = True
    mas.journal = DecisionJournal(tmp_path / "j.jsonl")
    out = mas.step(10)
    assert "decision" in out
    assert mas.journal.count() >= 1
