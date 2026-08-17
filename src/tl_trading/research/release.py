"""v2 release manifest — package health + multi-window audit + dashboard embed."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from loguru import logger

from tl_trading import __version__
from tl_trading.utils.robust import atomic_write_json


def load_audit_snapshot(log_dir: str | Path = "logs") -> dict[str, Any] | None:
    """Load compact audit from logs/audit/latest.json if present."""
    p = Path(log_dir) / "audit" / "latest.json"
    if not p.exists():
        return None
    try:
        full = json.loads(p.read_text(encoding="utf-8"))
    except Exception as e:
        logger.warning("load audit snapshot failed: {}", e)
        return None
    s = full.get("summary") or {}
    return {
        "version": full.get("version"),
        "generated_at": full.get("generated_at"),
        "summary": {
            "n_folds": s.get("n_folds"),
            "mean_sharpe": s.get("mean_sharpe"),
            "std_sharpe": s.get("std_sharpe"),
            "min_return": s.get("min_return"),
            "mean_return": s.get("mean_return"),
            "mean_turnover": s.get("mean_turnover"),
            "blend_mean_ic": s.get("blend_mean_ic"),
            "panel_T": s.get("panel_T"),
            "panel_N": s.get("panel_N"),
            "panel_F": s.get("panel_F"),
            "agents": s.get("agents"),
            "rebalance_alpha": s.get("rebalance_alpha"),
            "min_rebalance_l1": s.get("min_rebalance_l1"),
            "fee_bps": s.get("fee_bps"),
            "slippage_bps": s.get("slippage_bps"),
            "oos_years": s.get("oos_years"),
            "oos_cagr": s.get("oos_cagr"),
            "min_sharpe": s.get("min_sharpe"),
            "max_fold_drawdown": s.get("max_fold_drawdown"),
        },
        "windows": full.get("windows") or [],
        "blend_ic": full.get("blend_ic"),
        "book_factor_ic": (full.get("book_factor_ic") or [])[:8],
        "fold_primary_ic": full.get("fold_primary_ic") or [],
        "coverage": full.get("coverage") or {},
        "timing_contract": full.get("timing_contract"),
        "risk_profile": full.get("risk_profile") or {},
        "pass_gate": full.get("pass_gate") or {},
        "hard_gates": full.get("hard_gates") or full.get("pass_gate") or {},
        "aspirational_gates": full.get("aspirational_gates") or {},
        "stress": full.get("stress") or {},
        "all_gates_pass": bool(full.get("all_gates_pass")),
        "aspirational_all_pass": bool(full.get("aspirational_all_pass")),
        "path": str(p),
    }


def embed_audit_into_dashboard(
    dashboard_path: str | Path,
    audit: dict[str, Any] | None = None,
    *,
    log_dir: str | Path = "logs",
) -> bool:
    """Inject release_audit block into dashboard JSON (atomic). Returns True if written."""
    path = Path(dashboard_path)
    if not path.exists():
        return False
    audit = audit if audit is not None else load_audit_snapshot(log_dir)
    if not audit:
        return False
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as e:
        logger.warning("dashboard parse for embed failed: {}", e)
        return False
    data["release_audit"] = audit
    data["package_version"] = __version__
    data["release"] = {
        "package_version": __version__,
        "major": 2,
        "audit_gates_pass": audit.get("all_gates_pass"),
        "audit_mean_sharpe": (audit.get("summary") or {}).get("mean_sharpe"),
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }
    atomic_write_json(path, data)
    # also copy to public if sibling known
    return True


def build_release_manifest(
    *,
    log_dir: str | Path = "logs",
    data_dir: str | Path = "data",
    pytest_ok: bool | None = None,
    pytest_n_passed: int | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble v2 release manifest (offline-friendly)."""
    log_dir = Path(log_dir)
    data_dir = Path(data_dir)
    audit = load_audit_snapshot(log_dir)

    panel_meta: dict[str, Any] = {}
    npz = data_dir / "features" / "panel_1H.npz"
    if npz.exists():
        try:
            import numpy as np

            d = np.load(npz, allow_pickle=True)
            panel_meta = {
                "T": int(d["features"].shape[0]),
                "N": int(d["features"].shape[1]),
                "F": int(d["features"].shape[2]),
                "symbols": [str(x) for x in d["symbols"]],
            }
        except Exception as e:
            panel_meta = {"error": str(e)}

    journal_path = log_dir / "journal" / "decisions.jsonl"
    journal_n = 0
    if journal_path.exists():
        try:
            journal_n = sum(1 for line in journal_path.open("r", encoding="utf-8") if line.strip())
        except Exception:
            journal_n = 0

    all_pass = bool((audit or {}).get("all_gates_pass")) if audit else False
    if pytest_ok is False:
        all_pass = False

    release_gates = {
        "pytest_executed": pytest_ok is not None,
        "pytest_ok": bool(pytest_ok),
        "audit_present": audit is not None,
        "audit_all_gates_pass": bool((audit or {}).get("all_gates_pass")),
        "audit_n_folds_ge_4": int((audit or {}).get("summary", {}).get("n_folds") or 0) >= 4,
        "audit_coverage_valid": (
            bool((audit or {}).get("coverage", {}).get("valid"))
            if "coverage" in (audit or {})
            else True  # legacy artifacts remain inspectable but not equivalent to a fresh audit
        ),
        "panel_present": bool(panel_meta.get("T")),
    }
    # A release cannot be verifiable without an executed, passing test suite.
    release_ok = all(release_gates.values())

    manifest = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "package_version": __version__,
        "major": 2,
        "title": "TL Trading 2.0 release",
        "release_ok": release_ok,
        "release_gates": release_gates,
        "pytest": {
            "ok": pytest_ok,
            "n_passed": pytest_n_passed,
        },
        "panel": panel_meta,
        "audit": audit,
        "journal": {"path": str(journal_path) if journal_path.exists() else None, "n_rows": journal_n},
        "invariants": {
            "dollar_neutral": True,
            "causal_labels": "returns[t]=close[t+1]/close[t]-1",
            "cost_model": "fee 5 + slip 2 bps",
            "rebalance": "alpha=0.18 gate=0.20",
            "demo_only": True,
            "backtest_offline": True,
        },
        "changelog_2_0": [
            "Multi-window OOS release audit + strategy-book IC",
            "Decision journal + Desk audit/run + journal/seed",
            "NaN-safe projection / meta / metrics / risk equity path",
            "single_split short-panel invariant",
            "Unified release manifest + dashboard audit embed",
            "Aggregated /api/health for ops",
        ],
    }
    if extra:
        manifest["extra"] = extra

    out_dir = log_dir / "release"
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    path = out_dir / f"release_{stamp}.json"
    latest = out_dir / "latest.json"
    atomic_write_json(path, manifest)
    atomic_write_json(latest, manifest)
    manifest["path"] = str(path)
    manifest["latest"] = str(latest)

    # embed into dashboard if available
    for cand in (
        log_dir / "dashboard" / "latest.json",
        Path("tl-desk-ui/public/dashboard.json"),
    ):
        if embed_audit_into_dashboard(cand, audit=audit, log_dir=log_dir):
            logger.info("[release] embedded audit into {}", cand)

    logger.info(
        "[release] v{} ok={} audit_gates={} path={}",
        __version__,
        release_ok,
        all_pass,
        path,
    )
    return manifest
