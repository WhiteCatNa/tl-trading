"""v2.0 release manifest + dashboard embed tests."""

from __future__ import annotations

import json
from pathlib import Path

from scripts.run_release_2 import _run_pytest
from tl_trading.research.release import (
    build_release_manifest,
    embed_audit_into_dashboard,
    load_audit_snapshot,
)


def test_run_pytest_extracts_passing_count(monkeypatch, capsys):
    class Result:
        returncode = 0
        stdout = "..................................  [100%]\n96 passed in 3.53s\n"
        stderr = ""

    monkeypatch.setattr("scripts.run_release_2.subprocess.run", lambda *args, **kwargs: Result())
    assert _run_pytest() == (True, 96)
    assert "96 passed" in capsys.readouterr().out


def test_load_audit_snapshot_missing(tmp_path: Path):
    assert load_audit_snapshot(tmp_path) is None


def test_load_audit_snapshot_and_embed(tmp_path: Path):
    audit_dir = tmp_path / "audit"
    audit_dir.mkdir()
    audit = {
        "version": "2.0.0",
        "generated_at": "2026-07-23T00:00:00+00:00",
        "summary": {
            "n_folds": 4,
            "mean_sharpe": 0.5,
            "std_sharpe": 1.0,
            "min_return": -0.01,
            "mean_return": 0.02,
            "blend_mean_ic": 0.01,
            "panel_T": 100,
            "panel_N": 10,
            "panel_F": 70,
        },
        "windows": [{"fold": 0, "sharpe": 0.5, "total_return": 0.01}],
        "pass_gate": {"mean_sharpe_gt_0": True},
        "all_gates_pass": True,
        "book_factor_ic": [{"factor": "ir_mom_24", "mean_ic": 0.02}],
        "blend_ic": {"factor": "momentum_blend", "mean_ic": 0.02},
        "fold_primary_ic": [],
    }
    (audit_dir / "latest.json").write_text(json.dumps(audit), encoding="utf-8")
    snap = load_audit_snapshot(tmp_path)
    assert snap is not None
    assert snap["all_gates_pass"] is True
    assert snap["summary"]["n_folds"] == 4

    dash = tmp_path / "dashboard" / "latest.json"
    dash.parent.mkdir()
    dash.write_text(json.dumps({"title": "t", "metrics": {}}), encoding="utf-8")
    assert embed_audit_into_dashboard(dash, audit=snap, log_dir=tmp_path)
    data = json.loads(dash.read_text(encoding="utf-8"))
    assert "release_audit" in data
    assert data["package_version"]
    assert data["release"]["major"] == 2


def test_build_release_manifest(tmp_path: Path):
    # minimal panel optional
    (tmp_path / "audit").mkdir()
    (tmp_path / "audit" / "latest.json").write_text(
        json.dumps(
            {
                "version": "2.0.0",
                "summary": {"n_folds": 4, "mean_sharpe": 0.2, "min_return": -0.01},
                "pass_gate": {"a": True},
                "all_gates_pass": True,
                "windows": [],
            }
        ),
        encoding="utf-8",
    )
    m = build_release_manifest(
        log_dir=tmp_path,
        data_dir=tmp_path / "nodata",
        pytest_ok=True,
        pytest_n_passed=83,
    )
    assert m["package_version"]
    assert m["major"] == 2
    assert Path(m["path"]).exists()
    assert (tmp_path / "release" / "latest.json").exists()
    assert m["release_gates"]["audit_present"] is True
    assert m["release_gates"]["pytest_ok"] is True
    assert m["release_gates"]["pytest_executed"] is True


def test_release_manifest_fails_closed_without_test_result(tmp_path: Path):
    (tmp_path / "audit").mkdir()
    (tmp_path / "audit" / "latest.json").write_text(
        json.dumps(
            {
                "summary": {"n_folds": 2},
                "pass_gate": {"strict": True},
                "all_gates_pass": True,
            }
        ),
        encoding="utf-8",
    )
    manifest = build_release_manifest(log_dir=tmp_path, data_dir=tmp_path / "nodata")
    assert manifest["release_ok"] is False
    assert manifest["release_gates"]["pytest_executed"] is False
    assert manifest["release_gates"]["pytest_ok"] is False
