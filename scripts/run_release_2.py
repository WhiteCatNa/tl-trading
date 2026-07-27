#!/usr/bin/env python3
"""TL Trading 2.0 release pipeline: pytest → multi-window audit → manifest → dashboard embed."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tl_trading.config import load_config
from tl_trading.research.audit import build_release_audit
from tl_trading.research.release import build_release_manifest, embed_audit_into_dashboard
from tl_trading.utils.logging import setup_logging


def _run_pytest() -> tuple[bool, int]:
    r = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "--tb=line"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    out = (r.stdout or "") + (r.stderr or "")
    # Pytest's short summary combines the count into e.g. "96 passed", so
    # match the pair rather than treating "passed" as a standalone token.
    matches = re.findall(r"\b(\d+)\s+passed\b", out)
    n = int(matches[-1]) if matches else 0
    ok = r.returncode == 0
    print(out[-2000:] if len(out) > 2000 else out)
    return ok, n


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="TL Trading 2.0 release pipeline")
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--agents-config", default="configs/agents.yaml")
    p.add_argument("--folds", type=int, default=4)
    p.add_argument("--test-frac", type=float, default=0.08)
    p.add_argument("--min-train", type=int, default=800)
    p.add_argument("--skip-pytest", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--skip-audit", action="store_true", help="reuse existing logs/audit/latest.json")
    p.add_argument("--copy-dashboard", action="store_true", help="cp dashboard to tl-desk-ui/public")
    args = p.parse_args(argv)

    cfg = load_config(args.config)
    setup_logging(log_dir=cfg.log_dir)

    pytest_ok: bool | None = None
    n_passed: int | None = None
    if not args.skip_pytest:
        print("=== pytest ===")
        pytest_ok, n_passed = _run_pytest()
        if not pytest_ok:
            print("pytest FAILED — release will be marked not ok")

    else:
        # Compatibility flag only: the manifest fails closed because a release
        # without executed tests is not verifiable.
        print("pytest skipped — release will be marked not ok")

    if not args.skip_audit:
        print("=== multi-window OOS audit ===")
        agents_path = Path(args.agents_config)
        if not agents_path.is_absolute():
            agents_path = ROOT / agents_path
        agents_raw = yaml.safe_load(agents_path.read_text(encoding="utf-8")) or {}
        report = build_release_audit(
            cfg,
            agents_raw,
            n_folds=max(1, min(int(args.folds), 4)),
            test_frac=float(args.test_frac),
            min_train=int(args.min_train),
            out_dir=Path(cfg.log_dir) / "audit",
        )
        print(
            json.dumps(
                {
                    "version": report.get("version"),
                    "summary": report.get("summary"),
                    "pass_gate": report.get("pass_gate"),
                    "all_gates_pass": report.get("all_gates_pass"),
                    "path": report.get("path"),
                },
                indent=2,
                default=str,
            )
        )
    else:
        print("=== skip audit (reuse latest) ===")

    print("=== release manifest ===")
    manifest = build_release_manifest(
        log_dir=cfg.log_dir,
        data_dir=cfg.data_dir if hasattr(cfg, "data_dir") else "data",
        pytest_ok=pytest_ok,
        pytest_n_passed=n_passed,
    )

    # embed + optional UI public copy
    dash = Path(cfg.log_dir) / "dashboard" / "latest.json"
    embed_audit_into_dashboard(dash, log_dir=cfg.log_dir)
    if args.copy_dashboard and dash.exists():
        dest = ROOT / "tl-desk-ui" / "public" / "dashboard.json"
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(dash.read_text(encoding="utf-8"), encoding="utf-8")
        print(f"copied dashboard → {dest}")

    out = {
        "package_version": manifest.get("package_version"),
        "release_ok": manifest.get("release_ok"),
        "release_gates": manifest.get("release_gates"),
        "path": manifest.get("path"),
        "audit_all_gates_pass": (manifest.get("audit") or {}).get("all_gates_pass"),
        "pytest": manifest.get("pytest"),
    }
    print(json.dumps(out, indent=2, default=str))
    return 0 if manifest.get("release_ok") else 2


if __name__ == "__main__":
    raise SystemExit(main())
