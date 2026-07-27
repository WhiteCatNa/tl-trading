"""Decision journal — append-only JSONL of per-bar decisions for audit / UI."""

from __future__ import annotations

import json
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from tl_trading.utils.robust import atomic_write_json


class DecisionJournal:
    """Persists decision rows as JSONL + a small latest.json snapshot.

    Contract:
      - never invents targets; records only what agents already produced
      - weights sanitized to finite floats
      - append-only for history; latest.json is overwrite-safe via atomic write
      - process-local lock for concurrent step/seed writers
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._count = 0
        self._lock = threading.Lock()

    def append(self, row: dict[str, Any]) -> None:
        payload = dict(row)
        payload.setdefault("ts_utc", datetime.now(timezone.utc).isoformat())
        # sanitize numpy / non-finite
        for k, v in list(payload.items()):
            if isinstance(v, np.ndarray):
                arr = np.asarray(v, dtype=np.float64).reshape(-1)
                payload[k] = [float(x) if np.isfinite(x) else 0.0 for x in arr]
            elif isinstance(v, (np.floating, np.integer, float, int)):
                fv = float(v)
                payload[k] = fv if np.isfinite(fv) else 0.0
        line = json.dumps(payload, ensure_ascii=False, default=str)
        with self._lock:
            with self.path.open("a", encoding="utf-8") as f:
                f.write(line + "\n")
            self._count += 1
            snap = self.path.with_name(self.path.stem + "_latest.json")
            atomic_write_json(snap, payload)

    def from_step(
        self,
        *,
        t: int,
        regime: str | None,
        decision: dict[str, Any],
        fill: dict[str, Any] | None = None,
        attribution: dict[str, float] | None = None,
        symbols: list[str] | None = None,
        mode: str = "step",
    ) -> None:
        """Build a compact journal row from MultiAgentSystem.step output fields."""
        weights = decision.get("weights") or []
        if isinstance(weights, np.ndarray):
            w = [float(x) for x in weights.reshape(-1)]
        else:
            w = [float(x) for x in weights]
        book = {
            "t": int(t),
            "mode": mode,
            "regime": regime,
            "gross": float(decision.get("gross") or 0.0),
            "net": float(decision.get("net") or 0.0),
            "allowed": bool(decision.get("allowed", True)),
            "reasons": list(decision.get("reasons") or []),
            "agent_weights": dict(decision.get("agent_weights") or {}),
            "risk_scale": float(decision.get("risk_scale") or 1.0),
            "weights": w,
            "attribution": dict(attribution or {}),
            "symbols": list(symbols or []),
        }
        if fill:
            book["fill_status"] = fill.get("status")
            book["fill_ok"] = fill.get("ok")
            book["aligned"] = fill.get("aligned")
            book["turnover"] = fill.get("turnover")
            book["why_no_fill"] = fill.get("why_no_fill")
            diag = fill.get("fill_diag") or {}
            book["fill_diag"] = {
                k: diag.get(k)
                for k in (
                    "n_orders",
                    "n_ok",
                    "n_err",
                    "n_hold",
                    "hold",
                    "mode",
                    "residual_l1",
                    "reasons",
                )
                if k in diag
            }
        self.append(book)

    def tail(self, n: int = 50) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        lines = self.path.read_text(encoding="utf-8").splitlines()
        out: list[dict[str, Any]] = []
        for line in lines[-max(1, int(n)) :]:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        return out

    def count(self) -> int:
        if self._count:
            return self._count
        if not self.path.exists():
            return 0
        return sum(1 for _ in self.path.open("r", encoding="utf-8") if _.strip())
