"""MonitorAgent — centralized logging, health, run reports."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from loguru import logger

from tl_trading.agents.base import AgentMessage, AgentRole, BaseAgent, MessageBus


class MonitorAgent(BaseAgent):
    role = AgentRole.MONITOR

    def __init__(
        self,
        bus: MessageBus,
        log_dir: str | Path = "logs/agents",
        run_name: str | None = None,
    ) -> None:
        super().__init__(bus=bus)
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        self.run_name = run_name or f"run_{ts}"
        self.events: list[dict[str, Any]] = []
        self.health_reports: list[dict[str, Any]] = []
        self._jsonl = self.log_dir / f"{self.run_name}.jsonl"
        bus.subscribe("*", self._on_message)

    def setup(self, context: dict[str, Any]) -> None:
        self.publish("monitor.started", {"run": self.run_name})
        logger.info("[MonitorAgent] run={} log={}", self.run_name, self._jsonl)

    def _on_message(self, msg: AgentMessage) -> None:
        rec = {
            "msg_id": msg.msg_id,
            "ts": msg.ts,
            "sender": msg.sender,
            "topic": msg.topic,
            "payload": _safe_payload(msg.payload),
        }
        self.events.append(rec)
        try:
            with self._jsonl.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
        except Exception as e:
            logger.warning("monitor write failed: {}", e)

        if msg.topic == "monitor.log":
            logger.info("[{}] {}", msg.payload.get("agent"), msg.payload.get("message"))

    def record_health(self, reports: list[dict[str, Any]]) -> None:
        self.health_reports = reports
        self.publish("monitor.health", {"agents": reports})

    def write_summary(self, summary: dict[str, Any]) -> Path:
        path = self.log_dir / f"{self.run_name}_summary.json"
        with path.open("w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False, default=str)
        logger.info("[MonitorAgent] summary → {}", path)
        return path


def _safe_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Drop huge arrays from logs; keep scalars / short lists."""
    out: dict[str, Any] = {}
    for k, v in payload.items():
        if k in ("weights", "scores", "orders", "signals") and isinstance(v, (list, dict)):
            if isinstance(v, list) and len(v) > 20:
                out[k] = f"<list len={len(v)}>"
            elif isinstance(v, dict) and len(v) > 15:
                out[k] = {sk: ("..." if isinstance(sv, (list, dict)) else sv) for sk, sv in list(v.items())[:8]}
            else:
                out[k] = v
        else:
            out[k] = v
    return out
