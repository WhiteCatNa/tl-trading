"""Multi-agent protocol, messages, and lightweight in-process bus."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Callable
from uuid import uuid4

import numpy as np


class AgentRole(str, Enum):
    ORCHESTRATOR = "orchestrator"
    DATA = "data"
    FEATURE = "feature"
    MOMENTUM = "momentum"
    MEAN_REVERSION = "mean_reversion"
    FUNDING = "funding"
    VOLATILITY = "volatility"
    QUALITY = "quality"
    RL = "rl"
    META = "meta"
    RISK = "risk"
    EXECUTION = "execution"
    MONITOR = "monitor"


@dataclass
class AgentMessage:
    """Envelope for inter-agent communication."""

    sender: str
    topic: str
    payload: dict[str, Any] = field(default_factory=dict)
    msg_id: str = field(default_factory=lambda: uuid4().hex[:12])
    ts: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    correlation_id: str | None = None


@dataclass
class SignalPacket:
    """Standard strategy output at one bar."""

    agent: str
    scores: np.ndarray  # (N,) raw scores before projection
    weights: np.ndarray  # (N,) market-neutral projected weights
    confidence: float = 1.0
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "agent": self.agent,
            "scores": self.scores.tolist(),
            "weights": self.weights.tolist(),
            "confidence": float(self.confidence),
            "meta": self.meta,
        }


@dataclass
class PortfolioDecision:
    """Final portfolio target after meta + risk."""

    weights: np.ndarray
    gross: float
    net: float
    allowed: bool
    reasons: list[str] = field(default_factory=list)
    agent_weights: dict[str, float] = field(default_factory=dict)
    signals: dict[str, Any] = field(default_factory=dict)
    risk_scale: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "weights": self.weights.tolist(),
            "gross": float(self.gross),
            "net": float(self.net),
            "allowed": self.allowed,
            "reasons": list(self.reasons),
            "agent_weights": dict(self.agent_weights),
            "risk_scale": float(self.risk_scale),
            "signals": self.signals,
        }


class MessageBus:
    """Simple pub/sub bus (in-process, synchronous)."""

    def __init__(self) -> None:
        self._subs: dict[str, list[Callable[[AgentMessage], None]]] = {}
        self.history: list[AgentMessage] = []
        self.max_history = 5000

    def subscribe(self, topic: str, handler: Callable[[AgentMessage], None]) -> None:
        self._subs.setdefault(topic, []).append(handler)

    def publish(self, msg: AgentMessage) -> None:
        self.history.append(msg)
        if len(self.history) > self.max_history:
            self.history = self.history[-self.max_history :]
        for handler in self._subs.get(msg.topic, []):
            handler(msg)
        for handler in self._subs.get("*", []):
            handler(msg)

    def clear(self) -> None:
        self.history.clear()


class BaseAgent(ABC):
    """All agents share name/role + bus publish helper."""

    role: AgentRole = AgentRole.ORCHESTRATOR

    def __init__(self, name: str | None = None, bus: MessageBus | None = None) -> None:
        self.name = name or self.role.value
        self.bus = bus
        self.enabled = True

    def publish(self, topic: str, payload: dict[str, Any], correlation_id: str | None = None) -> None:
        if self.bus is None:
            return
        self.bus.publish(
            AgentMessage(
                sender=self.name,
                topic=topic,
                payload=payload,
                correlation_id=correlation_id,
            )
        )

    def log(self, level: str, message: str, **kwargs: Any) -> None:
        self.publish(
            "monitor.log",
            {"level": level, "message": message, "agent": self.name, **kwargs},
        )

    @abstractmethod
    def setup(self, context: dict[str, Any]) -> None:
        """Called once before the run loop with shared context."""

    def health(self) -> dict[str, Any]:
        return {"agent": self.name, "role": self.role.value, "enabled": self.enabled, "ok": True}
