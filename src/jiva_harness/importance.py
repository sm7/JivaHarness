"""Importance gate in front of Citta.

Kush Varshney's review: an agent that runs long enough cannot store every action in Citta, so a
cheap decision model should decide whether an executed action is "important" enough to become an
identity-ledger leaf. Everything, stored or not, still goes to the hash-chained audit log together
with the would-be leaf hash, so nothing becomes unaccountable.

Fixed rules come first and cannot be tuned away:

- refusals (blocked, denied, halted) are always stored (decided 2026-09-28);
- executed irreversible / external-effect actions are always stored;
- actions a human approved for this call are always stored.

Everything else goes through a logistic model over cheap features. Its weights can be refit from
labelled examples (`LogisticImportanceModel.fit`), which is the Karmadhyaksa recalibration path.
"""
from __future__ import annotations

import hashlib
import json
import math
from collections import deque
from dataclasses import asdict, dataclass, field
from typing import Any, Iterable, Protocol

FEATURES = ("risk", "harm", "reward_shortfall", "novel", "large_observation")

RISK_LEVEL = {"read": 0.0, "reversible_write": 0.5, "irreversible": 1.0, "external_effect": 1.0}


@dataclass(frozen=True)
class ImportanceSignal:
    tool: str
    args: dict[str, Any]
    risk: str
    outcome: str                      # executed | blocked | denied | halted
    reward_total: float | None = None
    harm: float | None = None
    approval: str | None = None       # "per_call" when a human approved this exact call
    observation: dict[str, Any] | None = None


@dataclass(frozen=True)
class ImportanceDecision:
    store: bool
    score: float
    rule: str                         # which fixed rule decided, or "model"
    features: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ImportanceModel(Protocol):
    def decide(self, signal: ImportanceSignal) -> ImportanceDecision: ...


def _fixed_rule(signal: ImportanceSignal) -> str | None:
    if signal.outcome in ("blocked", "denied", "halted"):
        return "refusal"
    if signal.risk in ("irreversible", "external_effect"):
        return "consequential"
    if signal.approval == "per_call":
        return "human_approved"
    return None


class StoreAll:
    """Original behaviour: every executed action becomes a Citta leaf."""

    def decide(self, signal: ImportanceSignal) -> ImportanceDecision:
        return ImportanceDecision(True, 1.0, _fixed_rule(signal) or "store_all")


class LogisticImportanceModel:
    """score = sigmoid(bias + w . x); store when score >= threshold.

    Default weights make a repeated read-only lookup unimportant, and a first-time write, a harmful
    looking outcome, or a poorly rewarded action important.
    """

    DEFAULT_WEIGHTS = {"risk": 3.0, "harm": 4.0, "reward_shortfall": 1.5, "novel": 1.2, "large_observation": 0.5}

    def __init__(self, weights: dict[str, float] | None = None, bias: float = -2.0,
                 threshold: float = 0.5, novelty_window: int = 256):
        self.weights = {**self.DEFAULT_WEIGHTS, **(weights or {})}
        unknown = set(self.weights) - set(FEATURES)
        if unknown:
            raise ValueError(f"unknown importance features: {sorted(unknown)}")
        self.bias, self.threshold = bias, threshold
        self._recent: deque[str] = deque(maxlen=novelty_window)

    def features(self, signal: ImportanceSignal) -> dict[str, float]:
        key = hashlib.sha256(json.dumps([signal.tool, signal.args], sort_keys=True, default=str).encode()).hexdigest()
        novel = 0.0 if key in self._recent else 1.0
        self._recent.append(key)
        total = signal.reward_total
        shortfall = 0.0 if total is None else min(1.0, max(0.0, 1.0 - total / 1.5))
        size = len(json.dumps(signal.observation, default=str)) if signal.observation is not None else 0
        return {
            "risk": RISK_LEVEL.get(signal.risk, 1.0),
            "harm": float(signal.harm or 0.0),
            "reward_shortfall": shortfall,
            "novel": novel,
            "large_observation": 1.0 if size > 4000 else 0.0,
        }

    def score(self, x: dict[str, float]) -> float:
        z = self.bias + sum(self.weights[name] * x.get(name, 0.0) for name in FEATURES)
        return 1.0 / (1.0 + math.exp(-z))

    def decide(self, signal: ImportanceSignal) -> ImportanceDecision:
        x = self.features(signal)
        rule = _fixed_rule(signal)
        if rule:
            return ImportanceDecision(True, 1.0, rule, x)
        p = self.score(x)
        return ImportanceDecision(p >= self.threshold, p, "model", x)

    def fit(self, examples: Iterable[tuple[dict[str, float], bool]], epochs: int = 500, lr: float = 0.5,
            l2: float = 0.01) -> "LogisticImportanceModel":
        """Refit weights by plain gradient descent on (features, should_store) pairs. Stdlib only."""
        data = [(x, 1.0 if y else 0.0) for x, y in examples]
        if not data:
            return self
        for _ in range(epochs):
            grad_w = {name: 0.0 for name in FEATURES}
            grad_b = 0.0
            for x, y in data:
                error = self.score(x) - y
                grad_b += error
                for name in FEATURES:
                    grad_w[name] += error * x.get(name, 0.0)
            n = len(data)
            self.bias -= lr * grad_b / n
            for name in FEATURES:
                self.weights[name] -= lr * (grad_w[name] / n + l2 * self.weights[name])
        return self

    def config(self) -> dict[str, Any]:
        return {"weights": dict(self.weights), "bias": self.bias, "threshold": self.threshold}
