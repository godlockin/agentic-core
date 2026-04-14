# src/agentic_core/quality.py
"""
QualityGate: evaluates node/plan results and decides continue/revise/rollback/abort.
QualityMetric: pluggable scorer — subclass and override score().
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class RollbackDecision(Enum):
    CONTINUE = "continue"  # quality OK, keep going
    REVISE = "revise"  # quality low, ask council to revise plan
    ROLLBACK = "rollback"  # regression detected, roll back to best
    ABORT = "abort"  # budget exhausted, return best result now


class QualityMetric(ABC):
    """Pluggable scoring function. Returns 0.0–1.0."""

    @abstractmethod
    def score(self, data: Any) -> float: ...

    @property
    def weight(self) -> float:
        return 1.0


@dataclass
class CompletenessMetric(QualityMetric):
    """Fraction of required_keys present in data dict."""

    required_keys: list[str] = field(default_factory=list)

    def score(self, data: Any) -> float:
        if not self.required_keys:
            return 1.0
        if not isinstance(data, dict):
            return 0.0
        present = sum(1 for k in self.required_keys if k in data and data[k] is not None)
        return present / len(self.required_keys)


@dataclass
class ConfidenceMetric(QualityMetric):
    """Reads data['confidence'] if present, else returns default."""

    key: str = "confidence"
    default: float = 0.5

    def score(self, data: Any) -> float:
        if isinstance(data, dict):
            val = data.get(self.key)
            if val is not None:
                return float(max(0.0, min(1.0, val)))
        return self.default


@dataclass
class VetoMetric(QualityMetric):
    """Returns 0.0 if data['veto'] is True (critic veto pattern)."""

    veto_key: str = "veto"

    def score(self, data: Any) -> float:
        if isinstance(data, dict) and data.get(self.veto_key):
            return 0.0
        return 1.0


class QualityGate:
    """
    Aggregates multiple metrics → weighted average → RollbackDecision.

    Priority (highest wins):
        ABORT    — budget exhausted
        ROLLBACK — regression_detected flag
        REVISE   — score < threshold
        CONTINUE — score >= threshold
    """

    def __init__(self, metrics: list[QualityMetric], threshold: float = 0.8):
        self.metrics = metrics
        self.threshold = threshold

    def evaluate(
        self,
        data: Any,
        budget_exceeded: bool = False,
        regression_detected: bool = False,
    ) -> tuple[RollbackDecision, float]:
        # Budget hard stop
        if budget_exceeded:
            return RollbackDecision.ABORT, 0.0

        # Compute weighted score
        score = self._compute_score(data)

        # Regression beats everything except budget
        if regression_detected:
            return RollbackDecision.ROLLBACK, score

        if score >= self.threshold:
            return RollbackDecision.CONTINUE, score
        else:
            return RollbackDecision.REVISE, score

    def _compute_score(self, data: Any) -> float:
        if not self.metrics:
            return 1.0
        total_weight = sum(m.weight for m in self.metrics)
        if total_weight == 0:
            return 1.0
        weighted = sum(m.score(data) * m.weight for m in self.metrics)
        return round(weighted / total_weight, 4)
