# tests/test_agentic_core/test_quality.py
import pytest
from src.agentic_core.quality import (
    QualityMetric, QualityGate, RollbackDecision,
    CompletenessMetric, ConfidenceMetric
)


def test_rollback_decision_enum():
    assert RollbackDecision.CONTINUE.value == "continue"
    assert RollbackDecision.REVISE.value == "revise"
    assert RollbackDecision.ROLLBACK.value == "rollback"
    assert RollbackDecision.ABORT.value == "abort"


def test_completeness_metric():
    m = CompletenessMetric(required_keys=["title", "summary"])
    score = m.score({"title": "X", "summary": "Y", "extra": "Z"})
    assert score == 1.0

    score_missing = m.score({"title": "X"})
    assert score_missing == 0.5


def test_confidence_metric():
    m = ConfidenceMetric()
    assert m.score({"confidence": 0.9}) == 0.9
    assert m.score({"confidence": 0.3}) == 0.3
    assert m.score({}) == 0.5  # default when key missing


def test_quality_gate_pass():
    gate = QualityGate(
        metrics=[CompletenessMetric(required_keys=["a", "b"])],
        threshold=0.7
    )
    decision, score = gate.evaluate({"a": 1, "b": 2})
    assert decision == RollbackDecision.CONTINUE
    assert score == 1.0


def test_quality_gate_revise():
    gate = QualityGate(
        metrics=[CompletenessMetric(required_keys=["a", "b", "c"])],
        threshold=0.7
    )
    decision, score = gate.evaluate({"a": 1})   # 1/3 = 0.33
    assert decision == RollbackDecision.REVISE
    assert score < 0.7


def test_quality_gate_abort_on_budget():
    gate = QualityGate(metrics=[], threshold=0.7)
    decision, score = gate.evaluate({}, budget_exceeded=True)
    assert decision == RollbackDecision.ABORT


def test_quality_gate_rollback_on_regression():
    gate = QualityGate(
        metrics=[CompletenessMetric(required_keys=["a"])],
        threshold=0.7
    )
    # Even though score=1.0 would CONTINUE, regression flag forces ROLLBACK
    decision, score = gate.evaluate({"a": 1}, regression_detected=True)
    assert decision == RollbackDecision.ROLLBACK
