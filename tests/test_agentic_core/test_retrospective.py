"""
Tests for Retrospective: post-execution lessons-learned mechanism.
"""

import json
import tempfile
from pathlib import Path

import pytest

from agentic_core.executor import ExecutionResult
from agentic_core.node import CostEstimate, NodeResult
from agentic_core.quality import RollbackDecision
from agentic_core.retrospective import LessonEntry, LessonsStore, Retrospective


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _ok_result(**overrides) -> ExecutionResult:
    base = dict(
        success=True,
        final_score=0.9,
        decision=RollbackDecision.CONTINUE,
        node_results={},
        total_cost=CostEstimate(tokens=1000),
    )
    base.update(overrides)
    return ExecutionResult(**base)


def _failed_node_result() -> NodeResult:
    return NodeResult(data={}, quality_score=0.0, cost=CostEstimate(), error="boom")


def _low_quality_node_result() -> NodeResult:
    return NodeResult(data={}, quality_score=0.4, cost=CostEstimate())


# ---------------------------------------------------------------------------
# LessonsStore
# ---------------------------------------------------------------------------

class TestLessonsStore:
    def test_load_empty(self, tmp_path):
        store = LessonsStore(tmp_path)
        assert store.load() == []

    def test_save_and_load(self, tmp_path):
        store = LessonsStore(tmp_path)
        lesson = LessonEntry(
            timestamp="2026-01-01T00:00:00+00:00",
            run_id="r1",
            node_id="n1",
            failure_type="node_failed",
            root_cause="exploded",
            prevention_rule="add guard",
        )
        store.save([lesson])
        loaded = store.load()
        assert len(loaded) == 1
        assert loaded[0].node_id == "n1"
        assert loaded[0].failure_type == "node_failed"

    def test_append_adds_to_existing(self, tmp_path):
        store = LessonsStore(tmp_path)
        e1 = LessonEntry("t", "r1", "n1", "node_failed", "cause1", "rule1")
        e2 = LessonEntry("t", "r1", "n2", "quality_low", "cause2", "rule2")
        store.save([e1])
        store.append([e2])
        loaded = store.load()
        assert len(loaded) == 2

    def test_load_recent_returns_last_n(self, tmp_path):
        store = LessonsStore(tmp_path)
        lessons = [
            LessonEntry("t", "r1", f"n{i}", "node_failed", "c", "r")
            for i in range(20)
        ]
        store.save(lessons)
        recent = store.load_recent(5)
        assert len(recent) == 5
        assert recent[-1].node_id == "n19"

    def test_corrupt_file_returns_empty(self, tmp_path):
        store = LessonsStore(tmp_path)
        store.path.write_text("not json", encoding="utf-8")
        assert store.load() == []


# ---------------------------------------------------------------------------
# Retrospective.analyse — rule-based extraction
# ---------------------------------------------------------------------------

class TestRetrospectiveAnalyse:
    def test_no_lessons_for_clean_run(self, tmp_path):
        retro = Retrospective(run_dir=tmp_path)
        result = _ok_result()
        lessons = retro.analyse(result, run_id="r1")
        assert lessons == []

    def test_failed_node_produces_lesson(self, tmp_path):
        retro = Retrospective(run_dir=tmp_path)
        result = _ok_result(
            success=False,
            node_results={"n_analyze": _failed_node_result()},
        )
        lessons = retro.analyse(result, run_id="r1")
        assert any(e.failure_type == "node_failed" for e in lessons)
        assert any(e.node_id == "n_analyze" for e in lessons)

    def test_low_quality_node_produces_lesson(self, tmp_path):
        retro = Retrospective(run_dir=tmp_path)
        result = _ok_result(node_results={"n_report": _low_quality_node_result()})
        lessons = retro.analyse(result, run_id="r1")
        assert any(e.failure_type == "quality_low" for e in lessons)

    def test_rollback_decision_produces_lesson(self, tmp_path):
        retro = Retrospective(run_dir=tmp_path)
        result = _ok_result(
            success=False,
            final_score=0.3,
            decision=RollbackDecision.ROLLBACK,
        )
        lessons = retro.analyse(result, run_id="r1")
        assert any(e.failure_type == "rollback" for e in lessons)

    def test_abort_decision_produces_lesson(self, tmp_path):
        retro = Retrospective(run_dir=tmp_path)
        result = _ok_result(
            success=False,
            final_score=0.0,
            decision=RollbackDecision.ABORT,
            error="budget gone",
        )
        lessons = retro.analyse(result, run_id="r1")
        assert any(e.failure_type == "abort" for e in lessons)

    def test_high_token_usage_produces_budget_lesson(self, tmp_path):
        retro = Retrospective(run_dir=tmp_path)
        result = _ok_result(total_cost=CostEstimate(tokens=450_000))
        lessons = retro.analyse(result, run_id="r1")
        assert any(e.failure_type == "budget" for e in lessons)

    def test_normal_token_usage_no_budget_lesson(self, tmp_path):
        retro = Retrospective(run_dir=tmp_path)
        result = _ok_result(total_cost=CostEstimate(tokens=10_000))
        lessons = retro.analyse(result, run_id="r1")
        assert not any(e.failure_type == "budget" for e in lessons)


# ---------------------------------------------------------------------------
# Retrospective.run (analyse + persist)
# ---------------------------------------------------------------------------

class TestRetrospectiveRun:
    def test_run_persists_lessons(self, tmp_path):
        retro = Retrospective(run_dir=tmp_path)
        result = _ok_result(
            success=False,
            node_results={"n_x": _failed_node_result()},
        )
        lessons = retro.run(result, run_id="r1")
        assert len(lessons) > 0
        # Verify persistence
        loaded = retro.store.load()
        assert len(loaded) == len(lessons)

    def test_run_no_lessons_nothing_saved(self, tmp_path):
        retro = Retrospective(run_dir=tmp_path)
        retro.run(_ok_result(), run_id="r1")
        assert not (tmp_path / "lessons.json").exists()

    def test_run_accumulates_across_runs(self, tmp_path):
        retro = Retrospective(run_dir=tmp_path)
        result = _ok_result(node_results={"n_a": _failed_node_result()})
        retro.run(result, run_id="r1")
        retro.run(result, run_id="r2")
        loaded = retro.store.load()
        assert len(loaded) == 2


# ---------------------------------------------------------------------------
# format_for_council
# ---------------------------------------------------------------------------

class TestFormatForCouncil:
    def test_empty_when_no_lessons(self, tmp_path):
        retro = Retrospective(run_dir=tmp_path)
        assert retro.format_for_council() == ""

    def test_format_contains_lesson_data(self, tmp_path):
        retro = Retrospective(run_dir=tmp_path)
        result = _ok_result(node_results={"n_fail": _failed_node_result()})
        retro.run(result, run_id="r1")
        text = retro.format_for_council()
        assert "Historical Lessons" in text
        assert "node_failed" in text
        assert "n_fail" in text


# ---------------------------------------------------------------------------
# Council integration: lessons injected as constraints
# ---------------------------------------------------------------------------

class TestCouncilLessonsIntegration:
    def test_council_has_no_lessons_by_default(self, tmp_path):
        from agentic_core.council import Council
        council = Council(run_dir=tmp_path)
        analysis = council.analyze("analyze this task")
        # No lessons yet — constraints should be empty
        assert "historical_lessons" not in analysis.constraints

    def test_council_injects_lessons_after_failures(self, tmp_path):
        from agentic_core.council import Council
        # Pre-populate lessons
        retro = Retrospective(run_dir=tmp_path)
        result = _ok_result(node_results={"n_x": _failed_node_result()})
        retro.run(result, run_id="r1")

        # Council uses same run_dir → picks up lessons
        council = Council(run_dir=tmp_path, retrospective=retro)
        analysis = council.analyze("analyze and evaluate this task")
        assert "historical_lessons" in analysis.constraints
        assert "node_failed" in analysis.constraints["historical_lessons"]

    def test_council_inject_lessons_false_skips(self, tmp_path):
        from agentic_core.council import Council
        retro = Retrospective(run_dir=tmp_path)
        result = _ok_result(node_results={"n_x": _failed_node_result()})
        retro.run(result, run_id="r1")

        council = Council(run_dir=tmp_path, retrospective=retro)
        analysis = council.analyze("analyze task", inject_lessons=False)
        assert "historical_lessons" not in analysis.constraints
