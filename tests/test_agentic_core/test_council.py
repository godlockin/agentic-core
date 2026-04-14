# tests/test_agentic_core/test_council.py
import pytest
from pathlib import Path
from src.agentic_core.council import (
    TaskAnalysis, TaskComplexity, Council,
    StubGraphBuilder
)
from src.agentic_core.plan import Plan


def test_task_complexity_enum():
    assert TaskComplexity.SIMPLE.value == "simple"
    assert TaskComplexity.MODERATE.value == "moderate"
    assert TaskComplexity.COMPLEX.value == "complex"


def test_task_analysis_fields():
    ta = TaskAnalysis(
        task_description="Analyze a video",
        complexity=TaskComplexity.MODERATE,
        domains=["media", "technology"],
        required_experts=["VideoAnalyst", "TechExpert"],
        constraints={"max_duration_s": 3600},
    )
    assert ta.complexity == TaskComplexity.MODERATE
    assert "media" in ta.domains


def test_stub_graph_builder_generates_plan(tmp_path):
    run_dir = tmp_path / "run_council"
    run_dir.mkdir()
    builder = StubGraphBuilder(run_dir=run_dir)
    analysis = TaskAnalysis(
        task_description="Test task",
        complexity=TaskComplexity.SIMPLE,
        domains=["general"],
        required_experts=["GeneralAnalyst"],
    )
    plan = builder.build(analysis, plan_id="p_test", version=1)
    assert isinstance(plan, Plan)
    assert len(plan.nodes) >= 1
    # Must be executable (no cycles)
    order = plan.topological_order()
    assert len(order) == len(plan.nodes)


def test_council_analyze_returns_task_analysis(tmp_path):
    run_dir = tmp_path / "run_council2"
    run_dir.mkdir()
    council = Council(run_dir=run_dir)
    analysis = council.analyze("Summarize this video transcript")
    assert isinstance(analysis, TaskAnalysis)
    assert analysis.task_description == "Summarize this video transcript"


def test_council_build_initial_plan(tmp_path):
    run_dir = tmp_path / "run_council3"
    run_dir.mkdir()
    council = Council(run_dir=run_dir)
    plan = council.build_initial_plan("Analyze video for insights")
    assert isinstance(plan, Plan)
    assert plan.version == 1
