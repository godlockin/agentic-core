# src/agentic_core/council.py
"""
Council: committee protocol for task analysis and dynamic graph generation.

Phase 1: StubGraphBuilder generates deterministic plans (no LLM).
Phase 2: LLMGraphBuilder replaces stub with actual LLM calls.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

from .plan import EdgeMode, Plan, PlanEdge, PlanNode
from .retrospective import Retrospective


class TaskComplexity(Enum):
    SIMPLE = "simple"  # 1-3 nodes, serial
    MODERATE = "moderate"  # 4-8 nodes, some parallel
    COMPLEX = "complex"  # 8+ nodes, subgraphs, deep nesting


@dataclass
class TaskAnalysis:
    task_description: str
    complexity: TaskComplexity
    domains: list[str] = field(default_factory=list)
    required_experts: list[str] = field(default_factory=list)
    constraints: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)


class StubGraphBuilder:
    """
    Deterministic plan builder — no LLM. Used for testing and bootstrap.
    Generates a minimal linear plan: analyze -> synthesize -> report.
    """

    def __init__(self, run_dir: Path):
        self.run_dir = run_dir

    def build(self, analysis: TaskAnalysis, plan_id: str, version: int = 1) -> Plan:
        """Build a minimal plan from TaskAnalysis."""
        nodes: dict[str, PlanNode] = {}
        edges: list[PlanEdge] = []

        # Always: analyze node
        nodes["n_analyze"] = PlanNode(
            id="n_analyze", name="analyze", type="agent", config={"task": analysis.task_description}
        )

        if analysis.complexity == TaskComplexity.SIMPLE:
            # analyze -> report
            nodes["n_report"] = PlanNode(id="n_report", name="report", type="tool")
            edges = [
                PlanEdge(frm="__start__", to="n_analyze", mode=EdgeMode.SERIAL),
                PlanEdge(frm="n_analyze", to="n_report", mode=EdgeMode.SERIAL),
                PlanEdge(frm="n_report", to="__end__", mode=EdgeMode.SERIAL),
            ]
        else:
            # analyze -> [expert nodes in parallel] -> synthesize -> report
            expert_ids = []
            for i, expert in enumerate(analysis.required_experts[:4]):  # cap at 4
                nid = f"n_expert_{i}"
                nodes[nid] = PlanNode(
                    id=nid, name=expert, type="agent", config={"expert_role": expert}
                )
                expert_ids.append(nid)

            if not expert_ids:
                expert_ids = ["n_analyze"]  # fallback

            nodes["n_synthesize"] = PlanNode(id="n_synthesize", name="synthesize", type="agent")
            nodes["n_report"] = PlanNode(id="n_report", name="report", type="tool")

            edges = [PlanEdge(frm="__start__", to="n_analyze", mode=EdgeMode.SERIAL)]
            for eid in expert_ids:
                edges.append(PlanEdge(frm="n_analyze", to=eid, mode=EdgeMode.PARALLEL))
            edges.append(PlanEdge(frm=expert_ids, to="n_synthesize", mode=EdgeMode.JOIN))
            edges.append(PlanEdge(frm="n_synthesize", to="n_report", mode=EdgeMode.SERIAL))
            edges.append(PlanEdge(frm="n_report", to="__end__", mode=EdgeMode.SERIAL))

        return Plan(
            id=plan_id,
            run_dir=self.run_dir,
            nodes=nodes,
            edges=edges,
            version=version,
            created_by="stub_council",
        )


class Council:
    """
    Entry point for the committee protocol.

    Phase 1: uses StubGraphBuilder.
    Phase 2: swap in LLMGraphBuilder by passing graph_builder= kwarg.
    """

    def __init__(
        self,
        run_dir: Path,
        graph_builder: Any | None = None,
        retrospective: Retrospective | None = None,
    ):
        self.run_dir = run_dir
        self._builder = graph_builder or StubGraphBuilder(run_dir=run_dir)
        self._plan_counter = 0
        # Retrospective: inject historical lessons as constraints during analyze()
        self._retrospective = retrospective or Retrospective(run_dir=run_dir)

    def analyze(self, task_description: str, inject_lessons: bool = True) -> TaskAnalysis:
        """
        Analyse task and return TaskAnalysis.
        Analyse task and return TaskAnalysis.
        Phase 1: heuristic complexity detection (word count + keywords).
        If inject_lessons=True, loads historical lessons from Retrospective
        and appends them to TaskAnalysis.constraints for downstream use.
        """
        words = task_description.lower().split()
        n = len(words)

        # Heuristic complexity
        complex_keywords = {"analyze", "compare", "evaluate", "synthesize", "critique", "optimize"}
        hits = sum(1 for w in words if w in complex_keywords)

        if n < 10 and hits == 0:
            complexity = TaskComplexity.SIMPLE
        elif n < 30 or hits < 2:
            complexity = TaskComplexity.MODERATE
        else:
            complexity = TaskComplexity.COMPLEX

        constraints: dict[str, Any] = {}

        # Inject historical lessons as constraints (Phase 1: text block)
        if inject_lessons and self._retrospective:
            lessons_text = self._retrospective.format_for_council()
            if lessons_text:
                constraints["historical_lessons"] = lessons_text

        return TaskAnalysis(
            task_description=task_description,
            complexity=complexity,
            domains=["general"],
            required_experts=["GeneralAnalyst"],
            constraints=constraints,
        )

    def build_initial_plan(self, task_description: str, inject_lessons: bool = True) -> Plan:
        self._plan_counter += 1
        analysis = self.analyze(task_description, inject_lessons=inject_lessons)
        plan_id = f"p_{self._plan_counter:03d}"
        return self._builder.build(analysis, plan_id=plan_id, version=1)

    def revise_plan(self, current_plan: Plan, feedback: dict[str, Any]) -> Plan:
        """
        Generate revised plan based on quality feedback.
        Phase 1: bump version + re-analyse same task.
        Phase 2: LLM-driven diff generation.
        """
        analysis = self.analyze(
            current_plan.nodes.get("n_analyze", list(current_plan.nodes.values())[0]).config.get(
                "task", "revise task"
            )
        )

        new_plan = self._builder.build(
            analysis,
            plan_id=current_plan.id,
            version=current_plan.version + 1,
        )
        new_plan.parent_version = current_plan.version
        return new_plan
