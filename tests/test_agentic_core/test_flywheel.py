# tests/test_agentic_core/test_flywheel.py
"""
End-to-end flywheel test:
  Council.analyze -> build_initial_plan -> Executor.run
  -> QualityGate -> revise_plan -> Executor.run again
  -> PlanVersionTree tracks versions, selects best
"""
import asyncio
import pytest
from pathlib import Path
from src.agentic_core.council import Council
from src.agentic_core.executor import Executor
from src.agentic_core.node import ToolNode, NodeContext, NodeResult, CostEstimate
from src.agentic_core.plan import PlanVersionTree, CheckpointStore
from src.agentic_core.quality import QualityGate, CompletenessMetric


@pytest.fixture
def run_dir(tmp_path):
    d = tmp_path / "flywheel_run"
    d.mkdir()
    return d


def make_node_map_for_plan(plan, quality_score: float = 0.9):
    """Auto-generate stub ToolNodes for all nodes in a plan."""
    node_map = {}
    for nid, pnode in plan.nodes.items():
        def make_fn(score=quality_score, node_id=nid):
            def fn(ctx: NodeContext) -> NodeResult:
                return NodeResult(
                    data={"node_id": node_id, "done": True},
                    quality_score=score,
                    cost=CostEstimate(tokens=100)
                )
            return fn
        node_map[nid] = ToolNode(id=nid, name=pnode.name, fn=make_fn())
    return node_map


def test_flywheel_single_iteration(run_dir):
    council = Council(run_dir=run_dir)
    tree = PlanVersionTree(run_dir=run_dir)
    store = CheckpointStore(run_dir=run_dir)
    gate = QualityGate(metrics=[CompletenessMetric(required_keys=["done"])], threshold=0.7)

    plan = council.build_initial_plan("Analyze video for viral clips")
    node_map = make_node_map_for_plan(plan, quality_score=0.9)

    exec_ = Executor(node_map=node_map, quality_gate=gate,
                     version_tree=tree, checkpoint_store=store)
    result = asyncio.run(exec_.run(plan, version="v1"))

    tree.commit("v1", plan_ref="plans/v1.json", score=result.final_score)

    assert result.success
    assert tree.best == "v1"
    assert tree.current == "v1"


def test_flywheel_two_iterations_best_wins(run_dir):
    council = Council(run_dir=run_dir)
    tree = PlanVersionTree(run_dir=run_dir)
    store = CheckpointStore(run_dir=run_dir)
    gate = QualityGate(metrics=[], threshold=0.5)

    # v1 — good quality
    plan_v1 = council.build_initial_plan("Analyze video")
    exec_v1 = Executor(node_map=make_node_map_for_plan(plan_v1, 0.85),
                       quality_gate=gate, version_tree=tree, checkpoint_store=store)
    r1 = asyncio.run(exec_v1.run(plan_v1, version="v1"))
    tree.commit("v1", plan_ref="plans/v1.json", score=0.85)

    # v2 — worse quality (regression)
    plan_v2 = council.revise_plan(plan_v1, feedback={"score": 0.85})
    exec_v2 = Executor(node_map=make_node_map_for_plan(plan_v2, 0.60),
                       quality_gate=gate, version_tree=tree, checkpoint_store=store)
    r2 = asyncio.run(exec_v2.run(plan_v2, version="v2"))
    tree.commit("v2", plan_ref="plans/v2.json", score=0.60, parent="v1")

    # Best should still be v1
    assert tree.best == "v1"
    # Rollback correctly identifies regression
    assert tree.should_rollback(0.60)


def test_flywheel_version_tree_persists(run_dir):
    council = Council(run_dir=run_dir)
    tree = PlanVersionTree(run_dir=run_dir)
    store = CheckpointStore(run_dir=run_dir)
    gate = QualityGate(metrics=[], threshold=0.5)

    plan = council.build_initial_plan("Test task")
    exec_ = Executor(node_map=make_node_map_for_plan(plan, 0.75),
                     quality_gate=gate, version_tree=tree, checkpoint_store=store)
    asyncio.run(exec_.run(plan, version="v1"))
    tree.commit("v1", plan_ref="plans/v1.json", score=0.75)

    # Reload tree from disk
    tree2 = PlanVersionTree(run_dir=run_dir)
    assert "v1" in tree2.versions
    # versions stores dicts, not objects — use dict access
    assert tree2.versions["v1"]["score"] == 0.75
