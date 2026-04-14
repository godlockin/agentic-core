# tests/test_agentic_core/test_executor.py
import asyncio
import pytest
from pathlib import Path
from src.agentic_core.node import ToolNode, NodeContext, NodeResult, CostEstimate
from src.agentic_core.plan import Plan, PlanNode, PlanEdge, EdgeMode, PlanVersionTree, CheckpointStore
from src.agentic_core.quality import QualityGate, CompletenessMetric
from src.agentic_core.executor import Executor, ExecutionResult


@pytest.fixture
def tmp_run(tmp_path):
    return tmp_path / "run_exec_test"


def make_linear_plan(run_dir: Path):
    """n1 -> n2 plan with real ToolNodes."""
    results = {}

    def n1_fn(ctx: NodeContext) -> NodeResult:
        results["n1"] = True
        return NodeResult(data={"step": 1}, quality_score=0.9, cost=CostEstimate(tokens=10))

    def n2_fn(ctx: NodeContext) -> NodeResult:
        results["n2"] = True
        return NodeResult(data={"step": 2, "complete": True}, quality_score=0.95, cost=CostEstimate(tokens=5))

    nodes = {
        "n1": PlanNode(id="n1", name="step1", type="tool"),
        "n2": PlanNode(id="n2", name="step2", type="tool"),
    }
    edges = [
        PlanEdge(frm="__start__", to="n1", mode=EdgeMode.SERIAL),
        PlanEdge(frm="n1", to="n2", mode=EdgeMode.SERIAL),
        PlanEdge(frm="n2", to="__end__", mode=EdgeMode.SERIAL),
    ]
    plan = Plan(id="p_exec", run_dir=run_dir, nodes=nodes, edges=edges)
    node_map = {
        "n1": ToolNode(id="n1", name="step1", fn=n1_fn),
        "n2": ToolNode(id="n2", name="step2", fn=n2_fn),
    }
    return plan, node_map, results


def test_executor_runs_linear_plan(tmp_run):
    tmp_run.mkdir(parents=True)
    plan, node_map, results = make_linear_plan(tmp_run)
    gate = QualityGate(metrics=[CompletenessMetric(required_keys=["complete"])], threshold=0.7)
    tree = PlanVersionTree(run_dir=tmp_run)
    store = CheckpointStore(run_dir=tmp_run)

    exec_ = Executor(node_map=node_map, quality_gate=gate, version_tree=tree, checkpoint_store=store)
    result: ExecutionResult = asyncio.run(exec_.run(plan, version="v1"))

    assert result.success
    assert results["n1"] is True
    assert results["n2"] is True
    assert result.final_score >= 0.7


def test_executor_saves_checkpoints(tmp_run):
    tmp_run.mkdir(parents=True)
    plan, node_map, _ = make_linear_plan(tmp_run)
    gate = QualityGate(metrics=[], threshold=0.0)
    tree = PlanVersionTree(run_dir=tmp_run)
    store = CheckpointStore(run_dir=tmp_run)

    exec_ = Executor(node_map=node_map, quality_gate=gate, version_tree=tree, checkpoint_store=store)
    asyncio.run(exec_.run(plan, version="v1"))

    assert store.exists("v1", "n2")


def test_executor_resumes_from_checkpoint(tmp_run):
    tmp_run.mkdir(parents=True)
    plan, node_map, results = make_linear_plan(tmp_run)
    gate = QualityGate(metrics=[], threshold=0.0)
    tree = PlanVersionTree(run_dir=tmp_run)
    store = CheckpointStore(run_dir=tmp_run)

    # Pre-save n1 checkpoint so it should be skipped
    store.save("v1", "n1", {"node_id": "n1", "result": {"step": 1}, "status": "completed"})

    exec_ = Executor(node_map=node_map, quality_gate=gate, version_tree=tree, checkpoint_store=store)
    asyncio.run(exec_.run(plan, version="v1"))

    # n1 was skipped (checkpoint existed), n2 ran
    assert "n1" not in results
    assert results.get("n2") is True
