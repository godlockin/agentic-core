# tests/test_agentic_core/test_plan.py
import json
import pytest
import tempfile
from pathlib import Path
from src.agentic_core.plan import (
    Plan, PlanEdge, EdgeMode, PlanNode,
    PlanVersionTree, CheckpointStore
)


@pytest.fixture
def tmp_run_dir(tmp_path):
    return tmp_path / "run_test"


def make_simple_plan(run_dir: Path) -> Plan:
    """Helper: linear n1 -> n2 plan."""
    nodes = {
        "n1": PlanNode(id="n1", name="step1", type="tool"),
        "n2": PlanNode(id="n2", name="step2", type="tool"),
    }
    edges = [
        PlanEdge(frm="__start__", to="n1", mode=EdgeMode.SERIAL),
        PlanEdge(frm="n1", to="n2", mode=EdgeMode.SERIAL),
        PlanEdge(frm="n2", to="__end__", mode=EdgeMode.SERIAL),
    ]
    return Plan(id="p1", run_dir=run_dir, nodes=nodes, edges=edges)


def test_plan_topological_order(tmp_run_dir):
    plan = make_simple_plan(tmp_run_dir)
    order = plan.topological_order()
    assert order.index("n1") < order.index("n2")


def test_plan_detects_cycle(tmp_run_dir):
    nodes = {
        "n1": PlanNode(id="n1", name="a", type="tool"),
        "n2": PlanNode(id="n2", name="b", type="tool"),
    }
    edges = [
        PlanEdge(frm="n1", to="n2", mode=EdgeMode.SERIAL),
        PlanEdge(frm="n2", to="n1", mode=EdgeMode.SERIAL),  # cycle!
    ]
    plan = Plan(id="p_cycle", run_dir=tmp_run_dir, nodes=nodes, edges=edges)
    with pytest.raises(ValueError, match="cycle"):
        plan.topological_order()


def test_plan_serialise_roundtrip(tmp_run_dir):
    plan = make_simple_plan(tmp_run_dir)
    d = plan.to_dict()
    assert d["id"] == "p1"
    assert "n1" in d["nodes"]
    assert len(d["edges"]) == 3


def test_plan_save_load(tmp_run_dir):
    tmp_run_dir.mkdir(parents=True)
    plan = make_simple_plan(tmp_run_dir)
    path = plan.save()
    loaded = Plan.load(path, run_dir=tmp_run_dir)
    assert loaded.id == plan.id
    assert set(loaded.nodes.keys()) == {"n1", "n2"}


def test_version_tree_commit_and_best(tmp_run_dir):
    tmp_run_dir.mkdir(parents=True)
    tree = PlanVersionTree(run_dir=tmp_run_dir)
    tree.commit("v1", plan_ref="plans/v1.json", score=0.6)
    tree.commit("v2", plan_ref="plans/v2.json", score=0.8, parent="v1")
    tree.commit("v3", plan_ref="plans/v3.json", score=0.7, parent="v2")
    assert tree.best == "v2"
    assert tree.current == "v3"


def test_version_tree_rollback(tmp_run_dir):
    tmp_run_dir.mkdir(parents=True)
    tree = PlanVersionTree(run_dir=tmp_run_dir)
    tree.commit("v1", plan_ref="plans/v1.json", score=0.6)
    tree.commit("v2", plan_ref="plans/v2.json", score=0.8, parent="v1")
    tree.commit("v3", plan_ref="plans/v3.json", score=0.5, parent="v2")
    rolled = tree.rollback()
    assert rolled == "v2"  # rolled back to best


def test_checkpoint_store_save_load(tmp_run_dir):
    tmp_run_dir.mkdir(parents=True)
    store = CheckpointStore(run_dir=tmp_run_dir)
    state = {"node_id": "n2", "result": {"sum": 7}, "version": "v1"}
    store.save(version="v1", node_id="n2", state=state)
    loaded = store.load(version="v1", node_id="n2")
    assert loaded["result"]["sum"] == 7
