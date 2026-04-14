# tests/test_agentic_core/test_node.py
import pytest
from dataclasses import dataclass
from src.agentic_core.node import (
    NodeType, NodeStatus, NodeContext, NodeResult,
    CostEstimate, ToolNode, AgentNode, SubGraphNode
)


def test_node_type_enum():
    assert NodeType.TOOL.value == "tool"
    assert NodeType.SOP.value == "sop"
    assert NodeType.AGENT.value == "agent"
    assert NodeType.SUBGRAPH.value == "subgraph"


def test_node_status_enum():
    assert NodeStatus.PENDING.value == "pending"
    assert NodeStatus.RUNNING.value == "running"
    assert NodeStatus.COMPLETED.value == "completed"
    assert NodeStatus.FAILED.value == "failed"


def test_node_result_is_small():
    r = NodeResult(data={"x": 1}, quality_score=0.9, cost=CostEstimate(tokens=10))
    assert r.is_small  # < 1KB, inline storage


def test_node_result_is_large():
    r = NodeResult(data={"x": "a" * 2000}, quality_score=0.5, cost=CostEstimate(tokens=1000))
    assert not r.is_small  # >= 1KB, file ref


def test_tool_node_execute():
    def add(ctx: NodeContext) -> NodeResult:
        a = ctx.inputs.get("a", 0)
        b = ctx.inputs.get("b", 0)
        return NodeResult(data={"sum": a + b}, quality_score=1.0, cost=CostEstimate(tokens=0))

    node = ToolNode(id="n1", name="adder", fn=add)
    ctx = NodeContext(node_id="n1", inputs={"a": 3, "b": 4}, budget_remaining=1000)
    result = node.execute(ctx)
    assert result.data == {"sum": 7}
    assert result.quality_score == 1.0


def test_tool_node_can_parallelize():
    n1 = ToolNode(id="n1", name="a", fn=lambda ctx: NodeResult(data={}, quality_score=1.0, cost=CostEstimate()))
    n2 = ToolNode(id="n2", name="b", fn=lambda ctx: NodeResult(data={}, quality_score=1.0, cost=CostEstimate()))
    assert n1.can_parallelize_with(n2)  # tool nodes are always parallelizable


def test_subgraph_node_has_child_plan_path():
    node = SubGraphNode(id="n_sg", name="review", child_plan_path="nodes/n_sg/plan.json")
    assert node.child_plan_path == "nodes/n_sg/plan.json"
    assert node.node_type == NodeType.SUBGRAPH
