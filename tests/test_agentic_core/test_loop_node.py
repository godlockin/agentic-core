"""
Tests for LoopNode: feedback loop encapsulation inside a DAG node.
"""
import pytest
from agentic_core.node import (
    LoopNode, ToolNode, NodeContext, NodeResult, CostEstimate, NodeType,
)
from agentic_core.quality import QualityGate, CompletenessMetric, RollbackDecision


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _ctx() -> NodeContext:
    return NodeContext(node_id="n_loop", inputs={}, budget_remaining=100_000)


def _make_gate(threshold: float = 0.8) -> QualityGate:
    return QualityGate(metrics=[CompletenessMetric(required_keys=["result"])], threshold=threshold)


def _tool(quality: float, data: dict | None = None) -> ToolNode:
    d = data if data is not None else {"result": "ok"}
    return ToolNode(
        id="inner",
        name="inner",
        fn=lambda ctx: NodeResult(data=d, quality_score=quality, cost=CostEstimate(tokens=10)),
    )


# ---------------------------------------------------------------------------
# Basic behaviour
# ---------------------------------------------------------------------------

class TestLoopNodeBasic:
    def test_node_type_is_loop(self):
        node = LoopNode(id="l1", name="loop", inner=_tool(0.9), gate=_make_gate())
        assert node.node_type == NodeType.LOOP

    def test_single_pass_when_quality_ok(self):
        """If inner passes on first try, execute() returns immediately."""
        calls = []

        def fn(ctx):
            calls.append(1)
            return NodeResult(data={"result": "ok"}, quality_score=0.9, cost=CostEstimate())

        inner = ToolNode(id="i", name="i", fn=fn)
        node = LoopNode(id="l", name="l", inner=inner, gate=_make_gate(0.8))
        result = node.execute(_ctx())

        assert result.quality_score == 0.9
        assert len(calls) == 1

    def test_retries_until_quality_passes(self):
        """Low quality on first 2 tries, passes on 3rd."""
        scores = [0.3, 0.5, 0.9]
        calls = []

        def fn(ctx):
            s = scores[len(calls)]
            calls.append(s)
            d = {"result": "ok"} if s >= 0.8 else {}
            return NodeResult(data=d, quality_score=s, cost=CostEstimate())

        inner = ToolNode(id="i", name="i", fn=fn)
        node = LoopNode(id="l", name="l", inner=inner, gate=_make_gate(0.8), max_iter=3)
        result = node.execute(_ctx())

        assert len(calls) == 3
        assert result.quality_score == 0.9

    def test_returns_best_after_max_iter(self):
        """Never passes gate — returns best result seen."""
        scores = [0.2, 0.4, 0.3]
        calls = []

        def fn(ctx):
            s = scores[len(calls)]
            calls.append(s)
            return NodeResult(data={}, quality_score=s, cost=CostEstimate())

        inner = ToolNode(id="i", name="i", fn=fn)
        node = LoopNode(id="l", name="l", inner=inner, gate=_make_gate(0.8), max_iter=3)
        result = node.execute(_ctx())

        assert len(calls) == 3
        assert result.quality_score == 0.4  # best of [0.2, 0.4, 0.3]

    def test_max_iter_one(self):
        """max_iter=1 means exactly one attempt regardless of quality."""
        node = LoopNode(id="l", name="l", inner=_tool(0.1, {}), gate=_make_gate(0.8), max_iter=1)
        result = node.execute(_ctx())
        assert result.quality_score == 0.1


# ---------------------------------------------------------------------------
# reflect_fn
# ---------------------------------------------------------------------------

class TestLoopNodeReflect:
    def test_reflect_fn_called_on_retry(self):
        """reflect_fn is called between failed iterations."""
        reflected = []

        def reflect(ctx, result):
            reflected.append(result.quality_score)
            return ctx  # passthrough

        scores = [0.3, 0.9]
        calls = []

        def fn(ctx):
            s = scores[len(calls)]
            calls.append(s)
            d = {"result": "ok"} if s >= 0.8 else {}
            return NodeResult(data=d, quality_score=s, cost=CostEstimate())

        inner = ToolNode(id="i", name="i", fn=fn)
        node = LoopNode(id="l", name="l", inner=inner, gate=_make_gate(0.8),
                        max_iter=3, reflect_fn=reflect)
        node.execute(_ctx())

        assert len(reflected) == 1
        assert reflected[0] == 0.3  # feedback from failed attempt

    def test_reflect_fn_enriches_context(self):
        """reflect_fn can inject feedback into context for the next iteration."""
        received_inputs = []

        def reflect(ctx, result):
            from dataclasses import replace
            enriched = NodeContext(
                node_id=ctx.node_id,
                inputs={**ctx.inputs, "feedback": "try harder"},
                budget_remaining=ctx.budget_remaining,
            )
            return enriched

        scores = [0.2, 0.9]
        calls = []

        def fn(ctx):
            received_inputs.append(dict(ctx.inputs))
            s = scores[len(calls)]
            calls.append(s)
            d = {"result": "ok"} if s >= 0.8 else {}
            return NodeResult(data=d, quality_score=s, cost=CostEstimate())

        inner = ToolNode(id="i", name="i", fn=fn)
        node = LoopNode(id="l", name="l", inner=inner, gate=_make_gate(0.8),
                        max_iter=3, reflect_fn=reflect)
        node.execute(_ctx())

        assert received_inputs[0] == {}
        assert received_inputs[1].get("feedback") == "try harder"

    def test_no_reflect_fn_context_unchanged(self):
        """Without reflect_fn, same context is passed each iteration."""
        ctxs = []

        scores = [0.2, 0.9]
        calls = []

        def fn(ctx):
            ctxs.append(id(ctx))
            s = scores[len(calls)]
            calls.append(s)
            d = {"result": "ok"} if s >= 0.8 else {}
            return NodeResult(data=d, quality_score=s, cost=CostEstimate())

        inner = ToolNode(id="i", name="i", fn=fn)
        node = LoopNode(id="l", name="l", inner=inner, gate=_make_gate(0.8), max_iter=3)
        node.execute(_ctx())

        # Same context object passed both times
        assert ctxs[0] == ctxs[1]


# ---------------------------------------------------------------------------
# Budget exhaustion
# ---------------------------------------------------------------------------

class TestLoopNodeBudget:
    def test_abort_on_zero_budget(self):
        """budget_remaining=0 triggers ABORT on first iteration — no retry."""
        calls = []

        def fn(ctx):
            calls.append(1)
            return NodeResult(data={}, quality_score=0.1, cost=CostEstimate())

        inner = ToolNode(id="i", name="i", fn=fn)
        node = LoopNode(id="l", name="l", inner=inner, gate=_make_gate(0.8), max_iter=5)
        ctx = NodeContext(node_id="n", budget_remaining=0)
        node.execute(ctx)

        assert len(calls) == 1  # ABORT stops after first


# ---------------------------------------------------------------------------
# DAG transparency: LoopNode behaves like any BaseNode from Executor's view
# ---------------------------------------------------------------------------

class TestLoopNodeDAGTransparency:
    def test_loop_node_in_plan_and_executor(self, tmp_path):
        """LoopNode can be used as a regular node_map entry in Executor."""
        import asyncio
        from agentic_core import (
            Council, Executor, QualityGate, CompletenessMetric,
            PlanVersionTree, CheckpointStore,
        )

        council = Council(run_dir=tmp_path)
        plan = council.build_initial_plan("simple task")

        inner = _tool(0.9)
        loop = LoopNode(id="loop_wrap", name="loop_wrap", inner=inner, gate=_make_gate(0.7))

        node_map = {
            nid: loop for nid in plan.nodes
        }

        gate = QualityGate(metrics=[CompletenessMetric(required_keys=["result"])], threshold=0.7)
        tree = PlanVersionTree(run_dir=tmp_path)
        store = CheckpointStore(run_dir=tmp_path)
        executor = Executor(node_map=node_map, quality_gate=gate, version_tree=tree,
                            checkpoint_store=store)

        result = asyncio.run(executor.run(plan, version="v1"))
        assert result.success
        assert result.final_score >= 0.7

    def test_to_dict_includes_inner(self):
        node = LoopNode(id="l", name="l", inner=_tool(0.9), gate=_make_gate(), max_iter=4)
        d = node.to_dict()
        assert d["type"] == "loop"
        assert d["max_iter"] == 4
        assert "inner" in d
        assert d["inner"]["type"] == "tool"
