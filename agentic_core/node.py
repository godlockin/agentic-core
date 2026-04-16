# src/agentic_core/node.py
"""
Unified node abstraction: tool / sop / agent / subgraph share one interface.
Nodes are recursive: SubGraphNode contains a child Plan (another DAG).
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class NodeType(Enum):
    TOOL = "tool"
    SOP = "sop"
    AGENT = "agent"
    SUBGRAPH = "subgraph"
    LOOP = "loop"


class NodeStatus(Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    SKIPPED = "skipped"


@dataclass
class CostEstimate:
    tokens: int = 0
    latency_ms: float = 0.0
    usd: float = 0.0


@dataclass
class NodeContext:
    node_id: str
    inputs: dict[str, Any] = field(default_factory=dict)
    budget_remaining: int = 100_000  # tokens
    depth: int = 0  # nesting depth
    parent_results: dict[str, Any] = field(default_factory=dict)
    run_dir: str | None = None  # root run directory path


@dataclass
class NodeResult:
    data: Any
    quality_score: float  # 0.0 – 1.0
    cost: CostEstimate
    error: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    _INLINE_THRESHOLD_BYTES: int = 1024

    @property
    def is_small(self) -> bool:
        """True if result fits inline in Plan JSON (< 1KB)."""
        try:
            return len(json.dumps(self.data).encode()) < self._INLINE_THRESHOLD_BYTES
        except (TypeError, ValueError):
            return False

    @property
    def success(self) -> bool:
        return self.error is None


class BaseNode(ABC):
    """Abstract base for all node types."""

    def __init__(self, id: str, name: str, node_type: NodeType):
        self.id = id
        self.name = name
        self.node_type = node_type
        self.status: NodeStatus = NodeStatus.PENDING

    @abstractmethod
    def execute(self, context: NodeContext) -> NodeResult:
        """Execute this node synchronously."""
        ...

    def estimate_cost(self) -> CostEstimate:
        return CostEstimate()

    def can_parallelize_with(self, other: BaseNode) -> bool:
        """Tool nodes are always parallelizable; agents default to True."""
        return True

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "type": self.node_type.value,
            "status": self.status.value,
        }


class ToolNode(BaseNode):
    """Leaf node: wraps a single Python callable."""

    def __init__(self, id: str, name: str, fn: Callable[[NodeContext], NodeResult]):
        super().__init__(id, name, NodeType.TOOL)
        self._fn = fn

    def execute(self, context: NodeContext) -> NodeResult:
        return self._fn(context)


class SOPNode(BaseNode):
    """Fixed-sequence SOP: runs steps in order, returns last result."""

    def __init__(self, id: str, name: str, steps: list[Callable[[NodeContext], NodeResult]]):
        super().__init__(id, name, NodeType.SOP)
        self._steps = steps

    def execute(self, context: NodeContext) -> NodeResult:
        result: NodeResult | None = None
        for step in self._steps:
            result = step(context)
            if not result.success:
                return result
        return result or NodeResult(
            data={}, quality_score=0.0, cost=CostEstimate(), error="No steps"
        )


class LLMAgentNode(BaseNode):
    """LLM-driven agent node. Subclass and override _call_llm."""

    def __init__(self, id: str, name: str, skill: str | None = None, model: str = "gpt-4o"):
        super().__init__(id, name, NodeType.AGENT)
        self.skill = skill
        self.model = model

    def _call_llm(self, prompt: str, context: NodeContext) -> str:
        """Override in subclass with actual LLM call."""
        raise NotImplementedError("Subclass must implement _call_llm")

    def execute(self, context: NodeContext) -> NodeResult:
        raise NotImplementedError("Subclass must implement execute")

    def can_parallelize_with(self, other: BaseNode) -> bool:
        # LLM agents can run in parallel unless they share state
        return True


class SubGraphNode(BaseNode):
    """Container node: its body is a full child Plan (recursive nesting)."""

    def __init__(self, id: str, name: str, child_plan_path: str):
        super().__init__(id, name, NodeType.SUBGRAPH)
        self.child_plan_path = child_plan_path

    def execute(self, context: NodeContext) -> NodeResult:
        # Execution is delegated to Executor with child plan
        # This stub is overridden by Executor at runtime
        raise NotImplementedError("SubGraphNode.execute must be called through Executor")

    def to_dict(self) -> dict[str, Any]:
        d = super().to_dict()
        d["child_plan"] = self.child_plan_path
        return d


# Convenience alias so external code uses AgentNode for the LLM type
AgentNode = LLMAgentNode


class LoopNode(BaseNode):
    """
    Feedback loop node: execute inner node → QualityGate → reflect → repeat.

    From the Executor/DAG perspective this is a single opaque node — DAG acyclicity
    is preserved.  The loop lives entirely inside execute().

    Args:
        id:          Node id (must be unique in Plan)
        name:        Human-readable label
        inner:       The BaseNode being retried (e.g. an LLMAgentNode)
        gate:        QualityGate that decides CONTINUE vs REVISE
        max_iter:    Hard cap on iterations (default 3)
        reflect_fn:  Optional callable(ctx, result) → ctx that enriches
                     NodeContext with QA feedback before the next iteration.
                     If None, context is passed unchanged.

    Iteration logic:
        1. Run inner.execute(ctx)
        2. Evaluate via gate
        3. If CONTINUE (or ABORT): return immediately
        4. If REVISE/ROLLBACK: call reflect_fn, increment iteration, goto 1
        5. After max_iter: return best result seen so far
    """

    def __init__(
        self,
        id: str,
        name: str,
        inner: BaseNode,
        gate: "QualityGate",  # forward ref — avoids circular import at module level
        max_iter: int = 3,
        reflect_fn: Callable[[NodeContext, NodeResult], NodeContext] | None = None,
    ):
        super().__init__(id, name, NodeType.LOOP)
        self.inner = inner
        self.gate = gate
        self.max_iter = max_iter
        self.reflect_fn = reflect_fn

    def execute(self, context: NodeContext) -> NodeResult:
        from .quality import RollbackDecision  # local import avoids circular dep

        best: NodeResult | None = None
        ctx = context

        for iteration in range(self.max_iter):
            result = self.inner.execute(ctx)

            # Track best result seen (highest quality_score)
            if best is None or result.quality_score > best.quality_score:
                best = result

            decision, score = self.gate.evaluate(
                result.data,
                budget_exceeded=(ctx.budget_remaining <= 0),
            )

            if decision in (RollbackDecision.CONTINUE, RollbackDecision.ABORT):
                return result

            # REVISE or ROLLBACK → reflect and retry
            if self.reflect_fn is not None:
                ctx = self.reflect_fn(ctx, result)

        # Max iterations exhausted — return best effort
        assert best is not None
        return best

    def to_dict(self) -> dict[str, Any]:
        d = super().to_dict()
        d["inner"] = self.inner.to_dict()
        d["max_iter"] = self.max_iter
        return d
