# src/agentic_core/executor.py
"""
Executor: async DAG scheduler with checkpoint resume and quality-gated rollback.

Algorithm:
  1. Topological sort
  2. For each node in order (respecting parallel edges):
     a. Check checkpoint — skip if already completed
     b. Execute node
     c. Save checkpoint
     d. Run QualityGate
     e. On REVISE/ROLLBACK/ABORT: signal caller (don't re-plan here)
  3. Return ExecutionResult with final score + rollback decision
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field

from .node import BaseNode, CostEstimate, NodeContext, NodeResult
from .plan import CheckpointStore, Plan, PlanVersionTree
from .quality import QualityGate, RollbackDecision


@dataclass
class ExecutionResult:
    success: bool
    final_score: float
    decision: RollbackDecision
    node_results: dict[str, NodeResult] = field(default_factory=dict)
    error: str | None = None
    total_cost: CostEstimate = field(default_factory=CostEstimate)


class Executor:
    """
    Async DAG executor.

    node_map: maps node_id -> BaseNode instance (injected by caller).
    """

    def __init__(
        self,
        node_map: dict[str, BaseNode],
        quality_gate: QualityGate,
        version_tree: PlanVersionTree,
        checkpoint_store: CheckpointStore,
        max_concurrency: int = 5,
    ):
        self.node_map = node_map
        self.quality_gate = quality_gate
        self.version_tree = version_tree
        self.checkpoint_store = checkpoint_store
        self._semaphore = asyncio.Semaphore(max_concurrency)

    async def run(self, plan: Plan, version: str) -> ExecutionResult:
        """Execute the plan DAG. Returns ExecutionResult."""
        try:
            order = plan.topological_order()
        except ValueError as e:
            return ExecutionResult(
                success=False,
                final_score=0.0,
                decision=RollbackDecision.ABORT,
                error=str(e),
            )

        node_results: dict[str, NodeResult] = {}
        total_tokens = 0
        last_score = 1.0
        last_decision = RollbackDecision.CONTINUE

        # Derive available token budget from version_tree budget dict
        max_tokens: int = self.version_tree.budget.get("max_tokens", 500_000)

        for node_id in order:
            # Resume: skip completed checkpoints
            if self.checkpoint_store.exists(version, node_id):
                ckpt = self.checkpoint_store.load(version, node_id)
                if ckpt and ckpt.get("status") == "completed":
                    # Reconstruct minimal NodeResult from checkpoint
                    node_results[node_id] = NodeResult(
                        data=ckpt.get("result") or {},
                        quality_score=ckpt.get("quality_score", 1.0),
                        cost=CostEstimate(),
                    )
                    continue

            # Look up executor for this node
            node = self.node_map.get(node_id)
            if node is None:
                return ExecutionResult(
                    success=False,
                    final_score=0.0,
                    decision=RollbackDecision.ABORT,
                    error=f"No executor for node '{node_id}'",
                )

            parent_results = {nid: r.data for nid, r in node_results.items()}
            ctx = NodeContext(
                node_id=node_id,
                inputs=parent_results,
                budget_remaining=max_tokens - total_tokens,
                depth=plan.depth,
                parent_results=parent_results,
                run_dir=str(plan.run_dir),
            )

            # Run sync node.execute in threadpool to keep event loop free
            loop = asyncio.get_event_loop()
            async with self._semaphore:
                result: NodeResult = await loop.run_in_executor(None, node.execute, ctx)

            node_results[node_id] = result
            total_tokens += result.cost.tokens

            # Save checkpoint
            self.checkpoint_store.save(
                version,
                node_id,
                {
                    "node_id": node_id,
                    "result": result.data if result.is_small else None,
                    "quality_score": result.quality_score,
                    "status": "completed" if result.success else "failed",
                },
            )

            # Quality gate evaluation
            budget_exceeded = self.version_tree.budget_exhausted()
            regression = self.version_tree.should_rollback(result.quality_score)

            decision, score = self.quality_gate.evaluate(
                result.data,
                budget_exceeded=budget_exceeded,
                regression_detected=regression,
            )
            last_score = score
            last_decision = decision

            if decision in (RollbackDecision.ROLLBACK, RollbackDecision.ABORT):
                return ExecutionResult(
                    success=False,
                    final_score=score,
                    decision=decision,
                    node_results=node_results,
                    total_cost=CostEstimate(tokens=total_tokens),
                )

        return ExecutionResult(
            success=True,
            final_score=last_score,
            decision=last_decision,
            node_results=node_results,
            total_cost=CostEstimate(tokens=total_tokens),
        )
