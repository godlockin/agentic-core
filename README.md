# agentic-core

Self-adaptive dynamic DAG execution engine. Zero external dependencies — stdlib + asyncio only.

## Install

```bash
pip install agentic-core
# or from source
pip install -e .
```

## Quick Start

```python
import asyncio
from pathlib import Path
from agentic_core import (
    Council, Executor, QualityGate, CompletenessMetric,
    PlanVersionTree, CheckpointStore,
    ToolNode, NodeResult, CostEstimate,
    Retrospective,
)

run_dir = Path("/tmp/my_run")
run_dir.mkdir(exist_ok=True)

council = Council(run_dir=run_dir)
plan = council.build_initial_plan("Analyze video content")

node_map = {
    nid: ToolNode(id=nid, name=n.name, fn=lambda ctx: NodeResult(
        data={"result": "done"}, quality_score=0.9, cost=CostEstimate(tokens=100)
    ))
    for nid, n in plan.nodes.items()
}

gate = QualityGate(metrics=[CompletenessMetric(required_keys=["result"])], threshold=0.7)
tree = PlanVersionTree(run_dir=run_dir)
store = CheckpointStore(run_dir=run_dir)

executor = Executor(node_map=node_map, quality_gate=gate, version_tree=tree, checkpoint_store=store)
result = asyncio.run(executor.run(plan, version="v1"))
tree.commit("v1", plan_ref="plans/v1.json", score=result.final_score)

# Post-execution retrospective: extract and persist lessons
retro = Retrospective(run_dir=run_dir)
lessons = retro.run(result, run_id="v1")

# Next run: historical lessons injected as constraints automatically
council2 = Council(run_dir=run_dir)  # picks up lessons.json
plan2 = council2.build_initial_plan("Analyze video content — retry")

print(result.success, result.final_score, tree.best)
print(f"Lessons learned: {len(lessons)}")
```

## Architecture

Six modules:

| Module | Responsibility |
|--------|---------------|
| `node.py` | Unified node abstraction: `ToolNode / SOPNode / LLMAgentNode / SubGraphNode` |
| `plan.py` | Plan DAG + Kahn topo-sort + `PlanVersionTree` + `CheckpointStore` |
| `quality.py` | `QualityGate` + pluggable `QualityMetric` → `CONTINUE/REVISE/ROLLBACK/ABORT` |
| `executor.py` | Async DAG scheduler with checkpoint resume |
| `council.py` | Task analysis + plan generation + adaptive revision |
| `retrospective.py` | Post-execution lessons extraction + persistence + Council injection |

## Self-Improvement Loop

```
ExecutionResult
      │
      ▼
Retrospective.run()          ← extracts failed nodes, quality issues, budget pressure
      │
      ▼
lessons.json (cumulative)    ← append-only, survives process restarts
      │
      ▼
Council.analyze()            ← injects historical_lessons as constraints
      │
      ▼
Next Plan (informed by past failures)
```

Each `LessonEntry` captures:
- `failure_type`: `node_failed | quality_low | rollback | abort | budget`
- `root_cause`: what went wrong
- `prevention_rule`: actionable constraint for next run

## Quality Gate Decisions

| Decision | Meaning |
|----------|---------|
| `CONTINUE` | Score ≥ threshold, proceed |
| `REVISE` | Score < threshold, ask Council to revise plan |
| `ROLLBACK` | Quality regression detected vs previous best |
| `ABORT` | Budget exhausted, return best result now |

## License

MIT
