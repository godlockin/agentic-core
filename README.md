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
    ToolNode, NodeContext, NodeResult, CostEstimate,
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

print(result.success, result.final_score, tree.best)
```

## Architecture

Five modules:

| Module | Responsibility |
|--------|---------------|
| `node.py` | Unified node abstraction: `ToolNode / SOPNode / LLMAgentNode / SubGraphNode` |
| `plan.py` | Plan DAG + Kahn topo-sort + `PlanVersionTree` + `CheckpointStore` |
| `quality.py` | `QualityGate` + pluggable `QualityMetric` → `CONTINUE/REVISE/ROLLBACK/ABORT` |
| `executor.py` | Async DAG scheduler with checkpoint resume |
| `council.py` | Task analysis + plan generation + adaptive revision |

Full documentation: [docs/AGENTIC_CORE.md](https://github.com/godlockin/video_intelligent_analyzer/blob/main/docs/AGENTIC_CORE.md)

## License

MIT
