# src/agentic_core/plan.py
"""
Plan: the live DAG state (nodes + edges + versions).
PlanVersionTree: commit/rollback/branch history.
CheckpointStore: per-version per-node state snapshots.
"""

from __future__ import annotations

import json
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any


class EdgeMode(Enum):
    SERIAL = "serial"
    PARALLEL = "parallel"
    JOIN = "join"  # fan-in: wait for all listed frm nodes


@dataclass
class PlanNode:
    id: str
    name: str
    type: str  # "tool"|"sop"|"agent"|"subgraph"
    status: str = "pending"
    result: Any | None = None  # inline (< 1KB)
    result_ref: str | None = None  # file path for large results
    child_plan: str | None = None  # subgraph child plan path
    config: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "id": self.id,
            "name": self.name,
            "type": self.type,
            "status": self.status,
        }
        if self.result is not None:
            d["result"] = self.result
        if self.result_ref:
            d["result_ref"] = self.result_ref
        if self.child_plan:
            d["child_plan"] = self.child_plan
        if self.config:
            d["config"] = self.config
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> PlanNode:
        return cls(
            id=d["id"],
            name=d["name"],
            type=d["type"],
            status=d.get("status", "pending"),
            result=d.get("result"),
            result_ref=d.get("result_ref"),
            child_plan=d.get("child_plan"),
            config=d.get("config", {}),
        )


@dataclass
class PlanEdge:
    frm: str | list[str]  # source node id(s)
    to: str  # target node id
    mode: EdgeMode = EdgeMode.SERIAL
    condition: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "from": self.frm,
            "to": self.to,
            "mode": self.mode.value,
            **({"condition": self.condition} if self.condition else {}),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> PlanEdge:
        return cls(
            frm=d["from"],
            to=d["to"],
            mode=EdgeMode(d.get("mode", "serial")),
            condition=d.get("condition"),
        )


class Plan:
    """
    A DAG plan: nodes + edges, with topological ordering and cycle detection.
    Persists as JSON to run_dir/plans/<version>.json.
    """

    SENTINEL_START = "__start__"
    SENTINEL_END = "__end__"

    def __init__(
        self,
        id: str,
        run_dir: Path,
        nodes: dict[str, PlanNode],
        edges: list[PlanEdge],
        version: int = 1,
        parent_version: int | None = None,
        depth: int = 0,
        quality_score: float | None = None,
        quality_threshold: float = 0.8,
        created_by: str = "council",
    ):
        self.id = id
        self.run_dir = Path(run_dir)
        self.nodes = nodes
        self.edges = edges
        self.version = version
        self.parent_version = parent_version
        self.depth = depth
        self.quality_score = quality_score
        self.quality_threshold = quality_threshold
        self.created_by = created_by

    def topological_order(self) -> list[str]:
        """Kahn's algorithm. Returns list of node IDs in execution order.
        Raises ValueError if the graph contains a cycle.
        Only includes real nodes (not __start__/__end__ sentinels).
        """
        # Build adjacency and in-degree for real nodes only
        real_nodes = set(self.nodes.keys())
        in_degree: dict[str, int] = {n: 0 for n in real_nodes}
        successors: dict[str, list[str]] = defaultdict(list)

        for edge in self.edges:
            sources = edge.frm if isinstance(edge.frm, list) else [edge.frm]
            target = edge.to
            for src in sources:
                if src in real_nodes and target in real_nodes:
                    successors[src].append(target)
                    in_degree[target] += 1
                elif src == self.SENTINEL_START and target in real_nodes:
                    pass  # start sentinel doesn't increment in_degree
                elif src in real_nodes and target == self.SENTINEL_END:
                    pass  # end sentinel doesn't add successor

        queue: deque[str] = deque()
        for node_id in real_nodes:
            # Nodes reachable from __start__ with no real predecessors go first
            if in_degree[node_id] == 0:
                queue.append(node_id)

        order: list[str] = []
        while queue:
            node_id = queue.popleft()
            order.append(node_id)
            for succ in successors[node_id]:
                in_degree[succ] -= 1
                if in_degree[succ] == 0:
                    queue.append(succ)

        if len(order) != len(real_nodes):
            raise ValueError(
                f"Plan '{self.id}' contains a cycle. "
                f"Expected {len(real_nodes)} nodes but topological sort produced {len(order)}."
            )

        return order

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "version": self.version,
            "parent_version": self.parent_version,
            "depth": self.depth,
            "created_by": self.created_by,
            "quality_score": self.quality_score,
            "quality_threshold": self.quality_threshold,
            "nodes": {k: v.to_dict() for k, v in self.nodes.items()},
            "edges": [e.to_dict() for e in self.edges],
            "entry": self.SENTINEL_START,
            "exit": self.SENTINEL_END,
        }

    def save(self, filename: str | None = None) -> Path:
        """Save plan JSON to run_dir/plans/<version>.json."""
        plans_dir = self.run_dir / "plans"
        plans_dir.mkdir(parents=True, exist_ok=True)
        fname = filename or f"v{self.version}.json"
        path = plans_dir / fname
        path.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False))
        return path

    @classmethod
    def load(cls, path: Path, run_dir: Path) -> Plan:
        """Load plan from JSON file."""
        d = json.loads(Path(path).read_text())
        nodes = {k: PlanNode.from_dict(v) for k, v in d["nodes"].items()}
        edges = [PlanEdge.from_dict(e) for e in d["edges"]]
        return cls(
            id=d["id"],
            run_dir=run_dir,
            nodes=nodes,
            edges=edges,
            version=d.get("version", 1),
            parent_version=d.get("parent_version"),
            depth=d.get("depth", 0),
            quality_score=d.get("quality_score"),
            quality_threshold=d.get("quality_threshold", 0.8),
            created_by=d.get("created_by", "council"),
        )


class PlanVersionTree:
    """
    Tracks plan versions with quality scores.
    Supports commit/rollback/branch.
    Persisted to run_dir/version_tree.json.
    """

    DECAY_THRESHOLD = 0.9  # rollback if new_score < best_score * 0.9

    def __init__(self, run_dir: Path):
        self.run_dir = Path(run_dir)
        self._path = self.run_dir / "version_tree.json"
        self.versions: dict[str, dict[str, Any]] = {}
        self.current: str | None = None
        self.best: str | None = None
        self.budget: dict[str, Any] = {
            "max_versions": 10,
            "max_tokens": 500_000,
            "used_tokens": 0,
        }
        self._load_if_exists()

    def commit(
        self,
        version_id: str,
        plan_ref: str,
        score: float,
        parent: str | None = None,
    ) -> None:
        """Record a new version. Updates best if score improves."""
        self.versions[version_id] = {
            "parent": parent,
            "plan_ref": plan_ref,
            "score": score,
            "ts": int(time.time()),
        }
        self.current = version_id
        if self.best is None or score > self.versions[self.best]["score"]:
            self.best = version_id
        self._save()

    def rollback(self) -> str:
        """Roll current back to best version. Returns best version id."""
        if self.best is None:
            raise RuntimeError("No versions committed yet")
        self.current = self.best
        self._save()
        return self.best

    def should_rollback(self, new_score: float) -> bool:
        """True if new_score degrades more than 10% from best."""
        if self.best is None:
            return False
        best_score = self.versions[self.best]["score"]
        return new_score < best_score * self.DECAY_THRESHOLD

    def budget_exhausted(self) -> bool:
        return (
            len(self.versions) >= self.budget["max_versions"]
            or self.budget["used_tokens"] >= self.budget["max_tokens"]
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "versions": self.versions,
            "current": self.current,
            "best": self.best,
            "budget": self.budget,
        }

    def _save(self) -> None:
        self._path.write_text(json.dumps(self.to_dict(), indent=2))

    def _load_if_exists(self) -> None:
        if self._path.exists():
            d = json.loads(self._path.read_text())
            self.versions = d.get("versions", {})
            self.current = d.get("current")
            self.best = d.get("best")
            self.budget = d.get("budget", self.budget)


class CheckpointStore:
    """
    Per-(version, node) atomic state snapshots.
    Stored at run_dir/checkpoints/ckpt_{version}_{node_id}.json
    """

    def __init__(self, run_dir: Path):
        self.run_dir = Path(run_dir)
        self._ckpt_dir = self.run_dir / "checkpoints"

    def save(self, version: str, node_id: str, state: dict[str, Any]) -> None:
        self._ckpt_dir.mkdir(parents=True, exist_ok=True)
        path = self._ckpt_dir / f"ckpt_{version}_{node_id}.json"
        # Atomic write via temp file
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(state, indent=2, ensure_ascii=False))
        tmp.replace(path)

    def load(self, version: str, node_id: str) -> dict[str, Any]:
        path = self._ckpt_dir / f"ckpt_{version}_{node_id}.json"
        if not path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {path}")
        return json.loads(path.read_text())  # type: ignore[no-any-return]

    def exists(self, version: str, node_id: str) -> bool:
        path = self._ckpt_dir / f"ckpt_{version}_{node_id}.json"
        return path.exists()
