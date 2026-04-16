# Changelog

All notable changes to this project will be documented in this file.
Format: [Keep a Changelog](https://keepachangelog.com/en/1.0.0/)

---

## [0.3.0] — 2026-04-16

### Added
- `LoopNode` in `node.py`: feedback loop encapsulation as a single DAG node
  - `inner`: any `BaseNode` to be retried
  - `gate`: `QualityGate` decides CONTINUE / REVISE / ABORT per iteration
  - `max_iter`: hard cap (default 3); returns best result on exhaustion
  - `reflect_fn`: optional `(ctx, result) → ctx` to inject QA feedback into next iteration's context
  - `NodeType.LOOP` enum variant
  - DAG acyclicity preserved — loop is opaque to `Executor`
- `__init__.py`: export `LoopNode`
- `tests/test_loop_node.py`: 11 new tests (63 total passing)

---

## [0.2.0] — 2026-04-16

### Added
- `retrospective.py`: post-execution lessons-learned mechanism
  - `LessonEntry` dataclass: timestamp, run_id, node_id, failure_type, root_cause, prevention_rule, quality_score
  - `LessonsStore`: append-only `lessons.json` persistence; `load_recent(n)` for Council injection
  - `Retrospective.analyse()`: rule-based extraction — failed nodes, low quality score (<0.6), rollback/abort decisions, budget pressure (>400k tokens)
  - `Retrospective.run()`: analyse + persist in one call
  - `Retrospective.format_for_council()`: markdown constraint block for `Council.analyze()`
  - Phase 2 hook: `lesson_summariser` kwarg reserved for LLM-augmented root cause analysis
- `council.py`: `retrospective=` kwarg (dependency injection); `inject_lessons=True` appends `constraints["historical_lessons"]` to `TaskAnalysis`
- `__init__.py`: export `Retrospective`, `LessonsStore`, `LessonEntry`
- `tests/test_agentic_core/test_retrospective.py`: 20 new tests

### Changed
- `Council.__init__` signature: added `retrospective: Retrospective | None = None`
- `Council.analyze` signature: added `inject_lessons: bool = True`
- `Council.build_initial_plan` signature: added `inject_lessons: bool = True`

---

## [0.1.0] — 2026-04-14

### Added
- Initial release: self-adaptive dynamic DAG execution engine
- `node.py`: `BaseNode`, `ToolNode`, `SOPNode`, `LLMAgentNode`, `SubGraphNode`, `AgentNode`
- `plan.py`: `Plan`, `PlanNode`, `PlanEdge`, `EdgeMode`, `PlanVersionTree`, `CheckpointStore`
- `quality.py`: `QualityGate`, `QualityMetric`, `CompletenessMetric`, `ConfidenceMetric`, `VetoMetric`, `RollbackDecision`
- `executor.py`: async DAG scheduler with checkpoint resume and quality-gated rollback
- `council.py`: `Council`, `StubGraphBuilder`, `TaskAnalysis`, `TaskComplexity`
- Zero external dependencies (stdlib + asyncio only)
- MIT License
