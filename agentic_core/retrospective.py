# src/agentic_core/retrospective.py
"""
Retrospective: post-execution lessons-learned mechanism.

After each ExecutionResult, Retrospective:
1. Extracts failure events (failed nodes, quality gate blocks, rollbacks)
2. Summarises root causes as LessonEntry records
3. Persists cumulative lessons.json to run_dir
4. Provides load_recent_lessons() for Council to inject as constraints

Design:
- Phase 1: rule-based lesson extraction (no LLM)
- Phase 2: swap in LLM summariser via lesson_summariser kwarg
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .executor import ExecutionResult
from .quality import RollbackDecision


@dataclass
class LessonEntry:
    """A single learned lesson from one run."""

    timestamp: str
    run_id: str
    node_id: str
    failure_type: str          # "node_failed" | "quality_low" | "rollback" | "abort" | "budget"
    root_cause: str            # human-readable description
    prevention_rule: str       # actionable rule for future runs
    quality_score: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)


class LessonsStore:
    """
    Loads and saves cumulative lessons.json.

    File location: run_dir/lessons.json
    Format: list of LessonEntry dicts (append-only, newest last)
    """

    FILENAME = "lessons.json"

    def __init__(self, run_dir: Path):
        self.path = run_dir / self.FILENAME

    def load(self) -> list[LessonEntry]:
        if not self.path.exists():
            return []
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            return [LessonEntry(**e) for e in raw if isinstance(e, dict)]
        except Exception:
            return []

    def save(self, lessons: list[LessonEntry]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(
            json.dumps([asdict(e) for e in lessons], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def append(self, new_lessons: list[LessonEntry]) -> None:
        """Load existing, extend with new_lessons, save back."""
        existing = self.load()
        existing.extend(new_lessons)
        self.save(existing)

    def load_recent(self, n: int = 10) -> list[LessonEntry]:
        """Return the n most recent lessons (newest last)."""
        return self.load()[-n:]


class Retrospective:
    """
    Post-execution hook: analyse ExecutionResult → extract lessons → persist.

    Usage:
        retro = Retrospective(run_dir=Path("output/run_001"))
        lessons = retro.analyse(result, run_id="run_001")
        retro.store.append(lessons)

    The lesson_summariser kwarg is reserved for Phase 2 (LLM-based root cause analysis).
    """

    def __init__(self, run_dir: Path, lesson_summariser: Any | None = None):
        self.run_dir = run_dir
        self.store = LessonsStore(run_dir)
        self._summariser = lesson_summariser

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def analyse(self, result: ExecutionResult, run_id: str) -> list[LessonEntry]:
        """
        Inspect ExecutionResult and produce LessonEntry list.
        Phase 1: pure rule-based extraction.
        """
        now = datetime.now(timezone.utc).isoformat()
        lessons: list[LessonEntry] = []

        # 1. Failed nodes
        for node_id, nr in result.node_results.items():
            if nr.error is not None:
                lessons.append(
                    LessonEntry(
                        timestamp=now,
                        run_id=run_id,
                        node_id=node_id,
                        failure_type="node_failed",
                        root_cause=f"Node '{node_id}' returned error. "
                                   f"Error: {nr.error}",
                        prevention_rule=f"Add pre-condition check or fallback for '{node_id}'.",
                        quality_score=nr.quality_score,
                        metadata={"node_id": node_id},
                    )
                )

            # 2. Low quality score (but node succeeded)
            elif nr.quality_score < 0.6:
                lessons.append(
                    LessonEntry(
                        timestamp=now,
                        run_id=run_id,
                        node_id=node_id,
                        failure_type="quality_low",
                        root_cause=f"Node '{node_id}' quality_score={nr.quality_score:.2f} below 0.6.",
                        prevention_rule=f"Review '{node_id}' prompt or add richer input context.",
                        quality_score=nr.quality_score,
                        metadata={"quality_score": nr.quality_score},
                    )
                )

        # 3. Top-level decision failures
        if result.decision == RollbackDecision.ROLLBACK:
            lessons.append(
                LessonEntry(
                    timestamp=now,
                    run_id=run_id,
                    node_id="__executor__",
                    failure_type="rollback",
                    root_cause=f"Quality regression detected. Final score={result.final_score:.2f}.",
                    prevention_rule="Increase quality threshold or add intermediate checkpoints.",
                    quality_score=result.final_score,
                    metadata={"decision": result.decision.value},
                )
            )
        elif result.decision == RollbackDecision.ABORT:
            lessons.append(
                LessonEntry(
                    timestamp=now,
                    run_id=run_id,
                    node_id="__executor__",
                    failure_type="abort",
                    root_cause=f"Execution aborted. Error: {result.error or 'budget exhausted'}.",
                    prevention_rule="Increase token budget or split task into smaller sub-plans.",
                    quality_score=result.final_score,
                    metadata={"error": result.error},
                )
            )

        # 4. Budget pressure (cost > 80% of max_tokens=500k default)
        if result.total_cost.tokens > 400_000:
            lessons.append(
                LessonEntry(
                    timestamp=now,
                    run_id=run_id,
                    node_id="__budget__",
                    failure_type="budget",
                    root_cause=f"High token consumption: {result.total_cost.tokens:,} tokens.",
                    prevention_rule="Consider chunking large inputs or using cheaper models for intermediate nodes.",
                    quality_score=result.final_score,
                    metadata={"tokens_used": result.total_cost.tokens},
                )
            )

        # Phase 2 hook: LLM-augment root causes if summariser provided
        if self._summariser and lessons:
            lessons = self._summariser(lessons, result)

        return lessons

    def run(self, result: ExecutionResult, run_id: str) -> list[LessonEntry]:
        """
        Convenience: analyse + persist in one call.
        Returns the new lessons added.
        """
        lessons = self.analyse(result, run_id)
        if lessons:
            self.store.append(lessons)
        return lessons

    def format_for_council(self, n: int = 10) -> str:
        """
        Format recent lessons as a constraint block for Council.analyze().
        Returns empty string if no lessons exist.
        """
        recent = self.store.load_recent(n)
        if not recent:
            return ""

        lines = ["# Historical Lessons (most recent first)", ""]
        for i, e in enumerate(reversed(recent), 1):
            lines.append(f"## Lesson {i} [{e.failure_type}] node={e.node_id}")
            lines.append(f"- Root cause: {e.root_cause}")
            lines.append(f"- Prevention: {e.prevention_rule}")
            lines.append("")

        return "\n".join(lines)
