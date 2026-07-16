"""Temporal video analysis seam (future feature — architecture only, not implemented).

Hooks into ``StreamService``'s per-frame loop via ``observe()``, consuming
the stream of ``PipelineResult``s (post-tracking, so track IDs are
available) — no pipeline restructuring needed when a real analyzer
(loitering, line-crossing, dwell-time) is implemented.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from vision_ai.core.pipeline import PipelineContext, PipelineResult


@dataclass(slots=True)
class TemporalReport:
    events: list[dict] = field(default_factory=list)


class TemporalAnalyzer(Protocol):
    def observe(self, frame_result: "PipelineResult", context: "PipelineContext") -> None: ...
    def flush(self) -> TemporalReport: ...


class NoOpTemporalAnalyzer:
    """Observes nothing — the default analyzer until a real one is implemented."""

    def observe(self, frame_result: "PipelineResult", context: "PipelineContext") -> None:
        pass

    def flush(self) -> TemporalReport:
        return TemporalReport()
