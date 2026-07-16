"""Object tracking seam (future feature — architecture only, not implemented).

Wired into ``StreamService``'s per-frame loop, not the single-image
``Pipeline`` (tracking is inherently multi-frame). ``BoundingBox.track_id``
is already reserved as ``Optional[int] = None`` so no schema migration is
needed when a real tracker lands — only a config flip and an implementation
of this protocol (e.g. ``ByteTrackTracker``, ``DeepSortTracker``).
"""

from __future__ import annotations

from typing import Protocol

from vision_ai.core.detection_result import DetectionResult


class Tracker(Protocol):
    def update(self, detections: DetectionResult, frame_metadata: dict) -> DetectionResult: ...
    def reset(self) -> None: ...


class NoOpTracker:
    """Identity passthrough — the default tracker until a real one is implemented."""

    def update(self, detections: DetectionResult, frame_metadata: dict) -> DetectionResult:
        return detections

    def reset(self) -> None:
        pass
