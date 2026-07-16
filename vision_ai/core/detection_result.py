"""Value objects shared by every detector and pipeline stage.

``BoundingBox`` and ``DetectionResult`` are the single currency every
detector speaks. Keeping them immutable prevents the classic bug class of
in-place mutation while a box is passed through tiling remap, NMS, and
future tracking stages.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any


@dataclass(frozen=True, slots=True)
class BoundingBox:
    """An axis-aligned box in either absolute-pixel or normalized [0,1] space.

    ``normalized`` is an explicit, checkable flag rather than an implicit
    convention — coordinate-system confusion (tile-local vs full-image vs
    normalized) is the most common bug class in tiling/detection systems.
    """

    x1: float
    y1: float
    x2: float
    y2: float
    class_id: int
    class_name: str
    confidence: float
    normalized: bool = False
    track_id: int | None = None  # reserved for future ObjectTracker, unused today

    def area(self) -> float:
        return max(0.0, self.x2 - self.x1) * max(0.0, self.y2 - self.y1)

    def iou(self, other: "BoundingBox") -> float:
        ix1, iy1 = max(self.x1, other.x1), max(self.y1, other.y1)
        ix2, iy2 = min(self.x2, other.x2), min(self.y2, other.y2)
        inter_w, inter_h = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
        intersection = inter_w * inter_h
        if intersection <= 0.0:
            return 0.0
        union = self.area() + other.area() - intersection
        return intersection / union if union > 0.0 else 0.0

    def containment_ratio(self, other: "BoundingBox") -> float:
        """Fraction of ``self``'s area contained within ``other``.

        Complements IoU-based NMS: two partial-view detections of the same
        object split across a tile seam can have *low* IoU (each box only
        covers part of the object) while one is still almost entirely
        contained within the other's extent.
        """
        ix1, iy1 = max(self.x1, other.x1), max(self.y1, other.y1)
        ix2, iy2 = min(self.x2, other.x2), min(self.y2, other.y2)
        inter_w, inter_h = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
        intersection = inter_w * inter_h
        self_area = self.area()
        return intersection / self_area if self_area > 0.0 else 0.0

    def translate(self, dx: float, dy: float) -> "BoundingBox":
        """Shift a tile-local box into full-image coordinates."""
        return replace(self, x1=self.x1 + dx, y1=self.y1 + dy, x2=self.x2 + dx, y2=self.y2 + dy)

    def clip(self, image_w: float, image_h: float) -> "BoundingBox":
        return replace(
            self,
            x1=min(max(self.x1, 0.0), image_w),
            y1=min(max(self.y1, 0.0), image_h),
            x2=min(max(self.x2, 0.0), image_w),
            y2=min(max(self.y2, 0.0), image_h),
        )

    def to_normalized(self, image_w: float, image_h: float) -> "BoundingBox":
        if self.normalized:
            return self
        return replace(
            self,
            x1=self.x1 / image_w,
            y1=self.y1 / image_h,
            x2=self.x2 / image_w,
            y2=self.y2 / image_h,
            normalized=True,
        )

    def to_absolute(self, image_w: float, image_h: float) -> "BoundingBox":
        if not self.normalized:
            return self
        return replace(
            self,
            x1=self.x1 * image_w,
            y1=self.y1 * image_h,
            x2=self.x2 * image_w,
            y2=self.y2 * image_h,
            normalized=False,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "x1": self.x1, "y1": self.y1, "x2": self.x2, "y2": self.y2,
            "class_id": self.class_id, "class_name": self.class_name,
            "confidence": self.confidence, "normalized": self.normalized,
            "track_id": self.track_id,
        }


@dataclass(slots=True)
class DetectionResult:
    """The output of a single detector's ``detect()`` call."""

    source_detector: str
    boxes: list[BoundingBox] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    timing_ms: float = 0.0
    schema_version: str = "1.0"

    def merge(self, other: "DetectionResult") -> "DetectionResult":
        """Combine two results from the same detector (e.g. across tiles)."""
        return DetectionResult(
            source_detector=self.source_detector,
            boxes=[*self.boxes, *other.boxes],
            metadata={**self.metadata, **other.metadata},
            timing_ms=self.timing_ms + other.timing_ms,
            schema_version=self.schema_version,
        )

    def filter_by_confidence(self, min_confidence: float) -> "DetectionResult":
        return replace_boxes(self, [b for b in self.boxes if b.confidence >= min_confidence])

    def translate(self, dx: float, dy: float) -> "DetectionResult":
        return replace_boxes(self, [b.translate(dx, dy) for b in self.boxes])

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_detector": self.source_detector,
            "boxes": [b.to_dict() for b in self.boxes],
            "metadata": self.metadata,
            "timing_ms": self.timing_ms,
            "schema_version": self.schema_version,
        }


def replace_boxes(result: DetectionResult, boxes: list[BoundingBox]) -> DetectionResult:
    return DetectionResult(
        source_detector=result.source_detector,
        boxes=boxes,
        metadata=result.metadata,
        timing_ms=result.timing_ms,
        schema_version=result.schema_version,
    )
