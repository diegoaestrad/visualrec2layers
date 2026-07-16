"""Sliding-window tiling for huge images (50-200MP) with global NMS.

Lives separately from ``inference_engine.py`` because tiling is an
image-decomposition/recomposition concern orthogonal to any inference
backend — this lets the geometry math be unit-tested with pure NumPy/dataclasses,
no model or GPU required.

Known residual risk: an object larger than ``tile_size * (1 + overlap)`` can
still be legitimately split with no single full view in any tile. Choose
``tile_size`` relative to the largest expected object size for a given
deployment.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from vision_ai.core.base_detector import BaseDetector
from vision_ai.core.detection_result import BoundingBox, DetectionResult

if TYPE_CHECKING:
    from vision_ai.core.config_manager import TilingConfig
    from vision_ai.core.pipeline import PipelineContext


@dataclass(frozen=True, slots=True)
class TileSpec:
    x_offset: int
    y_offset: int
    width: int
    height: int
    tile_index: int


def generate_tiles(image_w: int, image_h: int, tile_size: int, overlap: float) -> list[TileSpec]:
    """Generate a grid of tiles covering the full image.

    The last row/column tile is shifted inward (not padded) so every tile
    keeps full ``tile_size`` dimensions and stays inside image bounds,
    avoiding degenerate tiny edge tiles that hurt detection accuracy at
    borders.
    """
    if image_w <= tile_size and image_h <= tile_size:
        return [TileSpec(0, 0, image_w, image_h, 0)]

    stride = max(1, int(tile_size * (1 - overlap)))
    xs = list(range(0, max(image_w - tile_size, 0) + 1, stride))
    ys = list(range(0, max(image_h - tile_size, 0) + 1, stride))
    if not xs or xs[-1] != image_w - tile_size:
        xs.append(max(image_w - tile_size, 0))
    if not ys or ys[-1] != image_h - tile_size:
        ys.append(max(image_h - tile_size, 0))

    tiles: list[TileSpec] = []
    index = 0
    for y in ys:
        for x in xs:
            width = min(tile_size, image_w - x)
            height = min(tile_size, image_h - y)
            tiles.append(TileSpec(x_offset=x, y_offset=y, width=width, height=height, tile_index=index))
            index += 1
    return tiles


def _class_groups(boxes: list[BoundingBox]) -> dict[int, list[BoundingBox]]:
    groups: dict[int, list[BoundingBox]] = {}
    for box in boxes:
        groups.setdefault(box.class_id, []).append(box)
    return groups


def global_nms(
    boxes: list[BoundingBox],
    iou_threshold: float = 0.5,
    containment_threshold: float = 0.9,
) -> list[BoundingBox]:
    """Greedy NMS over full-image-space boxes, run *after* all tiles are remapped.

    Standard IoU suppression alone misses the tile-seam edge case: an object
    split across a boundary produces two partial-view boxes with *low*
    mutual IoU (each covers only part of the object). A containment-ratio
    rule catches this — if one box is >= ``containment_threshold`` contained
    within another, treat it as a duplicate and keep the higher-confidence one.
    """
    kept: list[BoundingBox] = []
    for _class_id, class_boxes in _class_groups(boxes).items():
        remaining = sorted(class_boxes, key=lambda b: b.confidence, reverse=True)
        while remaining:
            best = remaining.pop(0)
            kept.append(best)
            survivors = []
            for box in remaining:
                is_duplicate = (
                    box.iou(best) >= iou_threshold
                    or box.containment_ratio(best) >= containment_threshold
                    or best.containment_ratio(box) >= containment_threshold
                )
                if not is_duplicate:
                    survivors.append(box)
            remaining = survivors
    return kept


class TilingDecorator(BaseDetector):
    """Transparently wraps any ``BaseDetector`` with tile -> detect -> remap -> global NMS.

    ``Pipeline`` selects this instead of calling a detector directly when
    tiling is active for the current image; every stage downstream of
    tiling is unaware it happened.
    """

    def __init__(self, wrapped: BaseDetector, tiling_config: "TilingConfig") -> None:
        self.wrapped = wrapped
        self.tiling_config = tiling_config
        self.name = wrapped.name
        self.config = wrapped.config
        self.inference_engine = wrapped.inference_engine
        self._loaded = wrapped.is_loaded
        self._logger = wrapped._logger  # noqa: SLF001 - intentional delegation

    def _do_load(self) -> None:
        self.wrapped.load()

    def preprocess(self, image: np.ndarray, context: "PipelineContext"):
        raise NotImplementedError("TilingDecorator overrides detect() directly")

    def infer(self, prepared):
        raise NotImplementedError("TilingDecorator overrides detect() directly")

    def postprocess(self, raw, context: "PipelineContext") -> DetectionResult:
        raise NotImplementedError("TilingDecorator overrides detect() directly")

    def detect(self, image: np.ndarray, context: "PipelineContext") -> DetectionResult:
        image_h, image_w = image.shape[:2]
        tiles = generate_tiles(
            image_w, image_h, self.tiling_config.tile_size, self.tiling_config.overlap
        )

        all_boxes: list[BoundingBox] = []
        total_timing_ms = 0.0
        for tile in tiles:
            crop = image[tile.y_offset:tile.y_offset + tile.height, tile.x_offset:tile.x_offset + tile.width]
            tile_result = self.wrapped.detect(crop, context)
            total_timing_ms += tile_result.timing_ms
            remapped = tile_result.translate(tile.x_offset, tile.y_offset)
            all_boxes.extend(remapped.boxes)

        deduped = global_nms(
            all_boxes,
            iou_threshold=self.tiling_config.global_nms_iou,
            containment_threshold=self.tiling_config.containment_ratio_threshold,
        )
        return DetectionResult(
            source_detector=self.name,
            boxes=deduped,
            metadata={"tile_count": len(tiles)},
            timing_ms=total_timing_ms,
        )
