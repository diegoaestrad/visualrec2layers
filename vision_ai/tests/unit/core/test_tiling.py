"""Tiling geometry: tile generation, coordinate remap, and global NMS.

Pure synthetic boxes/dataclasses — no images, no model, no GPU. This is the
highest-leverage test in the codebase given how bug-prone tiling math is.
"""

from __future__ import annotations

from vision_ai.core.detection_result import BoundingBox
from vision_ai.core.tiling import generate_tiles, global_nms


def _box(x1, y1, x2, y2, confidence=0.9, class_id=0, class_name="person"):
    return BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2, class_id=class_id, class_name=class_name, confidence=confidence)


class TestGenerateTiles:
    def test_small_image_yields_single_tile(self):
        tiles = generate_tiles(image_w=500, image_h=500, tile_size=1024, overlap=0.2)
        assert len(tiles) == 1
        assert tiles[0].width == 500 and tiles[0].height == 500

    def test_tiles_cover_full_image_without_exceeding_bounds(self):
        image_w, image_h = 3000, 2000
        tiles = generate_tiles(image_w=image_w, image_h=image_h, tile_size=1024, overlap=0.2)
        assert len(tiles) > 1
        for tile in tiles:
            assert tile.x_offset >= 0 and tile.y_offset >= 0
            assert tile.x_offset + tile.width <= image_w
            assert tile.y_offset + tile.height <= image_h
            assert tile.width == 1024 and tile.height == 1024  # no degenerate edge tiles

    def test_last_tile_reaches_image_edge(self):
        image_w, image_h = 3000, 2000
        tiles = generate_tiles(image_w=image_w, image_h=image_h, tile_size=1024, overlap=0.2)
        max_x = max(t.x_offset + t.width for t in tiles)
        max_y = max(t.y_offset + t.height for t in tiles)
        assert max_x == image_w
        assert max_y == image_h

    def test_overlap_produces_overlapping_neighbors(self):
        tiles = generate_tiles(image_w=2000, image_h=1024, tile_size=1024, overlap=0.5)
        xs = sorted({t.x_offset for t in tiles})
        assert len(xs) >= 2
        # adjacent tiles must overlap by roughly the configured fraction
        stride = xs[1] - xs[0]
        assert stride < 1024


class TestGlobalNMS:
    def test_suppresses_high_iou_duplicates_keeping_higher_confidence(self):
        boxes = [_box(0, 0, 100, 100, confidence=0.9), _box(2, 2, 98, 98, confidence=0.6)]
        kept = global_nms(boxes, iou_threshold=0.5, containment_threshold=0.9)
        assert len(kept) == 1
        assert kept[0].confidence == 0.9

    def test_keeps_distinct_non_overlapping_boxes(self):
        boxes = [_box(0, 0, 50, 50), _box(500, 500, 550, 550)]
        kept = global_nms(boxes, iou_threshold=0.5, containment_threshold=0.9)
        assert len(kept) == 2

    def test_containment_rule_catches_tile_seam_partial_views(self):
        # Two partial-view detections of the same object split across a tile
        # boundary: low mutual IoU (each covers only part of the object) but
        # one is almost entirely contained within the other's extent.
        full_view = _box(0, 0, 100, 100, confidence=0.85)
        partial_view = _box(0, 0, 40, 100, confidence=0.5)  # left half only, low IoU with full_view
        assert full_view.iou(partial_view) < 0.5
        kept = global_nms([full_view, partial_view], iou_threshold=0.5, containment_threshold=0.9)
        assert len(kept) == 1
        assert kept[0].confidence == 0.85

    def test_different_classes_are_not_suppressed_against_each_other(self):
        boxes = [
            _box(0, 0, 100, 100, confidence=0.9, class_id=0, class_name="person"),
            _box(0, 0, 100, 100, confidence=0.8, class_id=1, class_name="vehicle"),
        ]
        kept = global_nms(boxes, iou_threshold=0.5, containment_threshold=0.9)
        assert len(kept) == 2

    def test_large_object_split_across_seam_beyond_overlap_is_a_documented_limitation(self):
        # Two boxes that are both large, don't fully contain each other, and
        # have low IoU: neither IoU nor containment catches this — it's the
        # documented residual risk for objects larger than tile_size*(1+overlap).
        left_half = _box(0, 0, 60, 100, confidence=0.7)
        right_half = _box(50, 0, 110, 100, confidence=0.6)
        kept = global_nms([left_half, right_half], iou_threshold=0.5, containment_threshold=0.9)
        assert len(kept) == 2  # both survive — NOT merged, confirming the known limitation


class TestBoundingBoxRemap:
    def test_translate_shifts_tile_local_to_full_image_coordinates(self):
        box = _box(10, 10, 50, 50)
        remapped = box.translate(dx=1024, dy=512)
        assert (remapped.x1, remapped.y1, remapped.x2, remapped.y2) == (1034, 522, 1074, 562)

    def test_translate_is_immutable(self):
        box = _box(10, 10, 50, 50)
        box.translate(dx=100, dy=100)
        assert (box.x1, box.y1) == (10, 10)  # original untouched
