"""Annotation rendering: boxes and labels drawn onto a copy of the source image."""

from __future__ import annotations

import colorsys

import cv2
import numpy as np

from vision_ai.core.detection_result import BoundingBox


def _color_for_class(class_id: int) -> tuple[int, int, int]:
    hue = (class_id * 0.618033988749895) % 1.0  # golden-ratio hue spread for visually distinct colors
    r, g, b = colorsys.hsv_to_rgb(hue, 0.75, 0.95)
    return int(b * 255), int(g * 255), int(r * 255)  # BGR for OpenCV


def draw_boxes(image: np.ndarray, boxes: list[BoundingBox], thickness: int = 2) -> np.ndarray:
    annotated = image.copy()
    for box in boxes:
        color = _color_for_class(box.class_id)
        pt1, pt2 = (int(box.x1), int(box.y1)), (int(box.x2), int(box.y2))
        cv2.rectangle(annotated, pt1, pt2, color, thickness)
        label = f"{box.class_name} {box.confidence:.2f}"
        (text_w, text_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(annotated, (pt1[0], pt1[1] - text_h - 6), (pt1[0] + text_w + 4, pt1[1]), color, -1)
        cv2.putText(
            annotated, label, (pt1[0] + 2, pt1[1] - 4),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA,
        )
    return annotated
