"""End-to-end: real YOLO11n weights against a real photo, through the full Pipeline.

Uses the sample image bundled inside the installed ``ultralytics`` package
(``ultralytics/assets/bus.jpg``, a photo of several people) so this test
needs no network access beyond what ``pip install ultralytics`` already
required, and no committed binary fixtures.
"""

from __future__ import annotations

from pathlib import Path

import pytest

pytestmark = pytest.mark.integration


def _bundled_sample_image() -> Path:
    import ultralytics

    path = Path(ultralytics.__file__).resolve().parent / "assets" / "bus.jpg"
    if not path.exists():
        pytest.skip(f"ultralytics sample asset not found at {path}")
    return path


@pytest.fixture
def config_root() -> Path:
    return Path(__file__).resolve().parents[2] / "config"


class TestPersonDetectorEndToEnd:
    def test_person_only_pipeline_detects_people_in_a_real_photo(self, config_root: Path):
        from vision_ai.services.analysis_service import AnalysisService
        from vision_ai.utils.image_io import read_image

        image = read_image(_bundled_sample_image())
        service = AnalysisService(config_root)
        result = service.analyze_image(image, pipeline_name="person_only")

        assert "person" in result.results
        person_boxes = result.results["person"].boxes
        assert len(person_boxes) > 0, "expected at least one person detected in the sample photo"
        for box in person_boxes:
            assert box.class_name == "person"
            assert 0.0 <= box.confidence <= 1.0
            assert box.x2 > box.x1 and box.y2 > box.y1

        assert result.benchmark is not None
        assert result.benchmark.total_ms > 0
