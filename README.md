# visualrec2layers — VisualRec2Layers

A modular Computer Vision platform for surveillance and visual image/video analysis, built around
YOLOv11 (Ultralytics), OpenCV, and PyTorch. Every detection capability (person, face, vehicle,
license plate, OCR, logos, animals, traffic signs, custom objects) is an independent, config-toggleable
plugin behind a shared `BaseDetector` contract, composed by a config-driven `Pipeline` — no single
model does everything, and no detector chain is hardcoded.

See [`vision_ai/docs/architecture.md`](vision_ai/docs/architecture.md) for the full design and current
implementation status.

## Quickstart

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# Download the person-detection weights (Ultralytics YOLO11n, COCO-pretrained)
python -m vision_ai.scripts.cli download-weights --detector person

# Validate configuration
python -m vision_ai.scripts.cli validate-config

# Run the person-detection pipeline against an image
python -m vision_ai.scripts.cli run-image --image path/to/photo.jpg --pipeline person_only
```

Results are written to `vision_ai/outputs/runs/<run_id>/` (annotated image + `results.json`).

## Tests

```bash
pytest vision_ai/tests/unit                    # fast, no GPU/weights required
pytest vision_ai/tests/integration -m integration  # real YOLO11n weights
```

## Project layout

See `vision_ai/` — `core/` is the framework kernel, `detectors/` holds one plugin package per
capability, `models/backends/` holds inference-runtime adapters (Ultralytics/ONNX/TensorRT),
`services/` is the use-case layer shared by the future `api/` and the `scripts/` CLI.
