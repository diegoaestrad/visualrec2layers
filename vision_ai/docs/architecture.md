# VisualRec2Layers — Architecture

See the approved design plan at the project root's planning history for the full rationale
(module-by-module breakdown, class hierarchy, tiling algorithm, device abstraction, video/streaming
architecture, extensibility seams, and risks). This document summarizes the parts that are now
implemented versus scaffolded.

## Design philosophy

1. **Composition over monoliths.** No detector "does everything." Every capability is an isolated
   unit implementing `BaseDetector`. `Pipeline` composes them; it never contains capability-specific
   logic.
2. **Config drives behavior, code drives mechanism.** Whether a detector runs, in what order, with
   what thresholds, and whether it's scoped to another detector's output boxes — all of that is data
   (YAML -> Pydantic), not `if/else` in Python.
3. **Boundaries prevent leakage.** Device/precision logic never touches detector code
   (`InferenceEngine`/`DeviceManager`'s job). I/O, export, and benchmarking never touch detector code
   either (`PipelineHook`s).

## Status (Phase 1)

| Area | Status |
|---|---|
| `core/` framework (Pipeline, Registry, ConfigManager, InferenceEngine, DeviceManager, ModelRegistry, tiling, exporter, benchmark, logger, exceptions, frame_source) | Fully implemented and working |
| `detectors/person/` | Fully implemented — real YOLO11n inference, filtered to the `person` class |
| `detectors/{face,vehicle,license_plate,ocr,logos,animals,traffic_signs,custom_object}/` | Scaffolded and self-registered; disabled by default; raise a clear error on `detect()` (missing manifest, or explicit `NotImplementedError` for OCR) until implemented |
| `models/backends/ultralytics_backend.py` | Fully implemented, validated on CPU/MPS |
| `models/backends/{onnx,tensorrt}_backend.py` | Scaffolded, not yet validated on any platform |
| `services/analysis_service.py` | Fully implemented (single-image use case) |
| `services/{batch,stream,report,model_management}_service.py` | Not yet implemented — deferred |
| `api/` | Not yet implemented — deferred |
| `scripts/cli.py` (Typer) | Implemented: `run-image`, `validate-config`, `download-weights`, `export-model`, `benchmark` |
| `core/tracker.py`, `core/recognizer.py`, `core/temporal.py` | Protocol + `NoOp*` default only, by design — see extensibility seams below |

## Extensibility seams (deferred features, already wired)

| Feature | Seam today | What activates it later |
|---|---|---|
| Face recognition | `core/recognizer.py` — `Recognizer` protocol, `NoOpRecognizer` default | Add a `recognition` pipeline stage scoped `within: face`, wire a real `Recognizer` |
| Object tracking | `core/tracker.py` — `Tracker` protocol, `NoOpTracker` default; `BoundingBox.track_id` already reserved | Implement `ByteTrackTracker`/`DeepSortTracker`, flip `tracking.enabled: true` |
| Temporal video analysis | `core/temporal.py` — `TemporalAnalyzer` protocol, `NoOpTemporalAnalyzer` default | Implement concrete analyzers consuming the `PipelineResult` stream in a future `StreamService` |

## Known risks (see architecture design discussion for full detail)

- **YOLOv11/Ultralytics is AGPL-3.0.** Acceptable for now per product decision; revisit licensing
  (Enterprise license or backend swap) before any commercial deployment.
- **Tiling seam limitation:** objects larger than `tile_size * (1 + overlap)` can still be split
  across tiles with no single full view in any tile — see
  `tests/unit/core/test_tiling.py::TestGlobalNMS::test_large_object_split_across_seam_beyond_overlap_is_a_documented_limitation`.
- **TensorRT `.engine` files are GPU-architecture- and driver-version-specific** — never portable
  across machines; treat as a build artifact per deployment target.
- **Privacy/legal exposure:** face + plate detection (even without recognition yet) is
  biometric/PII-adjacent processing. A `PrivacyFilter`/redaction export hook and output-retention
  policy should be prioritized before any deployment that stores identifiable crops.
