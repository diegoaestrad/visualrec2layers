# Model card: person

- **Detector**: `vision_ai/detectors/person/detector.py::PersonDetector`
- **Source model**: Ultralytics YOLO11n (`yolo11n.pt`), COCO-pretrained (80 classes)
- **Filtering**: inference-time `class_filter: [person]` (COCO class id 0) — the underlying
  checkpoint is the generic COCO model, not a person-specific fine-tune
- **License**: AGPL-3.0 (Ultralytics OSS distribution) — see
  [Risks in architecture.md](../architecture.md#known-risks-see-architecture-design-discussion-for-full-detail)
  before any commercial deployment
- **Training data**: COCO 2017
- **Known limitations**: COCO's "person" class does not distinguish pose/orientation/occlusion
  edge cases beyond what the base model handles; small/heavily-occluded persons in crowded scenes
  or huge (50-200MP) images benefit from `tiling.enabled: true` (see `config/default.yaml`)
- **Manifest**: `vision_ai/weights/person/manifest.yaml`
