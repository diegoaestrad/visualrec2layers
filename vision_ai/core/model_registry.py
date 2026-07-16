"""Resolves detector weight variants via ``weights/<name>/manifest.yaml``.

Decouples "which weight file, in which format/precision, for which backend"
from detector code — a detector asks for "the current weights for this
detector" and gets back whatever the manifest says is active, without
caring whether that's a ``.pt``, ``.onnx``, or ``.engine`` file.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from vision_ai.core.exceptions import ModelLoadError, WeightIntegrityError


@dataclass(frozen=True, slots=True)
class ModelHandle:
    detector_name: str
    variant_name: str
    backend: str
    precision: str
    path: Path
    sha256: str | None
    license: str | None


class ModelRegistry:
    """Reads manifests under a weights root directory."""

    def __init__(self, weights_root: Path) -> None:
        self.weights_root = weights_root

    def _load_manifest(self, detector_name: str) -> dict[str, Any]:
        manifest_path = self.weights_root / detector_name / "manifest.yaml"
        if not manifest_path.exists():
            raise ModelLoadError(
                f"no manifest.yaml found for detector '{detector_name}' at {manifest_path}"
            )
        with manifest_path.open("r", encoding="utf-8") as fh:
            return yaml.safe_load(fh) or {}

    def resolve(
        self,
        detector_name: str,
        backend: str = "ultralytics",
        precision: str = "fp32",
        variant: str | None = None,
    ) -> ModelHandle:
        manifest = self._load_manifest(detector_name)
        variants: dict[str, Any] = manifest.get("variants", {})

        variant_name = variant or manifest.get("default_variant")
        if variant_name is None or variant_name not in variants:
            candidates = [
                name for name, v in variants.items()
                if v.get("backend") == backend and v.get("precision") == precision
            ]
            if not candidates:
                raise ModelLoadError(
                    f"no weight variant found for detector '{detector_name}' "
                    f"(backend={backend}, precision={precision}). "
                    f"Available variants: {list(variants)}. "
                    f"Run scripts/export_model.py to produce one."
                )
            variant_name = candidates[0]

        entry = variants[variant_name]
        weight_path = self.weights_root / detector_name / entry["file"]
        # Existence is intentionally not enforced here: for the "ultralytics" backend,
        # loading a path whose basename matches a known asset name (e.g. "yolo11n.pt")
        # triggers an automatic download, so a missing file is not necessarily an error
        # until the backend actually tries to load it.

        return ModelHandle(
            detector_name=detector_name,
            variant_name=variant_name,
            backend=entry.get("backend", backend),
            precision=entry.get("precision", precision),
            path=weight_path,
            sha256=entry.get("sha256"),
            license=entry.get("license"),
        )

    def verify_integrity(self, handle: ModelHandle) -> bool:
        if handle.sha256 is None:
            return True
        digest = hashlib.sha256(handle.path.read_bytes()).hexdigest()
        if digest != handle.sha256:
            raise WeightIntegrityError(
                f"checksum mismatch for '{handle.path}': expected {handle.sha256}, got {digest}"
            )
        return True


def default_weights_root() -> Path:
    return Path(__file__).resolve().parents[1] / "weights"


_default_registry: ModelRegistry | None = None


def get_default_registry() -> ModelRegistry:
    """Process-wide ``ModelRegistry`` rooted at ``vision_ai/weights`` — used by detector
    plugins that don't need a custom weights location."""
    global _default_registry
    if _default_registry is None:
        _default_registry = ModelRegistry(default_weights_root())
    return _default_registry
