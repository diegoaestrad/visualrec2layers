"""Face recognition seam (future feature — architecture only, not implemented).

``FaceDetector`` output is already isolated per-face via a
``RunWithinBoxesOf("person")``-scoped stage with its own croppable boxes. A
future ``recognition`` pipeline stage would be scoped ``within: face`` and
call ``Recognizer.identify()`` per face crop, with results riding in
``DetectionResult.metadata`` — no changes needed to ``FaceDetector``,
``Pipeline``, or the result schema when this activates.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np


@dataclass(frozen=True, slots=True)
class Embedding:
    vector: tuple[float, ...]
    model_version: str


@dataclass(frozen=True, slots=True)
class IdentityMatch:
    identity_id: str
    similarity: float


class Recognizer(Protocol):
    def embed(self, face_crop: np.ndarray) -> Embedding: ...
    def identify(self, embedding: Embedding) -> IdentityMatch | None: ...


class NoOpRecognizer:
    """Returns no match — the default recognizer until a real one is implemented."""

    def embed(self, face_crop: np.ndarray) -> Embedding:
        return Embedding(vector=(), model_version="noop")

    def identify(self, embedding: Embedding) -> IdentityMatch | None:
        return None
