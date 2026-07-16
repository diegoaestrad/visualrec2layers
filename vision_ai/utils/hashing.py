"""Content hashing for caching/idempotency."""

from __future__ import annotations

import hashlib

import numpy as np


def hash_image(image: np.ndarray) -> str:
    return hashlib.sha256(image.tobytes()).hexdigest()


def hash_dict(data: dict) -> str:
    import json

    canonical = json.dumps(data, sort_keys=True, default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
