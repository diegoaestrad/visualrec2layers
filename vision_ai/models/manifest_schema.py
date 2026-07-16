"""Pydantic schema for ``weights/<name>/manifest.yaml`` — validated by scripts that touch manifests."""

from __future__ import annotations

from pydantic import BaseModel


class WeightVariant(BaseModel):
    backend: str
    precision: str
    file: str
    sha256: str | None = None
    license: str | None = None
    source: str | None = None
    trained_on: str | None = None
    metrics: dict[str, float] = {}


class WeightManifest(BaseModel):
    detector: str
    default_variant: str
    variants: dict[str, WeightVariant]
