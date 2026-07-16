"""Importing this package self-registers every detector plugin with the default registry."""

from vision_ai.detectors import (  # noqa: F401
    animals,
    custom_object,
    face,
    license_plate,
    logos,
    ocr,
    person,
    traffic_signs,
    vehicle,
)
