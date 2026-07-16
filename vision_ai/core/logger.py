"""Rich-based structured logging shared across the platform."""

from __future__ import annotations

import logging

from rich.logging import RichHandler

_CONFIGURED = False


def configure_logging(level: str = "INFO") -> None:
    """Install a single Rich handler on the ``vision_ai`` logger tree. Idempotent."""
    global _CONFIGURED
    if _CONFIGURED:
        return
    logging.basicConfig(
        level=level,
        format="%(message)s",
        datefmt="[%X]",
        handlers=[RichHandler(rich_tracebacks=True, show_path=False, markup=True)],
    )
    _CONFIGURED = True


def get_logger(name: str) -> logging.Logger:
    """Return a namespaced logger, e.g. ``get_logger("vision_ai.detectors.person")``."""
    configure_logging()
    return logging.getLogger(name)


class PipelineLoggingHook:
    """A ``PipelineHook`` that logs stage start/end/timing/error via Rich. No I/O beyond logging."""

    def __init__(self) -> None:
        self._logger = get_logger("vision_ai.pipeline")

    def before_run(self, context) -> None:
        self._logger.info("[bold cyan]run %s[/] starting (image=%sx%s)", context.run_id, *context.image_shape)

    def before_stage(self, stage, context) -> None:
        self._logger.debug("stage '%s' starting", stage.name)

    def after_stage(self, stage, result, context) -> None:
        self._logger.info(
            "stage '[bold]%s[/]' -> %d detections in %.1fms", stage.name, len(result.boxes), result.timing_ms
        )

    def after_run(self, context, result) -> None:
        self._logger.info("[bold green]run %s[/] complete", result.run_id)
