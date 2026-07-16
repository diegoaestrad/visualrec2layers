"""Context-manager timers used by benchmark.py and detector implementations."""

from __future__ import annotations

import time
from contextlib import contextmanager
from typing import Iterator


@contextmanager
def timer() -> Iterator[dict]:
    """Yields a dict that gets an ``elapsed_ms`` key populated on exit."""
    state: dict = {}
    start = time.perf_counter()
    try:
        yield state
    finally:
        state["elapsed_ms"] = (time.perf_counter() - start) * 1000.0
