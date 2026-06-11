"""Logging and timing helpers for reproducible command-line runs."""

from __future__ import annotations

import logging
import time
from collections.abc import Iterator
from contextlib import contextmanager


def configure_logging(level: int = logging.INFO) -> None:
    """Configure concise console logging once for the application."""
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
        force=True,
    )


@contextmanager
def timed_stage(name: str, logger: logging.Logger) -> Iterator[None]:
    """Log elapsed time for a named pipeline stage."""
    started = time.perf_counter()
    logger.info("Starting %s...", name)
    try:
        yield
    finally:
        elapsed = time.perf_counter() - started
        logger.info("Finished %s in %.2f seconds.", name, elapsed)
