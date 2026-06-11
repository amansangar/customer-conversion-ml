"""CLI entry point for the customer conversion ML project."""

from __future__ import annotations

from .cli import RunOptions, options_from_args, parse_args
from .model_selection import (
    selected_business_thresholds_frame,
    selected_thresholds_frame,
)
from .pipeline_runner import run


def main() -> None:
    """Run the pipeline from command-line arguments."""
    run(options_from_args(parse_args()))


if __name__ == "__main__":
    main()


__all__ = [
    "RunOptions",
    "main",
    "options_from_args",
    "parse_args",
    "run",
    "selected_business_thresholds_frame",
    "selected_thresholds_frame",
]
