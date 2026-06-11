"""Create a clean coursework/code submission zip."""

from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT_DIR / "dist" / "customer-conversion-ml-submission.zip"

EXCLUDED_DIRS = {
    ".git",
    ".venv",
    ".pytest_cache",
    ".ruff_cache",
    "__pycache__",
    "dist",
}
EXCLUDED_PATH_PARTS = {
    ("data", "bank"),
    ("data", "bank-additional"),
}
EXCLUDED_SUFFIXES = {
    ".pyc",
    ".pyo",
    ".zip",
}
EXCLUDED_OUTPUT_SUFFIXES = {
    ".joblib",
}
EXCLUDED_OUTPUT_NAMES = {
    "predictions.csv",
    "predictions_sample.csv",
}


def should_exclude(path: Path, include_outputs: bool = False) -> bool:
    """Return True if a path should be left out of the submission zip."""
    relative = path.relative_to(ROOT_DIR)
    parts = relative.parts

    if any(part in EXCLUDED_DIRS for part in parts):
        return True
    if path.suffix.lower() in EXCLUDED_SUFFIXES:
        return True
    if any(
        tuple(parts[: len(excluded)]) == excluded for excluded in EXCLUDED_PATH_PARTS
    ):
        return True
    if parts and parts[0] == "outputs":
        if not include_outputs:
            return True
        if path.suffix.lower() in EXCLUDED_OUTPUT_SUFFIXES:
            return True
        if path.name in EXCLUDED_OUTPUT_NAMES:
            return True
    return False


def create_submission_zip(output_path: Path, include_outputs: bool = False) -> Path:
    """Create a clean zip archive of the project."""
    output_path = output_path.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(output_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(ROOT_DIR.rglob("*")):
            if (
                path == output_path
                or path.is_dir()
                or should_exclude(path, include_outputs)
            ):
                continue
            archive.write(path, path.relative_to(ROOT_DIR))

    return output_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create a clean submission zip.")
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Path to the zip file to create.",
    )
    parser.add_argument(
        "--include-outputs",
        action="store_true",
        help="Include lightweight generated outputs, excluding large model artifacts.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output = create_submission_zip(args.output, include_outputs=args.include_outputs)
    print(f"Submission zip created: {output}")


if __name__ == "__main__":
    main()
