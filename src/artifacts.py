"""Filesystem artifact helpers for the ML pipeline."""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .plots import save_confusion_matrix


def slugify(value: str) -> str:
    """Create a filesystem-friendly name."""
    slug = re.sub(r"[^a-z0-9]+", "_", value.lower())
    return slug.strip("_")


def clean_output_dir(output_dir: Path) -> None:
    """Remove generated files from an output directory after safety checks."""
    resolved = output_dir.resolve()
    project_root = Path(__file__).resolve().parents[1]
    forbidden = {project_root, project_root.parent, Path.home().resolve()}
    if resolved in forbidden or resolved.anchor == str(resolved):
        raise ValueError(f"Refusing to clean unsafe output directory: {resolved}")

    if not resolved.exists():
        return

    for child in resolved.iterdir():
        if child.is_dir():
            shutil.rmtree(child)
        else:
            child.unlink()


def make_json_safe(value: Any) -> Any:
    """Convert common scientific Python values into JSON-serialisable objects."""
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): make_json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [make_json_safe(item) for item in value]
    if isinstance(value, tuple):
        return [make_json_safe(item) for item in value]
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    return value


def write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write readable JSON with scientific Python values converted safely."""
    path.write_text(
        json.dumps(make_json_safe(payload), indent=2),
        encoding="utf-8",
    )


def save_all_confusion_matrices(
    artifacts: dict[str, dict[str, object]],
    output_dir: Path,
) -> pd.DataFrame:
    """Save confusion matrix plots and a table for every model."""
    rows: list[dict[str, int | str]] = []
    for model_name, artifact in artifacts.items():
        matrix = np.asarray(artifact["confusion_matrix"])
        tn, fp, fn, tp = matrix.ravel()
        rows.append(
            {
                "model": model_name,
                "true_negative": int(tn),
                "false_positive": int(fp),
                "false_negative": int(fn),
                "true_positive": int(tp),
            }
        )
        save_confusion_matrix(
            matrix,
            output_dir / f"confusion_matrix_{slugify(model_name)}.png",
            title=f"Confusion Matrix - {model_name}",
        )
    return pd.DataFrame(rows)
