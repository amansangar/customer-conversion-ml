"""Data loading and cleaning utilities for the UCI Bank Marketing dataset."""

from __future__ import annotations

import re
import shutil
import zipfile
from dataclasses import dataclass
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlretrieve

import pandas as pd

from .config import (
    DATA_DIR,
    DATA_URL,
    DATA_ZIP_PATH,
    LEAKAGE_COLUMNS,
    PREFERRED_DATA_FILES,
    TARGET_COLUMN,
    ensure_project_directories,
)


@dataclass(frozen=True)
class LoadedDataset:
    """Container returned after loading and preparing the dataset."""

    features: pd.DataFrame
    target: pd.Series
    source_path: Path
    dropped_columns: list[str]


def clean_column_name(name: str) -> str:
    """Convert dataset column names to simple snake_case labels."""
    cleaned = name.strip().lower()
    cleaned = re.sub(r"[\s.\-/]+", "_", cleaned)
    cleaned = re.sub(r"[^a-z0-9_]", "", cleaned)
    cleaned = re.sub(r"_+", "_", cleaned)
    return cleaned.strip("_")


def clean_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of the dataframe with cleaned column names."""
    renamed = {column: clean_column_name(str(column)) for column in df.columns}
    return df.rename(columns=renamed)


def find_dataset_file(data_dir: Path = DATA_DIR) -> Path | None:
    """Find a supported Bank Marketing CSV file, preferring the full dataset."""
    for filename in PREFERRED_DATA_FILES:
        direct_path = data_dir / filename
        if direct_path.exists():
            return direct_path

    for filename in PREFERRED_DATA_FILES:
        matches = sorted(data_dir.rglob(filename))
        if matches:
            return matches[0]

    return None


def extract_zip_recursively(zip_path: Path, destination: Path) -> None:
    """Extract a zip file and any zip files it contains."""
    pending = [zip_path.resolve()]
    extracted: set[Path] = set()

    while pending:
        current_zip = pending.pop(0)
        if current_zip in extracted:
            continue

        extract_to = destination
        if current_zip != zip_path.resolve():
            extract_to = current_zip.with_suffix("")
        extract_to.mkdir(parents=True, exist_ok=True)

        with zipfile.ZipFile(current_zip, "r") as zip_file:
            zip_file.extractall(extract_to)

        extracted.add(current_zip)

        for nested_zip in sorted(extract_to.rglob("*.zip")):
            nested_zip = nested_zip.resolve()
            if nested_zip not in extracted:
                pending.append(nested_zip)


def download_dataset(data_dir: Path = DATA_DIR) -> Path | None:
    """Download and extract the UCI dataset, returning a located CSV path."""
    ensure_project_directories()
    data_dir.mkdir(parents=True, exist_ok=True)
    zip_path = data_dir / DATA_ZIP_PATH.name
    try:
        urlretrieve(DATA_URL, zip_path)
    except (OSError, URLError) as exc:
        raise FileNotFoundError(
            "The dataset was not found locally and automatic download failed. "
            "Please follow the manual instructions in data/README.md."
        ) from exc

    extract_zip_recursively(zip_path, data_dir)

    located = find_dataset_file(data_dir)
    if located is None:
        return None

    # Keep a convenient root-level copy so the project visibly supports the
    # requested data/bank-additional-full.csv style paths.
    root_copy = data_dir / located.name
    if located.resolve() != root_copy.resolve():
        shutil.copy2(located, root_copy)
        return root_copy
    return located


def detect_separator(csv_path: Path) -> str:
    """Detect whether the CSV is semicolon or comma separated."""
    first_line = csv_path.read_text(encoding="utf-8", errors="ignore").splitlines()[0]
    return ";" if first_line.count(";") >= first_line.count(",") else ","


def read_bank_csv(csv_path: Path) -> pd.DataFrame:
    """Read a Bank Marketing CSV file with the correct delimiter."""
    separator = detect_separator(csv_path)
    return pd.read_csv(csv_path, sep=separator)


def load_bank_marketing_data(
    download_if_missing: bool = True,
    data_dir: Path = DATA_DIR,
    dataset_path: Path | None = None,
) -> LoadedDataset:
    """Load the Bank Marketing data, convert the target, and drop leakage columns."""
    ensure_project_directories()

    csv_path = dataset_path
    if csv_path is not None and not csv_path.exists():
        raise FileNotFoundError(f"Dataset file was not found: {csv_path}")

    if csv_path is None:
        csv_path = find_dataset_file(data_dir)
    if csv_path is None and download_if_missing:
        csv_path = download_dataset(data_dir)

    if csv_path is None:
        raise FileNotFoundError(
            "No supported dataset file was found. Add one of these files to data/: "
            + ", ".join(PREFERRED_DATA_FILES)
        )

    df = clean_column_names(read_bank_csv(csv_path))
    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"Expected target column '{TARGET_COLUMN}' was not found.")

    target = (
        df[TARGET_COLUMN].astype(str).str.strip().str.lower().map({"yes": 1, "no": 0})
    )
    if target.isna().any():
        bad_values = sorted(df.loc[target.isna(), TARGET_COLUMN].astype(str).unique())
        raise ValueError(f"Unexpected target values in '{TARGET_COLUMN}': {bad_values}")

    dropped_columns = [column for column in LEAKAGE_COLUMNS if column in df.columns]
    features = df.drop(columns=[TARGET_COLUMN, *dropped_columns])

    return LoadedDataset(
        features=features,
        target=target.astype(int).rename(TARGET_COLUMN),
        source_path=csv_path,
        dropped_columns=dropped_columns,
    )
