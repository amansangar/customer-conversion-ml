"""Exploratory data analysis outputs."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd


def create_eda_outputs(
    features: pd.DataFrame,
    target: pd.Series,
    output_dir: Path,
) -> None:
    """Save lightweight EDA tables and charts."""
    output_dir.mkdir(parents=True, exist_ok=True)

    target_counts = (
        target.value_counts()
        .rename(index={0: "no_conversion", 1: "conversion"})
        .rename_axis("class")
        .reset_index(name="count")
    )
    target_counts["percentage"] = target_counts["count"] / len(target)
    target_counts.to_csv(output_dir / "class_balance.csv", index=False)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(target_counts["class"], target_counts["count"], color=["#486581", "#2f855a"])
    ax.set_title("Target Class Balance")
    ax.set_xlabel("Target class")
    ax.set_ylabel("Number of customers")
    for index, row in target_counts.iterrows():
        ax.text(
            index, row["count"], f"{row['percentage']:.1%}", ha="center", va="bottom"
        )
    fig.tight_layout()
    fig.savefig(output_dir / "target_distribution.png", dpi=150)
    plt.close(fig)

    missing_unknown_rows = []
    for column in features.columns:
        series = features[column]
        unknown_count = 0
        if series.dtype == "object":
            unknown_count = int(series.astype(str).str.lower().eq("unknown").sum())
        missing_count = int(series.isna().sum())
        missing_unknown_rows.append(
            {
                "feature": column,
                "missing_count": missing_count,
                "missing_percent": missing_count / len(features),
                "unknown_count": unknown_count,
                "unknown_percent": unknown_count / len(features),
            }
        )
    pd.DataFrame(missing_unknown_rows).sort_values(
        ["missing_count", "unknown_count"],
        ascending=False,
    ).to_csv(output_dir / "missing_unknown_summary.csv", index=False)

    numerical_summary = features.select_dtypes(include=["number", "bool"]).describe().T
    numerical_summary.to_csv(output_dir / "numerical_feature_summary.csv")

    categorical_rows = []
    for column in features.select_dtypes(exclude=["number", "bool"]).columns:
        counts = features[column].astype(str).value_counts(dropna=False)
        categorical_rows.append(
            {
                "feature": column,
                "unique_values": int(counts.size),
                "most_common_value": counts.index[0],
                "most_common_count": int(counts.iloc[0]),
                "most_common_percent": float(counts.iloc[0] / len(features)),
            }
        )
    pd.DataFrame(categorical_rows).to_csv(
        output_dir / "categorical_feature_summary.csv",
        index=False,
    )
