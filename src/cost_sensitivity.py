"""Cost-sensitivity analysis for ranked marketing contact strategies."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .business_analysis import lead_prioritisation_analysis


def run_cost_sensitivity_analysis(
    y_true: pd.Series,
    y_score: np.ndarray,
    output_dir: Path,
    cost_values: tuple[float, ...] = (2.0, 5.0, 10.0),
    conversion_values: tuple[float, ...] = (50.0, 100.0, 200.0),
) -> pd.DataFrame:
    """Compare lead-ranking value under several illustrative assumptions."""
    frames: list[pd.DataFrame] = []
    for cost_per_contact in cost_values:
        for value_per_conversion in conversion_values:
            frame = lead_prioritisation_analysis(
                y_true,
                y_score,
                cost_per_contact=cost_per_contact,
                value_per_conversion=value_per_conversion,
            )
            frame["scenario"] = (
                f"cost_{cost_per_contact:g}_value_{value_per_conversion:g}"
            )
            frames.append(frame)

    result = pd.concat(frames, ignore_index=True)
    result.to_csv(output_dir / "cost_sensitivity_analysis.csv", index=False)
    save_cost_sensitivity_summary(
        result,
        output_dir / "cost_sensitivity_summary.png",
    )
    return result


def save_cost_sensitivity_summary(
    sensitivity_df: pd.DataFrame,
    output_path: Path,
) -> None:
    """Save a compact chart of net value by targeting strategy and scenario."""
    plot_data = sensitivity_df.copy()
    plot_data["strategy"] = (
        plot_data["segment"].str.replace("_", " ").str.replace("percent", "%")
    )
    plot_data["scenario_label"] = (
        "C"
        + plot_data["cost_per_contact"].map("{:g}".format)
        + " / V"
        + plot_data["value_per_conversion"].map("{:g}".format)
    )

    pivot = plot_data.pivot_table(
        index="scenario_label",
        columns="strategy",
        values="estimated_net_value",
        aggfunc="first",
    )
    ordered_columns = [
        column
        for column in ["top 10 %", "top 20 %", "top 30 %", "all customers"]
        if column in pivot.columns
    ]
    pivot = pivot[ordered_columns]

    fig, ax = plt.subplots(figsize=(10, 6))
    pivot.plot(kind="bar", ax=ax)
    ax.set_xlabel("Cost/value scenario")
    ax.set_ylabel("Estimated net value")
    ax.set_title("Cost-Sensitivity of Ranked Contact Strategies")
    ax.tick_params(axis="x", rotation=35)
    ax.legend(title="Strategy")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
