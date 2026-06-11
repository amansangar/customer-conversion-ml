"""Generate a report-ready screenshot pack from real project outputs.

The script runs the project commands, captures real terminal output, and renders
tables/source snippets into PNG files using Python-only tooling.
"""

from __future__ import annotations

import csv
import json
import shutil
import subprocess
import sys
import textwrap
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.font_manager as font_manager
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

ROOT_DIR = Path(__file__).resolve().parents[1]
OUTPUTS_DIR = ROOT_DIR / "outputs"
DATA_DIR = ROOT_DIR / "data"
ASSETS_DIR = ROOT_DIR / "report_assets"
SCREENSHOTS_DIR = ASSETS_DIR / "screenshots"
REPORT_FIGURES_DIR = SCREENSHOTS_DIR / "report_figures"
OUTPUT_TABLES_DIR = SCREENSHOTS_DIR / "output_tables"
TERMINAL_OUTPUTS_DIR = SCREENSHOTS_DIR / "terminal_outputs"
CODE_SNIPPETS_DIR = SCREENSHOTS_DIR / "code_snippets"
PRESENTATION_DIR = SCREENSHOTS_DIR / "presentation"
LOGS_DIR = ASSETS_DIR / "command_logs"

EXCLUDED_TREE_DIRS = {
    ".git",
    ".venv",
    ".pytest_cache",
    ".ruff_cache",
    "__pycache__",
    "dist",
    "report_assets",
}


@dataclass
class ManifestRow:
    """One generated or missing screenshot manifest row."""

    category: str
    filename: str
    path: str
    source: str
    status: str
    caption: str
    recommended_use: str


MANIFEST: list[ManifestRow] = []


def main() -> None:
    """Run commands and create all screenshot assets."""
    create_folders()
    command_results = run_required_commands()
    write_code_quality_checks(command_results)

    create_report_figures()
    create_output_table_screenshots(command_results)
    create_terminal_output_screenshots(command_results)
    create_code_snippet_screenshots()
    create_presentation_screenshots()
    write_manifest()
    write_index()

    missing = [row for row in MANIFEST if row.status == "missing"]
    print(f"Screenshot pack saved to: {ASSETS_DIR}")
    print(f"Manifest rows: {len(MANIFEST)}")
    print(f"Missing optional screenshots: {len(missing)}")
    if missing:
        for row in missing:
            print(f"- {row.category}/{row.filename}: {row.source}")


def create_folders() -> None:
    """Create the requested screenshot pack folder structure."""
    for folder in [
        REPORT_FIGURES_DIR,
        OUTPUT_TABLES_DIR,
        TERMINAL_OUTPUTS_DIR,
        CODE_SNIPPETS_DIR,
        PRESENTATION_DIR,
        LOGS_DIR,
    ]:
        folder.mkdir(parents=True, exist_ok=True)


def run_required_commands() -> dict[str, dict[str, object]]:
    """Run required commands and return captured outputs."""
    commands = {
        "pytest": [
            "python",
            "-m",
            "pytest",
            "-q",
        ],
        "training": [
            "python",
            "-m",
            "src.main",
            "--mode",
            "full",
            "--clean-output",
            "--cv-folds",
            "2",
            "--hyperparameter-iter",
            "2",
            "--hyperparameter-folds",
            "2",
            "--calibration-folds",
            "2",
            "--permutation-max-rows",
            "200",
            "--permutation-repeats",
            "1",
        ],
        "prediction": [
            "python",
            "-m",
            "src.predict",
            "--input",
            "data/prediction_template.csv",
            "--output",
            "outputs/template_predictions.csv",
            "--model-path",
            "outputs/best_model.joblib",
        ],
        "black": [
            "python",
            "-m",
            "black",
            "--check",
            ".",
        ],
        "ruff": [
            "python",
            "-m",
            "ruff",
            "check",
            ".",
        ],
    }

    results: dict[str, dict[str, object]] = {}
    for name, command in commands.items():
        print(f"Running: {' '.join(command)}")
        completed = subprocess.run(
            [sys.executable if part == "python" else part for part in command],
            cwd=ROOT_DIR,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        output = completed.stdout + completed.stderr
        log_path = LOGS_DIR / f"{name}.txt"
        log_path.write_text(
            f"$ {' '.join(command)}\n\n{output}",
            encoding="utf-8",
        )
        results[name] = {
            "command": " ".join(command),
            "returncode": completed.returncode,
            "output": output,
            "log_path": log_path,
        }
        if completed.returncode != 0:
            print(f"Command failed ({name}). Output saved to {log_path}")
            if name in {"pytest", "training", "prediction"}:
                print("Critical command failed; screenshots will show failure output.")
    return results


def write_code_quality_checks(command_results: dict[str, dict[str, object]]) -> None:
    """Write an output file summarising actual command/check status."""
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    checks = [
        ("Tests", "python -m pytest -q", command_results["pytest"]),
        (
            "Training run",
            command_results["training"]["command"],
            command_results["training"],
        ),
        (
            "Prediction demo",
            command_results["prediction"]["command"],
            command_results["prediction"],
        ),
        ("Black formatting", "python -m black --check .", command_results["black"]),
        ("Ruff linting", "python -m ruff check .", command_results["ruff"]),
    ]
    rows = []
    for check_name, command, result in checks:
        status = "passed" if int(result["returncode"]) == 0 else "failed"
        rows.append(
            {
                "check": check_name,
                "command": command,
                "status": status,
                "return_code": int(result["returncode"]),
            }
        )

    quality_df = pd.DataFrame(rows)
    quality_df.to_csv(OUTPUTS_DIR / "code_quality_checks.csv", index=False)
    (OUTPUTS_DIR / "code_quality_checks.json").write_text(
        json.dumps(
            {
                "all_checks_passed": bool((quality_df["status"] == "passed").all()),
                "passed_checks": int((quality_df["status"] == "passed").sum()),
                "total_checks": int(len(quality_df)),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    lines = [
        "# Code Quality Checks",
        "",
        "| Check | Command | Status | Return code |",
        "| --- | --- | --- | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| {row['check']} | `{row['command']}` | {row['status']} | "
            f"{row['return_code']} |"
        )
    (OUTPUTS_DIR / "code_quality_checks.md").write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )


def create_report_figures() -> None:
    """Copy or generate report figure PNGs."""
    best_model_name = get_best_model_name()
    figure_specs = [
        (
            "02_model_comparison_f1.png",
            OUTPUTS_DIR / "model_comparison_f1.png",
            "Model comparison by F1-score.",
            True,
        ),
        (
            "03_confusion_matrix_best_model.png",
            OUTPUTS_DIR / "confusion_matrix_best_model.png",
            f"Confusion matrix for the selected {best_model_name} model.",
            True,
        ),
        (
            "04_roc_curve_best_model.png",
            OUTPUTS_DIR / "roc_curve_best_model.png",
            f"ROC curve for the selected {best_model_name} model.",
            True,
        ),
        (
            "05_precision_recall_curve_best_model.png",
            OUTPUTS_DIR / "precision_recall_curve_best_model.png",
            f"Precision-recall curve for the selected {best_model_name} model.",
            True,
        ),
        (
            "06_lift_chart.png",
            OUTPUTS_DIR / "lift_chart.png",
            "Lift chart showing lead-prioritisation performance.",
            True,
        ),
        (
            "07_cost_sensitivity_summary.png",
            OUTPUTS_DIR / "cost_sensitivity_summary.png",
            "Cost-sensitivity analysis under different contact-cost and conversion-value assumptions.",
            True,
        ),
        (
            "08_feature_importance_top10.png",
            OUTPUTS_DIR / "feature_importance_top10.png",
            "Top 10 permutation feature importances.",
            True,
        ),
        (
            "09_model_comparison_roc_auc.png",
            OUTPUTS_DIR / "model_comparison_roc_auc.png",
            "Model comparison by ROC-AUC.",
            True,
        ),
        (
            "10_calibration_curve.png",
            OUTPUTS_DIR / "calibration_curve.png",
            "Calibration curve for the selected model.",
            False,
        ),
        (
            "11_learning_curve.png",
            OUTPUTS_DIR / "learning_curve_best_model.png",
            "Learning curve for the selected model.",
            False,
        ),
        (
            "12_threshold_tuning_comparison.png",
            OUTPUTS_DIR / "threshold_comparison_best_model.png",
            "Threshold tuning comparison for the selected model.",
            False,
        ),
    ]

    target_output = REPORT_FIGURES_DIR / "01_target_class_distribution.png"
    source = OUTPUTS_DIR / "target_class_distribution.png"
    if source.exists():
        copy_png(
            source,
            target_output,
            "report_figures",
            "Target variable class distribution showing imbalance between non-converters and converters.",
            "Main report dataset section",
        )
    else:
        generate_target_distribution(target_output)

    for filename, source_path, caption, critical in figure_specs:
        target_path = REPORT_FIGURES_DIR / filename
        if source_path.exists():
            copy_png(
                source_path,
                target_path,
                "report_figures",
                caption,
                "Main report figure",
            )
        elif filename == "12_threshold_tuning_comparison.png":
            created = generate_threshold_tuning_plot(target_path)
            add_manifest(
                "report_figures",
                filename,
                target_path,
                "outputs/threshold_tuning.csv",
                "created" if created else "missing",
                caption,
                "Main report or appendix",
            )
        else:
            if critical:
                raise FileNotFoundError(
                    f"Required figure source missing: {source_path}"
                )
            add_manifest(
                "report_figures",
                filename,
                target_path,
                str(source_path.relative_to(ROOT_DIR)),
                "missing",
                caption,
                "Optional appendix figure",
            )


def copy_png(
    source_path: Path,
    target_path: Path,
    category: str,
    caption: str,
    recommended_use: str,
) -> None:
    """Copy a PNG and record it in the manifest."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source_path, target_path)
    add_manifest(
        category,
        target_path.name,
        target_path,
        str(source_path.relative_to(ROOT_DIR)),
        "created",
        caption,
        recommended_use,
    )


def generate_target_distribution(output_path: Path) -> None:
    """Generate target class distribution directly from the Bank Marketing CSV."""
    data_path = DATA_DIR / "bank-additional-full.csv"
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset missing for target distribution: {data_path}")
    df = read_csv_auto(data_path)
    target = df["y"].astype(str).str.strip().str.lower()
    counts = target.value_counts().reindex(["no", "yes"]).fillna(0)
    labels = ["No conversion", "Conversion"]
    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.bar(labels, counts.values, color=["#486581", "#2f855a"])
    ax.set_title("Target Class Distribution", fontsize=18, weight="bold")
    ax.set_xlabel("Target class")
    ax.set_ylabel("Number of customers")
    total = counts.sum()
    for bar, count in zip(bars, counts.values, strict=False):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{int(count):,}\n{count / total:.1%}",
            ha="center",
            va="bottom",
            fontsize=12,
        )
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
    add_manifest(
        "report_figures",
        output_path.name,
        output_path,
        "data/bank-additional-full.csv",
        "created",
        "Target variable class distribution showing imbalance between non-converters and converters.",
        "Main report dataset section",
    )


def generate_threshold_tuning_plot(output_path: Path) -> bool:
    """Generate a threshold plot from CSV if the PNG was not produced."""
    source = OUTPUTS_DIR / "threshold_tuning.csv"
    if not source.exists():
        return False
    threshold_df = pd.read_csv(source)
    model_name = get_best_model_name()
    plot_df = threshold_df[threshold_df["model"] == model_name]
    if plot_df.empty:
        return False
    fig, ax = plt.subplots(figsize=(10, 6))
    for metric in ["precision", "recall", "f1"]:
        ax.plot(plot_df["threshold"], plot_df[metric], label=metric)
    ax.set_title(f"Threshold Tuning - {model_name}", fontsize=16, weight="bold")
    ax.set_xlabel("Threshold")
    ax.set_ylabel("Metric")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
    return True


def create_output_table_screenshots(
    command_results: dict[str, dict[str, object]],
) -> None:
    """Render required output tables into PNG screenshots."""
    model_metrics = required_csv("model_metrics.csv")
    metric_cols = [
        "model",
        "selected_by_validation",
        "threshold",
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "pr_auc",
    ]
    table = model_metrics[[col for col in metric_cols if col in model_metrics.columns]]
    table = format_numeric_columns(table)
    render_dataframe_image(
        table,
        OUTPUT_TABLES_DIR / "01_model_metrics_table.png",
        "Model Metrics - Final Test Evaluation",
        highlight_column="selected_by_validation",
        source="outputs/model_metrics.csv",
        caption="Final model metrics with validation-selected best model marked.",
        recommended_use="Main report results section",
    )

    business = required_csv("business_impact.csv")
    business_cols = [
        "segment",
        "customers_contacted",
        "actual_conversions",
        "actual_conversion_rate",
        "lift_vs_overall",
        "estimated_net_value",
    ]
    business_table = business[[col for col in business_cols if col in business.columns]]
    render_dataframe_image(
        format_numeric_columns(business_table),
        OUTPUT_TABLES_DIR / "02_business_impact_table.png",
        "Business Impact - Lead Prioritisation",
        source="outputs/business_impact.csv",
        caption="Conversion rate, lift and estimated net value by ranked contact group.",
        recommended_use="Main report business interpretation section",
    )

    cost = required_csv("cost_sensitivity_analysis.csv")
    best_cost = (
        cost.sort_values("estimated_net_value", ascending=False)
        .groupby(["cost_per_contact", "value_per_conversion"], as_index=False)
        .first()
    )
    best_cost = best_cost[
        [
            "cost_per_contact",
            "value_per_conversion",
            "segment",
            "actual_conversion_rate",
            "lift_vs_overall",
            "estimated_net_value",
        ]
    ]
    render_dataframe_image(
        format_numeric_columns(best_cost),
        OUTPUT_TABLES_DIR / "03_cost_sensitivity_table.png",
        "Cost-Sensitivity Summary - Best Strategy per Scenario",
        source="outputs/cost_sensitivity_analysis.csv",
        caption="Best contact strategy under each illustrative cost/value assumption.",
        recommended_use="Appendix or business discussion",
    )

    leakage = required_csv("leakage_demonstration.csv")
    leakage_cols = [
        "experiment",
        "is_leakage_demo",
        "note",
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "pr_auc",
    ]
    render_dataframe_image(
        format_numeric_columns(
            leakage[[col for col in leakage_cols if col in leakage.columns]]
        ),
        OUTPUT_TABLES_DIR / "04_leakage_demonstration_table.png",
        "Leakage Demonstration - Duration Excluded vs Included",
        source="outputs/leakage_demonstration.csv",
        caption="Duration-included model is clearly marked as demonstration only.",
        recommended_use="Main report methodology or appendix",
    )

    fairness = required_csv("fairness_slice_analysis.csv")
    if "slice_name" in fairness.columns:
        fairness = fairness[fairness["slice_name"].eq("age_group")].copy()
    fairness_cols = [
        "slice_value",
        "customer_count",
        "actual_conversion_rate",
        "predicted_positive_rate",
        "precision",
        "recall",
    ]
    render_dataframe_image(
        format_numeric_columns(
            fairness[[col for col in fairness_cols if col in fairness.columns]].head(12)
        ),
        OUTPUT_TABLES_DIR / "05_fairness_slice_analysis_table.png",
        "Fairness Slice Diagnostic - Age Groups",
        source="outputs/fairness_slice_analysis.csv",
        caption="Simple age-group diagnostic showing conversion and prediction rates.",
        recommended_use="Ethics section or appendix",
    )

    feature_importance = required_csv("feature_importance.csv").head(10)
    render_dataframe_image(
        format_numeric_columns(feature_importance),
        OUTPUT_TABLES_DIR / "06_feature_importance_table.png",
        "Top 10 Permutation Feature Importances",
        source="outputs/feature_importance.csv",
        caption="Top original features by permutation importance.",
        recommended_use="Main report explainability section",
    )

    run_summary_table = create_run_summary_table(command_results)
    render_dataframe_image(
        run_summary_table,
        OUTPUT_TABLES_DIR / "07_run_summary_table.png",
        "Run Summary",
        source="outputs/run_summary.json",
        caption="Key reproducibility and final model run details.",
        recommended_use="Appendix or presentation evidence",
    )

    quality_text = (OUTPUTS_DIR / "code_quality_checks.md").read_text(encoding="utf-8")
    render_text_image(
        quality_text,
        OUTPUT_TABLES_DIR / "08_code_quality_checks_table.png",
        "outputs/code_quality_checks.md",
        source="outputs/code_quality_checks.md",
        category="output_tables",
        caption="Code quality and command status summary from real checks.",
        recommended_use="Appendix evidence",
        dark=False,
    )


def create_run_summary_table(
    command_results: dict[str, dict[str, object]],
) -> pd.DataFrame:
    """Create a compact run summary dataframe."""
    run_summary_path = OUTPUTS_DIR / "run_summary.json"
    if not run_summary_path.exists():
        raise FileNotFoundError("Critical output missing: outputs/run_summary.json")
    summary = json.loads(run_summary_path.read_text(encoding="utf-8"))
    metrics = pd.read_csv(OUTPUTS_DIR / "model_metrics.csv")
    selected = metrics[
        metrics.get("selected_by_validation", False).astype(str).eq("True")
    ]
    if selected.empty:
        selected = metrics[metrics["model"].eq(summary.get("best_model_name"))]
    best_row = selected.iloc[0] if not selected.empty else metrics.iloc[0]
    business = pd.read_csv(OUTPUTS_DIR / "business_impact.csv")
    top_10 = business[business["segment"].eq("top_10_percent")].iloc[0]

    checks = []
    for key in ["pytest", "black", "ruff"]:
        status = "passed" if int(command_results[key]["returncode"]) == 0 else "failed"
        checks.append(f"{key}: {status}")

    rows = [
        ("mode", summary.get("mode", "")),
        ("rows used", summary.get("row_count", "")),
        ("best model", summary.get("best_model_name", "")),
        ("selected threshold", f"{float(best_row['threshold']):.2f}"),
        ("test F1", f"{float(best_row['f1']):.4f}"),
        ("test ROC-AUC", f"{float(best_row['roc_auc']):.4f}"),
        ("test PR-AUC", f"{float(best_row['pr_auc']):.4f}"),
        ("top 10% conversion rate", f"{float(top_10['actual_conversion_rate']):.4f}"),
        ("tests/code checks", "; ".join(checks)),
    ]
    return pd.DataFrame(rows, columns=["field", "value"])


def create_terminal_output_screenshots(
    command_results: dict[str, dict[str, object]],
) -> None:
    """Render terminal command output screenshots."""
    render_text_image(
        command_log_text(command_results["pytest"]),
        TERMINAL_OUTPUTS_DIR / "01_pytest_passed.png",
        "Terminal - pytest",
        source=str(Path(command_results["pytest"]["log_path"]).relative_to(ROOT_DIR)),
        category="terminal_outputs",
        caption="Real pytest command output.",
        recommended_use="Presentation and appendix",
        dark=True,
    )
    render_text_image(
        tail_command_log(command_results["training"], lines=45),
        TERMINAL_OUTPUTS_DIR / "02_training_run_completed.png",
        "Terminal - full training run",
        source=str(Path(command_results["training"]["log_path"]).relative_to(ROOT_DIR)),
        category="terminal_outputs",
        caption="Real full training command output showing final summary.",
        recommended_use="Presentation evidence",
        dark=True,
    )
    render_text_image(
        command_log_text(command_results["prediction"]),
        TERMINAL_OUTPUTS_DIR / "03_prediction_demo_completed.png",
        "Terminal - prediction demo",
        source=str(
            Path(command_results["prediction"]["log_path"]).relative_to(ROOT_DIR)
        ),
        category="terminal_outputs",
        caption="Real prediction demo command output.",
        recommended_use="Presentation evidence",
        dark=True,
    )
    tree_text = generate_project_tree()
    render_text_image(
        tree_text,
        TERMINAL_OUTPUTS_DIR / "04_project_tree.png",
        "Project tree",
        source="current project folder",
        category="terminal_outputs",
        caption="Project tree generated from the current folder.",
        recommended_use="Presentation and appendix",
        dark=True,
    )


def create_code_snippet_screenshots() -> None:
    """Render required source-code snippet screenshots."""
    snippet_specs = [
        (
            "01_preprocessing_column_transformer.png",
            ROOT_DIR / "src" / "preprocessing.py",
            "def create_preprocessor",
            90,
            "ColumnTransformer preprocessing pipeline.",
            "Main report methodology or appendix",
        ),
        (
            "02_model_dictionary.png",
            ROOT_DIR / "src" / "train_models.py",
            "def create_model_dict",
            95,
            "Model dictionary containing baseline and supervised classifiers.",
            "Main report methodology",
        ),
        (
            "03_validation_model_selection.png",
            ROOT_DIR / "src" / "model_selection.py",
            "def select_best_model_by_validation",
            70,
            "Validation F1 model selection logic.",
            "Main report methodology",
        ),
        (
            "04_evaluation_metrics.png",
            ROOT_DIR / "src" / "evaluate.py",
            "def evaluate_model",
            75,
            "Evaluation metrics calculation code.",
            "Appendix",
        ),
        (
            "05_business_lead_ranking.png",
            ROOT_DIR / "src" / "business_analysis.py",
            "def lead_prioritisation_analysis",
            90,
            "Lead ranking and top percentage business analysis code.",
            "Main report business interpretation",
        ),
        (
            "06_cost_sensitivity_code.png",
            ROOT_DIR / "src" / "cost_sensitivity.py",
            "def run_cost_sensitivity_analysis",
            90,
            "Cost-sensitivity scenario analysis code.",
            "Appendix or business section",
        ),
        (
            "07_leakage_experiment_code.png",
            ROOT_DIR / "src" / "leakage_experiment.py",
            "def run_leakage_experiment",
            115,
            "Duration leakage demonstration code.",
            "Appendix or methodology",
        ),
        (
            "08_prediction_script_code.png",
            ROOT_DIR / "src" / "predict.py",
            "def score_csv",
            115,
            "Prediction script scoring and validation code.",
            "Presentation or appendix",
        ),
        (
            "09_tests_code.png",
            ROOT_DIR / "tests" / "test_smoke.py",
            "def test_fast_pipeline_integration_outputs_and_artifact",
            115,
            "Representative integration test and leakage-prevention check.",
            "Appendix evidence",
        ),
    ]
    for (
        filename,
        file_path,
        marker,
        max_lines,
        caption,
        recommended_use,
    ) in snippet_specs:
        snippet = extract_code_snippet(file_path, marker, max_lines=max_lines)
        render_code_image(
            snippet,
            CODE_SNIPPETS_DIR / filename,
            str(file_path.relative_to(ROOT_DIR)),
            source=str(file_path.relative_to(ROOT_DIR)),
            caption=caption,
            recommended_use=recommended_use,
        )


def create_presentation_screenshots() -> None:
    """Copy the most useful screenshots into the presentation folder."""
    presentation_specs = [
        ("01_project_tree.png", TERMINAL_OUTPUTS_DIR / "04_project_tree.png"),
        ("02_pytest_passed.png", TERMINAL_OUTPUTS_DIR / "01_pytest_passed.png"),
        (
            "03_training_run_completed.png",
            TERMINAL_OUTPUTS_DIR / "02_training_run_completed.png",
        ),
        (
            "04_model_metrics_table.png",
            OUTPUT_TABLES_DIR / "01_model_metrics_table.png",
        ),
        (
            "05_confusion_matrix.png",
            REPORT_FIGURES_DIR / "03_confusion_matrix_best_model.png",
        ),
        ("06_lift_chart.png", REPORT_FIGURES_DIR / "06_lift_chart.png"),
        (
            "07_business_impact_table.png",
            OUTPUT_TABLES_DIR / "02_business_impact_table.png",
        ),
        (
            "08_leakage_demonstration_table.png",
            OUTPUT_TABLES_DIR / "04_leakage_demonstration_table.png",
        ),
        (
            "09_prediction_demo_completed.png",
            TERMINAL_OUTPUTS_DIR / "03_prediction_demo_completed.png",
        ),
        (
            "10_preprocessing_code.png",
            CODE_SNIPPETS_DIR / "01_preprocessing_column_transformer.png",
        ),
        ("11_model_dictionary_code.png", CODE_SNIPPETS_DIR / "02_model_dictionary.png"),
        (
            "12_validation_selection_code.png",
            CODE_SNIPPETS_DIR / "03_validation_model_selection.png",
        ),
    ]
    for filename, source in presentation_specs:
        target = PRESENTATION_DIR / filename
        if source.exists():
            shutil.copy2(source, target)
            add_manifest(
                "presentation",
                filename,
                target,
                str(source.relative_to(ROOT_DIR)),
                "created",
                "Presentation-ready copy.",
                "Presentation video",
            )
        else:
            add_manifest(
                "presentation",
                filename,
                target,
                str(source.relative_to(ROOT_DIR)),
                "missing",
                "Presentation-ready copy.",
                "Presentation video",
            )


def render_dataframe_image(
    frame: pd.DataFrame,
    output_path: Path,
    title: str,
    *,
    source: str,
    caption: str,
    recommended_use: str,
    highlight_column: str | None = None,
) -> None:
    """Render a dataframe as a readable table PNG."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    display = frame.copy()
    display.columns = [
        str(column).replace("_", " ").title() for column in display.columns
    ]
    display = display.astype(str)
    max_rows = max(1, len(display))
    max_cols = max(1, len(display.columns))
    fig_width = max(14, min(24, max_cols * 2.4))
    fig_height = max(4, min(16, 1.6 + max_rows * 0.62))
    fig, ax = plt.subplots(figsize=(fig_width, fig_height))
    ax.axis("off")
    ax.set_title(title, fontsize=18, fontweight="bold", pad=18)
    table = ax.table(
        cellText=display.values,
        colLabels=display.columns,
        loc="center",
        cellLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 1.55)
    for (row, column), cell in table.get_celld().items():
        cell.set_edgecolor("#d0d7de")
        if row == 0:
            cell.set_facecolor("#1f2937")
            cell.get_text().set_color("white")
            cell.get_text().set_weight("bold")
        elif highlight_column and highlight_column in frame.columns:
            original_col_index = list(frame.columns).index(highlight_column)
            is_selected = str(frame.iloc[row - 1, original_col_index]).lower() == "true"
            if is_selected:
                cell.set_facecolor("#dbeafe")
        elif row % 2 == 0:
            cell.set_facecolor("#f8fafc")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    add_manifest(
        "output_tables",
        output_path.name,
        output_path,
        source,
        "created",
        caption,
        recommended_use,
    )


def render_text_image(
    text: str,
    output_path: Path,
    title: str,
    *,
    source: str,
    category: str,
    caption: str,
    recommended_use: str,
    dark: bool,
) -> None:
    """Render terminal/log/markdown text as a PNG."""
    font = load_mono_font(28)
    title_font = load_mono_font(34)
    wrapped_lines = []
    for line in text.splitlines():
        if not line:
            wrapped_lines.append("")
            continue
        wrapped_lines.extend(
            textwrap.wrap(line, width=112, replace_whitespace=False) or [""]
        )
    wrapped_lines = wrapped_lines[:140]
    line_height = 38
    width = 1800
    height = max(700, 130 + len(wrapped_lines) * line_height)
    bg = "#0b1020" if dark else "#ffffff"
    fg = "#e6edf3" if dark else "#111827"
    accent = "#7dd3fc" if dark else "#1f2937"
    image = Image.new("RGB", (width, height), bg)
    draw = ImageDraw.Draw(image)
    draw.text((36, 28), title, font=title_font, fill=accent)
    y = 92
    for line in wrapped_lines:
        draw.text((36, y), line, font=font, fill=fg)
        y += line_height
    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path)
    add_manifest(
        category,
        output_path.name,
        output_path,
        source,
        "created",
        caption,
        recommended_use,
    )


def render_code_image(
    code: str,
    output_path: Path,
    title: str,
    *,
    source: str,
    caption: str,
    recommended_use: str,
) -> None:
    """Render source code as a readable monospace PNG."""
    numbered = []
    for line in code.splitlines():
        numbered.append(line.expandtabs(4))
    render_text_image(
        "\n".join(numbered),
        output_path,
        title,
        source=source,
        category="code_snippets",
        caption=caption,
        recommended_use=recommended_use,
        dark=False,
    )


def load_mono_font(size: int) -> ImageFont.ImageFont:
    """Load a cross-platform monospace font."""
    try:
        font_path = font_manager.findfont("DejaVu Sans Mono")
        return ImageFont.truetype(font_path, size=size)
    except OSError:
        return ImageFont.load_default()


def format_numeric_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Format numeric columns compactly for report tables."""
    formatted = frame.copy()
    for column in formatted.columns:
        if pd.api.types.is_numeric_dtype(formatted[column]):
            if column in {
                "customers_contacted",
                "actual_conversions",
                "rows_used",
                "customer_count",
            }:
                formatted[column] = formatted[column].map(
                    lambda value: f"{int(value):,}"
                )
            else:
                formatted[column] = formatted[column].map(
                    lambda value: f"{float(value):.4f}"
                )
    return formatted


def required_csv(filename: str) -> pd.DataFrame:
    """Read a critical CSV output or raise a clear error."""
    path = OUTPUTS_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"Critical output missing: outputs/{filename}")
    return pd.read_csv(path)


def read_csv_auto(path: Path) -> pd.DataFrame:
    """Read comma or semicolon separated CSV files."""
    first_line = path.read_text(encoding="utf-8", errors="ignore").splitlines()[0]
    separator = ";" if first_line.count(";") >= first_line.count(",") else ","
    return pd.read_csv(path, sep=separator)


def get_best_model_name() -> str:
    """Return the selected best model from run_summary or metrics."""
    summary_path = OUTPUTS_DIR / "run_summary.json"
    if summary_path.exists():
        return str(
            json.loads(summary_path.read_text(encoding="utf-8")).get("best_model_name")
        )
    metrics = pd.read_csv(OUTPUTS_DIR / "model_metrics.csv")
    selected = metrics[
        metrics.get("selected_by_validation", False).astype(str).eq("True")
    ]
    return str(
        selected.iloc[0]["model"] if not selected.empty else metrics.iloc[0]["model"]
    )


def command_log_text(result: dict[str, object]) -> str:
    """Return command plus full captured output."""
    return f"$ {result['command']}\n\n{result['output']}".strip()


def tail_command_log(result: dict[str, object], lines: int = 40) -> str:
    """Return command plus the tail of captured output."""
    output_lines = str(result["output"]).splitlines()
    tail = "\n".join(output_lines[-lines:])
    return f"$ {result['command']}\n\n{tail}".strip()


def generate_project_tree() -> str:
    """Generate a compact project tree from the current folder."""
    lines = [ROOT_DIR.name + "/"]
    for child in sorted(ROOT_DIR.iterdir(), key=lambda item: item.name.lower()):
        if should_skip_tree_path(child):
            continue
        if child.is_dir():
            lines.extend(tree_dir(child, prefix="  ", depth=0, max_depth=2))
        else:
            if child.name in {
                "README.md",
                "requirements.txt",
                "pyproject.toml",
                "Makefile",
                "run.ps1",
            }:
                lines.append(f"  {child.name}")
    return "\n".join(lines)


def tree_dir(path: Path, prefix: str, depth: int, max_depth: int) -> list[str]:
    """Return tree lines for a directory."""
    lines = [f"{prefix}{path.name}/"]
    if depth >= max_depth:
        return lines
    entries = sorted(path.iterdir(), key=lambda item: item.name.lower())
    for entry in entries:
        if should_skip_tree_path(entry):
            continue
        if entry.is_dir():
            lines.extend(tree_dir(entry, prefix + "  ", depth + 1, max_depth))
        else:
            if entry.stat().st_size <= 2_000_000 or path.name in {
                "src",
                "tests",
                "scripts",
                "report",
            }:
                lines.append(f"{prefix}  {entry.name}")
    return lines


def should_skip_tree_path(path: Path) -> bool:
    """Return True for files/folders excluded from the project tree screenshot."""
    return path.name in EXCLUDED_TREE_DIRS or path.suffix.lower() in {".pyc", ".zip"}


def extract_code_snippet(file_path: Path, marker: str, max_lines: int) -> str:
    """Extract a snippet beginning at the first line containing marker."""
    lines = file_path.read_text(encoding="utf-8").splitlines()
    start = next((idx for idx, line in enumerate(lines) if marker in line), 0)
    snippet = lines[start : start + max_lines]
    return "\n".join(
        f"{start + idx + 1:>4}  {line}" for idx, line in enumerate(snippet)
    )


def write_manifest() -> None:
    """Write the screenshot pack manifest CSV."""
    manifest_path = ASSETS_DIR / "screenshot_pack_manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "category",
                "filename",
                "path",
                "source",
                "status",
                "caption",
                "recommended_use",
            ],
        )
        writer.writeheader()
        for row in MANIFEST:
            writer.writerow(row.__dict__)


def write_index() -> None:
    """Write the screenshot checklist/index markdown file."""
    missing = [row for row in MANIFEST if row.status == "missing"]
    grouped: dict[str, list[ManifestRow]] = {}
    for row in MANIFEST:
        grouped.setdefault(row.category, []).append(row)

    lines = [
        "# Screenshot Pack Index",
        "",
        "All screenshots are generated from actual project commands, outputs, source files, or generated charts. No diagrams are included.",
        "",
        "## Main Report Recommendations",
        "",
        "- Use report figures 01-09 in the Dataset, Results, Business Interpretation and Explainability sections.",
        "- Use output tables 01, 02, 04, 06 and 07 where the report needs exact metric evidence.",
        "- Put detailed fairness, cost-sensitivity, code quality and longer code evidence in the appendix.",
        "",
        "## Appendix Recommendations",
        "",
        "- Terminal outputs: pytest, full training run, prediction demo and project tree.",
        "- Code snippets: preprocessing, model dictionary, validation selection, evaluation, business analysis, cost sensitivity, leakage experiment, prediction script and tests.",
        "- Optional figures: calibration curve, learning curve and threshold tuning if available.",
        "",
        "## Presentation Video Recommendations",
        "",
        "Use the ordered files in `report_assets/screenshots/presentation/`.",
        "",
    ]
    if missing:
        lines.extend(["## Missing Optional Screenshots", ""])
        for row in missing:
            lines.append(f"- `{row.category}/{row.filename}` from `{row.source}`")
        lines.append("")
    else:
        lines.extend(["## Missing Optional Screenshots", "", "None.", ""])

    for category, rows in grouped.items():
        lines.extend([f"## {category}", ""])
        for row in rows:
            lines.append(
                f"- `{row.filename}` - {row.status}. {row.caption} "
                f"Use: {row.recommended_use}."
            )
        lines.append("")

    (ASSETS_DIR / "screenshot_pack_index.md").write_text(
        "\n".join(lines),
        encoding="utf-8",
    )


def add_manifest(
    category: str,
    filename: str,
    path: Path,
    source: str,
    status: str,
    caption: str,
    recommended_use: str,
) -> None:
    """Append one row to the manifest."""
    try:
        relative_path = str(path.relative_to(ROOT_DIR))
    except ValueError:
        relative_path = str(path)
    MANIFEST.append(
        ManifestRow(
            category=category,
            filename=filename,
            path=relative_path,
            source=source,
            status=status,
            caption=caption,
            recommended_use=recommended_use,
        )
    )


if __name__ == "__main__":
    main()
