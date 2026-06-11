"""Create a curated screenshot pack for GitHub and LinkedIn."""

from __future__ import annotations

import shutil
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
SOURCE = ROOT_DIR / "report_assets" / "screenshots"
SHOWCASE = ROOT_DIR / "showcase_assets"
LINKEDIN = SHOWCASE / "linkedin"
GITHUB = SHOWCASE / "github"


LINKEDIN_IMAGES = [
    (
        "01_project_overview_tree.png",
        SOURCE / "presentation" / "01_project_tree.png",
        "Carousel opener: project structure and professionalism.",
    ),
    (
        "02_model_metrics_results.png",
        SOURCE / "presentation" / "04_model_metrics_table.png",
        "Main results slide: model comparison and selected model.",
    ),
    (
        "03_confusion_matrix.png",
        SOURCE / "presentation" / "05_confusion_matrix.png",
        "Evidence slide: classification performance on the test set.",
    ),
    (
        "04_lead_prioritisation_lift.png",
        SOURCE / "presentation" / "06_lift_chart.png",
        "Business value slide: lead prioritisation lift.",
    ),
    (
        "05_business_impact_table.png",
        SOURCE / "presentation" / "07_business_impact_table.png",
        "ROI/business interpretation slide.",
    ),
    (
        "06_leakage_responsible_ai.png",
        SOURCE / "presentation" / "08_leakage_demonstration_table.png",
        "Responsible ML slide: leakage demonstration.",
    ),
    (
        "07_prediction_demo_terminal.png",
        SOURCE / "presentation" / "09_prediction_demo_completed.png",
        "Final proof slide: prediction script works.",
    ),
]


GITHUB_IMAGES = [
    (
        "01_project_tree.png",
        SOURCE / "terminal_outputs" / "04_project_tree.png",
        "README evidence: clean project structure.",
    ),
    (
        "02_tests_passed.png",
        SOURCE / "terminal_outputs" / "01_pytest_passed.png",
        "README evidence: tests pass.",
    ),
    (
        "03_training_completed.png",
        SOURCE / "terminal_outputs" / "02_training_run_completed.png",
        "README evidence: full training pipeline runs.",
    ),
    (
        "04_model_metrics_table.png",
        SOURCE / "output_tables" / "01_model_metrics_table.png",
        "README results table.",
    ),
    (
        "05_model_comparison_f1.png",
        SOURCE / "report_figures" / "02_model_comparison_f1.png",
        "README model comparison figure.",
    ),
    (
        "06_confusion_matrix.png",
        SOURCE / "report_figures" / "03_confusion_matrix_best_model.png",
        "README selected-model confusion matrix.",
    ),
    (
        "07_lift_chart.png",
        SOURCE / "report_figures" / "06_lift_chart.png",
        "README business lift chart.",
    ),
    (
        "08_feature_importance.png",
        SOURCE / "report_figures" / "08_feature_importance_top10.png",
        "README explainability figure.",
    ),
    (
        "09_preprocessing_code.png",
        SOURCE / "code_snippets" / "01_preprocessing_column_transformer.png",
        "README methodology/code screenshot.",
    ),
    (
        "10_validation_selection_code.png",
        SOURCE / "code_snippets" / "03_validation_model_selection.png",
        "README model selection code evidence.",
    ),
]


def main() -> None:
    """Copy curated showcase screenshots and write a usage guide."""
    for directory in [LINKEDIN, GITHUB]:
        directory.mkdir(parents=True, exist_ok=True)
        for existing in directory.glob("*.png"):
            existing.unlink()

    copy_images(LINKEDIN_IMAGES, LINKEDIN)
    copy_images(GITHUB_IMAGES, GITHUB)
    write_guide()
    print(f"Showcase assets created in: {SHOWCASE}")


def copy_images(images: list[tuple[str, Path, str]], destination: Path) -> None:
    """Copy and rename showcase images."""
    for filename, source, _description in images:
        if not source.exists():
            raise FileNotFoundError(f"Source screenshot missing: {source}")
        shutil.copy2(source, destination / filename)


def write_guide() -> None:
    """Write a concise human guide for using the selected screenshots."""
    lines = [
        "# Showcase Image Guide",
        "",
        "These images are copied from `report_assets/screenshots`, which are generated from real project runs and outputs.",
        "",
        "## LinkedIn Carousel",
        "",
        "Use 5-7 images in this order:",
    ]
    for filename, _source, description in LINKEDIN_IMAGES:
        lines.append(f"- `linkedin/{filename}` - {description}")

    lines.extend(
        [
            "",
            "Best LinkedIn set if you only want 5 images:",
            "",
            "1. `linkedin/01_project_overview_tree.png`",
            "2. `linkedin/02_model_metrics_results.png`",
            "3. `linkedin/04_lead_prioritisation_lift.png`",
            "4. `linkedin/06_leakage_responsible_ai.png`",
            "5. `linkedin/07_prediction_demo_terminal.png`",
            "",
            "## GitHub README",
            "",
            "Use these in the README, in this order:",
        ]
    )
    for filename, _source, description in GITHUB_IMAGES:
        lines.append(f"- `github/{filename}` - {description}")

    lines.extend(
        [
            "",
            "Suggested README image markdown:",
            "",
            "```md",
            "![Tests passed](showcase_assets/github/02_tests_passed.png)",
            "![Model metrics](showcase_assets/github/04_model_metrics_table.png)",
            "![Lift chart](showcase_assets/github/07_lift_chart.png)",
            "![Feature importance](showcase_assets/github/08_feature_importance.png)",
            "```",
            "",
            "## LinkedIn Caption Draft",
            "",
            "Built a supervised machine learning project to predict customer response to marketing campaigns using the UCI Bank Marketing dataset. The project compares Logistic Regression, KNN, Decision Tree, Random Forest and ensemble models, uses validation-based model selection, includes leakage checks for `duration`, and connects predictions to lead prioritisation and marketing ROI. It also includes tests, reproducible scripts, prediction CLI, explainability, cost-sensitivity and fairness slice diagnostics.",
        ]
    )
    (SHOWCASE / "SHOWCASE_GUIDE.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
