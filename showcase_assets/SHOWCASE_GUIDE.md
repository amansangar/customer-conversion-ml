# Showcase Image Guide

These images are copied from `report_assets/screenshots`, which are generated from real project runs and outputs.

## LinkedIn Carousel

Use 5-7 images in this order:
- `linkedin/01_project_overview_tree.png` - Carousel opener: project structure and professionalism.
- `linkedin/02_model_metrics_results.png` - Main results slide: model comparison and selected model.
- `linkedin/03_confusion_matrix.png` - Evidence slide: classification performance on the test set.
- `linkedin/04_lead_prioritisation_lift.png` - Business value slide: lead prioritisation lift.
- `linkedin/05_business_impact_table.png` - ROI/business interpretation slide.
- `linkedin/06_leakage_responsible_ai.png` - Responsible ML slide: leakage demonstration.
- `linkedin/07_prediction_demo_terminal.png` - Final proof slide: prediction script works.

Best LinkedIn set if you only want 5 images:

1. `linkedin/01_project_overview_tree.png`
2. `linkedin/02_model_metrics_results.png`
3. `linkedin/04_lead_prioritisation_lift.png`
4. `linkedin/06_leakage_responsible_ai.png`
5. `linkedin/07_prediction_demo_terminal.png`

## GitHub README

Use these in the README, in this order:
- `github/01_project_tree.png` - README evidence: clean project structure.
- `github/02_tests_passed.png` - README evidence: tests pass.
- `github/03_training_completed.png` - README evidence: full training pipeline runs.
- `github/04_model_metrics_table.png` - README results table.
- `github/05_model_comparison_f1.png` - README model comparison figure.
- `github/06_confusion_matrix.png` - README selected-model confusion matrix.
- `github/07_lift_chart.png` - README business lift chart.
- `github/08_feature_importance.png` - README explainability figure.
- `github/09_preprocessing_code.png` - README methodology/code screenshot.
- `github/10_validation_selection_code.png` - README model selection code evidence.

Suggested README image markdown:

```md
![Tests passed](showcase_assets/github/02_tests_passed.png)
![Model metrics](showcase_assets/github/04_model_metrics_table.png)
![Lift chart](showcase_assets/github/07_lift_chart.png)
![Feature importance](showcase_assets/github/08_feature_importance.png)
```

## LinkedIn Caption Draft

Built a supervised machine learning project to predict customer response to marketing campaigns using the UCI Bank Marketing dataset. The project compares Logistic Regression, KNN, Decision Tree, Random Forest and ensemble models, uses validation-based model selection, includes leakage checks for `duration`, and connects predictions to lead prioritisation and marketing ROI. It also includes tests, reproducible scripts, prediction CLI, explainability, cost-sensitivity and fairness slice diagnostics.
