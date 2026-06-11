# Screenshot Pack Index

All screenshots are generated from actual project commands, outputs, source files, or generated charts. No diagrams are included.

## Main Report Recommendations

- Use report figures 01-09 in the Dataset, Results, Business Interpretation and Explainability sections.
- Use output tables 01, 02, 04, 06 and 07 where the report needs exact metric evidence.
- Put detailed fairness, cost-sensitivity, code quality and longer code evidence in the appendix.

## Appendix Recommendations

- Terminal outputs: pytest, full training run, prediction demo and project tree.
- Code snippets: preprocessing, model dictionary, validation selection, evaluation, business analysis, cost sensitivity, leakage experiment, prediction script and tests.
- Optional figures: calibration curve, learning curve and threshold tuning if available.

## Presentation Video Recommendations

Use the ordered files in `report_assets/screenshots/presentation/`.

## Missing Optional Screenshots

None.

## report_figures

- `01_target_class_distribution.png` - created. Target variable class distribution showing imbalance between non-converters and converters. Use: Main report dataset section.
- `02_model_comparison_f1.png` - created. Model comparison by F1-score. Use: Main report figure.
- `03_confusion_matrix_best_model.png` - created. Confusion matrix for the selected Gradient Boosting model. Use: Main report figure.
- `04_roc_curve_best_model.png` - created. ROC curve for the selected Gradient Boosting model. Use: Main report figure.
- `05_precision_recall_curve_best_model.png` - created. Precision-recall curve for the selected Gradient Boosting model. Use: Main report figure.
- `06_lift_chart.png` - created. Lift chart showing lead-prioritisation performance. Use: Main report figure.
- `07_cost_sensitivity_summary.png` - created. Cost-sensitivity analysis under different contact-cost and conversion-value assumptions. Use: Main report figure.
- `08_feature_importance_top10.png` - created. Top 10 permutation feature importances. Use: Main report figure.
- `09_model_comparison_roc_auc.png` - created. Model comparison by ROC-AUC. Use: Main report figure.
- `10_calibration_curve.png` - created. Calibration curve for the selected model. Use: Main report figure.
- `11_learning_curve.png` - created. Learning curve for the selected model. Use: Main report figure.
- `12_threshold_tuning_comparison.png` - created. Threshold tuning comparison for the selected model. Use: Main report figure.

## output_tables

- `01_model_metrics_table.png` - created. Final model metrics with validation-selected best model marked. Use: Main report results section.
- `02_business_impact_table.png` - created. Conversion rate, lift and estimated net value by ranked contact group. Use: Main report business interpretation section.
- `03_cost_sensitivity_table.png` - created. Best contact strategy under each illustrative cost/value assumption. Use: Appendix or business discussion.
- `04_leakage_demonstration_table.png` - created. Duration-included model is clearly marked as demonstration only. Use: Main report methodology or appendix.
- `05_fairness_slice_analysis_table.png` - created. Simple age-group diagnostic showing conversion and prediction rates. Use: Ethics section or appendix.
- `06_feature_importance_table.png` - created. Top original features by permutation importance. Use: Main report explainability section.
- `07_run_summary_table.png` - created. Key reproducibility and final model run details. Use: Appendix or presentation evidence.
- `08_code_quality_checks_table.png` - created. Code quality and command status summary from real checks. Use: Appendix evidence.

## terminal_outputs

- `01_pytest_passed.png` - created. Real pytest command output. Use: Presentation and appendix.
- `02_training_run_completed.png` - created. Real full training command output showing final summary. Use: Presentation evidence.
- `03_prediction_demo_completed.png` - created. Real prediction demo command output. Use: Presentation evidence.
- `04_project_tree.png` - created. Project tree generated from the current folder. Use: Presentation and appendix.

## code_snippets

- `01_preprocessing_column_transformer.png` - created. ColumnTransformer preprocessing pipeline. Use: Main report methodology or appendix.
- `02_model_dictionary.png` - created. Model dictionary containing baseline and supervised classifiers. Use: Main report methodology.
- `03_validation_model_selection.png` - created. Validation F1 model selection logic. Use: Main report methodology.
- `04_evaluation_metrics.png` - created. Evaluation metrics calculation code. Use: Appendix.
- `05_business_lead_ranking.png` - created. Lead ranking and top percentage business analysis code. Use: Main report business interpretation.
- `06_cost_sensitivity_code.png` - created. Cost-sensitivity scenario analysis code. Use: Appendix or business section.
- `07_leakage_experiment_code.png` - created. Duration leakage demonstration code. Use: Appendix or methodology.
- `08_prediction_script_code.png` - created. Prediction script scoring and validation code. Use: Presentation or appendix.
- `09_tests_code.png` - created. Representative integration test and leakage-prevention check. Use: Appendix evidence.

## presentation

- `01_project_tree.png` - created. Presentation-ready copy. Use: Presentation video.
- `02_pytest_passed.png` - created. Presentation-ready copy. Use: Presentation video.
- `03_training_run_completed.png` - created. Presentation-ready copy. Use: Presentation video.
- `04_model_metrics_table.png` - created. Presentation-ready copy. Use: Presentation video.
- `05_confusion_matrix.png` - created. Presentation-ready copy. Use: Presentation video.
- `06_lift_chart.png` - created. Presentation-ready copy. Use: Presentation video.
- `07_business_impact_table.png` - created. Presentation-ready copy. Use: Presentation video.
- `08_leakage_demonstration_table.png` - created. Presentation-ready copy. Use: Presentation video.
- `09_prediction_demo_completed.png` - created. Presentation-ready copy. Use: Presentation video.
- `10_preprocessing_code.png` - created. Presentation-ready copy. Use: Presentation video.
- `11_model_dictionary_code.png` - created. Presentation-ready copy. Use: Presentation video.
- `12_validation_selection_code.png` - created. Presentation-ready copy. Use: Presentation video.
