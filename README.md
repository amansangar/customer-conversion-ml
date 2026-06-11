# Customer Conversion Prediction using Machine Learning

This project is a supervised machine learning coursework project for predicting whether a customer will respond positively to a direct marketing campaign. It compares Logistic Regression, K-Nearest Neighbours, Decision Tree, and Random Forest classifiers on the UCI Bank Marketing dataset, then connects model performance to lead prioritisation, marketing return on investment, and responsible AI use.

## Coursework Context

- Topic: Learning from Observation
- Problem: Predicting whether a customer will respond positively to a marketing campaign
- Main task: Use labelled historical marketing data to train and evaluate classification models

## Dataset

The project uses the public UCI Bank Marketing dataset:

Moro, S., Rita, P., and Cortez, P. (2014). Bank Marketing. UCI Machine Learning Repository. https://archive.ics.uci.edu/dataset/222/bank+marketing

Preferred file:

- `bank-additional-full.csv`

The script will try to download the dataset from:

https://archive.ics.uci.edu/static/public/222/bank%2Bmarketing.zip

If automatic download fails, follow the manual instructions in `data/README.md`.

## Why `duration` Is Dropped

The `duration` column records the length of the last phone contact. In a realistic pre-campaign prediction setting, this value is not known before deciding who to contact. Keeping it would leak future information into the model and produce over-optimistic results. The code therefore removes `duration` before training.

## Project Structure

```text
customer-conversion-ml/
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   └── README.md
├── outputs/
│   └── .gitkeep
├── report/
│   ├── blackboard_post.txt
│   ├── report_summary.md
│   ├── ethics_and_business_discussion.md
│   ├── model_card.md
│   └── cv_bullet.md
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── train_models.py
│   ├── evaluate.py
│   ├── business_analysis.py
│   ├── plots.py
│   └── main.py
└── tests/
    └── test_smoke.py
```

## Setup on Windows

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python -m src.main
```

## Setup on macOS/Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m src.main
```

For a quicker development run that skips expensive extras:

```bash
python -m src.main --mode fast
```

For the full analysis explicitly:

```bash
python -m src.main --mode full
```

Useful optional arguments:

```bash
python -m src.main --dataset-path data/bank-additional-full.csv --output-dir outputs --random-state 42
python -m src.main --mode full --no-cross-validation
python -m src.main --mode full --no-calibration
python -m src.main --mode full --calibration-method isotonic
python -m src.main --mode full --no-extra-models
python -m src.main --mode fast --clean-output
python -m src.main --cost-per-contact 5 --value-per-conversion 100
```

After training, score a CSV with the saved model:

```bash
python -m src.predict --input data/bank-additional-full.csv --output outputs/predictions_sample.csv
python -m src.predict --input data/prediction_template.csv --output outputs/template_predictions.csv --top-n 10
python -m src.predict --input data/bank-additional-full.csv --output outputs/top_10_percent_predictions.csv --top-percent 10
```

Create a clean submission zip that excludes the virtual environment, caches, downloaded zip files, extracted dataset folders and large model artifacts:

```bash
python scripts/make_submission_zip.py
```

Windows shortcut:

```powershell
.\run.ps1 -Mode fast
```

macOS/Linux shortcuts are available through the `Makefile`:

```bash
make install
make test
make train-fast
make train-full
make package
```

## How to Run Tests

```bash
pytest
```

## Generated Outputs

All generated files are saved in `outputs/`:

- `model_metrics.csv`: comparison of all models
- `cross_validation_metrics.csv`: stratified cross-validation results for each model
- `hyperparameter_tuning_results.csv`: compact random-search results when tuning is enabled
- `threshold_tuning.csv`: validation-set metrics across probability thresholds
- `selected_thresholds.csv`: selected threshold for each model
- `business_threshold_tuning.csv`: validation-set threshold tuning by estimated net value
- `selected_business_thresholds.csv`: business-value selected threshold for each model
- `business_threshold_model_metrics.csv`: test-set classification metrics using business thresholds
- `business_threshold_test_value.csv`: test-set estimated net value using business thresholds
- `classification_report_best_model.txt`: detailed classification report for the selected model
- `confusion_matrix_best_model.png`: confusion matrix chart
- `confusion_matrix_<model>.png`: confusion matrix chart for each model
- `confusion_matrices_all_models.csv`: confusion matrix counts for all models
- `roc_curve_best_model.png`: ROC curve for the selected model
- `precision_recall_curve_best_model.png`: precision-recall curve for the selected model
- `predicted_probability_distribution_best_model.png`: predicted probability distribution by actual class
- `predicted_probability_distribution_calibrated.png`: calibrated probability distribution by actual class, when calibration is enabled
- `threshold_comparison_best_model.png`: precision, recall, F1 and estimated net value across thresholds
- `model_comparison_f1.png`: model comparison by F1-score
- `model_comparison_roc_auc.png`: model comparison by ROC-AUC
- `class_balance.csv`: target class counts and percentages
- `target_distribution.png`: target class balance chart
- `missing_unknown_summary.csv`: missing values and `unknown` category summary
- `numerical_feature_summary.csv`: descriptive statistics for numerical features
- `categorical_feature_summary.csv`: cardinality and most common values for categorical features
- `feature_importance.csv`: permutation importance for original input features
- `feature_importance_top10.png`: top feature importance chart
- `feature_importance_model_encoded.csv`: model-native importance for encoded features when supported
- `feature_importance_model_original.csv`: model-native importance aggregated to original features
- `feature_importance_model_original_top10.png`: model-native original feature importance chart
- `business_impact.csv`: lead-prioritisation and cost-benefit simulation
- `business_impact_calibrated.csv`: lead-prioritisation simulation using calibrated probabilities
- `lift_chart.png`: conversion lift from ranked targeting
- `fairness_slice_analysis.csv`: simple age, education, job, and marital slice checks where available
- `probability_calibration_metrics.csv`: Brier score, log loss and probability metrics for base vs calibrated model
- `calibration_curve.csv`: calibration curve data
- `calibration_curve.png`: calibration curve chart
- `model_comparison_summary.md`: plain-English auto-summary of the model comparison
- `run_summary.json`: machine-readable run metadata
- `auto_report_summary.md`: run-specific summary using actual metrics
- `prediction_error_analysis.csv`: all test predictions with true/false positive/negative labels
- `false_positive_examples.csv`: false positive cases for error analysis
- `false_negative_examples.csv`: false negative cases for error analysis
- `true_positive_examples.csv`: true positive cases
- `true_negative_examples.csv`: true negative cases
- `top_leads.csv`: highest-probability test leads
- `learning_curve_best_model.csv`: learning curve values when enabled
- `learning_curve_best_model.png`: learning curve chart when enabled
- `stability_metrics.csv`: repeated train/test split metrics when enabled
- `stability_metrics_summary.csv`: mean and standard deviation of stability metrics
- `best_model.joblib`: saved trained model pipeline
- `calibrated_best_model.joblib`: saved probability-calibrated version of the best model
- `business_selected_model.joblib`: saved model artifact using the business-value-selected threshold
- `predictions_sample.csv`: generated only when `src.predict` is run on an input CSV

## Models Used

The project compares:

- Logistic Regression with class balancing
- K-Nearest Neighbours
- Decision Tree with class balancing
- Random Forest with class balancing
- Extra Trees
- Gradient Boosting
- Hist Gradient Boosting

All models are trained through scikit-learn pipelines. Numerical features are imputed and scaled. Categorical features are imputed and one-hot encoded. The preprocessing steps are fitted only on the training data. The project also runs stratified cross-validation on the training data and tunes classification thresholds on a validation split rather than relying only on the default `0.5` threshold. A separate business threshold analysis chooses thresholds by estimated net value using configurable contact cost and conversion value assumptions.

The code adds simple derived features before modelling:

- `was_previously_contacted`
- `contact_intensity`
- `campaign_high`
- `age_band`
- `previous_campaign_success`

## Evaluation Metrics

The models are evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- PR-AUC
- Confusion matrix
- Classification report

The best model is selected mainly by F1-score, with ROC-AUC as a secondary metric. Accuracy alone is not enough because customer conversion data is usually imbalanced. A model can achieve high accuracy by mostly predicting the majority class, while still failing to identify many customers who would actually convert.

The project also reports probability calibration diagnostics. Brier score, log loss and calibration curves help check whether predicted probabilities are reasonably reliable for lead ranking and business interpretation.

## Business Interpretation

The best model's predicted probabilities are used to rank customers by likelihood of conversion. The script then compares contacting everyone with contacting only the top 10%, 20%, or 30% of customers. This shows whether model-based lead prioritisation can increase conversion rate and reduce wasted marketing effort.

The cost-benefit example uses illustrative assumptions only:

- Cost per customer contact = 5
- Value per successful conversion = 100

These are not real financial values. They are included to show how model outputs can support practical marketing decisions.

## Ethics Note

This project uses public data only. It does not use private company data. A real deployment would require careful review of privacy, consent, data protection, profiling risks, fairness, customer vulnerability, transparency, and human oversight. The model should support human judgement rather than fully automate marketing decisions.

## Limitations

- The dataset is historical and may not reflect current customer behaviour.
- The project uses a simple train/test split rather than full production validation.
- The fairness analysis is only a basic diagnostic check, not a complete fairness audit.
- Financial assumptions are illustrative and not based on real business costs.
- Permutation importance explains feature influence but does not prove causality.

## Future Improvements

- Add cross-validation and hyperparameter tuning.
- Calibrate predicted probabilities.
- Compare threshold choices for different business goals.
- Add deeper fairness analysis across protected and proxy attributes.
- Monitor model drift if deployed in a real campaign environment.
- Include stakeholder review before any operational use.
