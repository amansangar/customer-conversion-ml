# Model Card: Customer Conversion Prediction

## Model Purpose

Predict whether a customer is likely to respond positively to a marketing campaign by subscribing to a term deposit.

## Intended Use

- Coursework demonstration of supervised machine learning
- Portfolio project showing classification, evaluation and business interpretation
- Lead-prioritisation analysis using predicted conversion probabilities
- Discussion aid for responsible AI in marketing

## Not Intended Use

- Fully automated marketing decisions without human review
- Credit scoring, lending, insurance or eligibility decisions
- Targeting vulnerable customers
- Use with private customer data without legal, privacy and consent review
- Production deployment without monitoring and governance

## Dataset Source

UCI Bank Marketing dataset:

Moro, S., Rita, P., and Cortez, P. (2014). Bank Marketing. UCI Machine Learning Repository. https://archive.ics.uci.edu/dataset/222/bank+marketing

## Target Variable

The target variable is `y`.

- `yes` is converted to 1
- `no` is converted to 0

## Features Excluded Due to Leakage

The `duration` feature is dropped because it records the last contact duration. This value would not be known before deciding whether to contact a customer in a realistic pre-campaign setting.

## Models Compared

- Logistic Regression
- K-Nearest Neighbours
- Decision Tree
- Random Forest

## Evaluation Metrics

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- PR-AUC
- Confusion matrix
- Classification report

The selected model is chosen mainly by F1-score, with ROC-AUC as a secondary metric.

## Limitations

- Public historical dataset may not represent current customers.
- Single train-test split unless extended.
- The simple fairness analysis is not a complete audit.
- Cost-benefit assumptions are illustrative.
- Permutation importance does not prove causality.
- Model performance may change if campaign strategy or economic conditions change.

## Ethical Risks

- Customer privacy and data protection risks
- Inappropriate customer profiling
- Unfair targeting across demographic or proxy groups
- Pressuring vulnerable customers
- Over-reliance on model predictions
- Lack of transparency if predictions are used without explanation

## Human Oversight Recommendation

Predictions should support human judgement rather than replace it. A human decision-maker should consider customer consent, opt-out status, product suitability, fairness, campaign policy and regulatory requirements before using model outputs for real marketing action.
