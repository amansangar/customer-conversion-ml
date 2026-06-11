# Customer Conversion Prediction using Machine Learning

## 1. Introduction

This project addresses the coursework topic of Learning from Observation by using supervised machine learning to predict customer conversion in a marketing campaign. The problem is framed as a binary classification task: given historical information about customers and previous campaign contacts, predict whether a customer will respond positively to a marketing campaign. In the dataset, a positive response means that the customer subscribed to a term deposit. This type of prediction is relevant because organisations often have limited marketing time and budget. A useful model can help prioritise customers who are more likely to respond, while still requiring human judgement and ethical oversight.

## 2. Dataset

The project uses the public UCI Bank Marketing dataset, which describes direct marketing phone campaigns by a Portuguese banking institution. The preferred file is `bank-additional-full.csv`, although the code can also work with `bank-full.csv` or `bank.csv` if they are manually added to the `data/` folder. The target variable is `y`, where `yes` is converted to 1 and `no` is converted to 0. The features include customer attributes such as age, job, marital status and education, as well as campaign and economic context variables. The project uses public data only and does not claim to use private company data.

An important modelling decision is to remove the `duration` column. This variable records the duration of the last phone contact. Although it is strongly related to the target, it would not be known before a business decides whether to contact a customer. Keeping it would create data leakage and make the model unrealistic for pre-campaign decision-making. The script therefore drops `duration` before training.

## 3. Methods

The project follows a reproducible script-based workflow using Python, pandas, NumPy, scikit-learn, matplotlib and joblib. After loading and cleaning the dataset, the code uses an 80/20 train-test split with stratification and `random_state=42`. Stratification is important because customer conversion data is usually imbalanced, with fewer positive conversions than negative outcomes.

Preprocessing is handled through scikit-learn `Pipeline` and `ColumnTransformer` objects. Numerical columns are imputed and scaled. Categorical columns are imputed and one-hot encoded, with unknown categories handled safely at prediction time. The preprocessing objects are fitted only on the training data, which avoids leakage from the test set.

Four supervised learning algorithms are compared: Logistic Regression, K-Nearest Neighbours, Decision Tree and Random Forest. Logistic Regression, Decision Tree and Random Forest use class balancing where suitable because the positive class may be under-represented. The models are intentionally coursework-appropriate: they are understandable, widely used and suitable for comparing different learning approaches.

## 4. Results

The runnable script produces actual metrics in `outputs/model_metrics.csv` and writes a run-specific summary to `outputs/auto_report_summary.md`. This report file avoids fabricating results by not hardcoding performance values before the code is executed. Each model is evaluated using accuracy, precision, recall, F1-score, ROC-AUC, PR-AUC, confusion matrix and classification report.

The best model is selected mainly by F1-score, with ROC-AUC used as a secondary metric. F1-score is appropriate because it balances precision and recall. Accuracy alone is not enough for this task because a model could achieve high accuracy by predicting most customers as non-converters, while missing many customers who would have responded positively. In marketing, both false positives and false negatives matter: false positives waste contact effort, while false negatives miss potential opportunities.

## 5. Business Interpretation

The project includes a lead-prioritisation simulation using the best model's predicted probabilities. Customers in the test set are ranked from highest to lowest predicted probability of conversion. The script then calculates the actual conversion rate for the top 10%, top 20%, top 30% and all customers. This makes the model output easier to explain in business terms. If the top-ranked groups have a higher conversion rate than the overall test set, the model can help a business focus contact effort where it is more likely to be effective.

The project also includes a simple cost-benefit example. It uses illustrative assumptions of cost per customer contact = 5 and value per successful conversion = 100. The analysis compares contacting everyone with contacting only the top-ranked customer groups. These figures are not real financial values, but they show how machine learning can support decisions about marketing return on investment and wasted effort.

## 6. Ethical, Legal and Social Issues

Customer conversion prediction raises important ethical issues. Marketing models can influence who receives offers, who is ignored and who may be contacted repeatedly. The project therefore discusses privacy, consent, customer profiling, transparency, explainability, unfair targeting and the risk of pressuring vulnerable customers. Historical data may contain bias because it reflects previous business decisions, campaign strategies and customer treatment patterns.

The model should assist human decision-making rather than fully automate it. A prediction is not a moral or legal justification for contacting a person. In a real organisation, model use would need data protection review, clear retention policies, lawful basis for processing, appropriate opt-out mechanisms and monitoring for unfair outcomes.

## 7. Limitations

This project is a coursework and portfolio-style analysis, not a production marketing system. It uses a single public historical dataset and a single train-test split. The fairness analysis is only a basic diagnostic slice analysis, not a complete audit. Permutation importance helps explain which original features influence model performance, but it does not prove causal relationships. The cost-benefit assumptions are simplified and would need replacement with real campaign economics before operational use.

## 8. Conclusion

This project demonstrates how supervised machine learning can learn from observed historical campaign outcomes and support customer conversion prediction. It combines technical modelling, proper evaluation, business interpretation and ethical reflection. By comparing several classifiers and translating predicted probabilities into lead-prioritisation results, the project shows how machine learning can be useful only when its limitations, risks and human context are clearly understood.
