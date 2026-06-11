# Ethics and Business Discussion

## Business Value

A customer conversion model can help a marketing team use limited resources more efficiently. Instead of contacting every customer with the same priority, the business can rank customers by predicted probability of conversion and focus attention on the customers most likely to respond. This may improve campaign efficiency, reduce wasted calls and make performance easier to monitor.

The project includes a lead-prioritisation simulation for the top 10%, 20% and 30% of customers in the test set. This is useful because it changes the discussion from abstract model metrics to a practical question: if the business can only contact a smaller group of customers, does model-based targeting identify a group with a higher actual conversion rate than random or untargeted contact?

The cost-benefit example uses simple assumptions:

- Cost per customer contact = 5
- Value per successful conversion = 100

These values are illustrative only. In a real business, the cost per contact would depend on staff time, channel, compliance checks and operational overhead. The value per conversion would depend on product profitability, retention, customer lifetime value and risk. The example is included to show the decision logic, not to claim real financial impact.

## Why F1-score Matters

Accuracy can be misleading in conversion prediction because most customers may not convert. A classifier that mostly predicts "no conversion" could look accurate while failing to identify useful leads. F1-score is a better selection metric for this coursework because it balances precision and recall for the positive conversion class.

Precision matters because low precision means many contacted customers are unlikely to convert, increasing wasted effort. Recall matters because low recall means the model misses customers who would have converted. ROC-AUC and PR-AUC provide additional views of ranking quality and performance under class imbalance.

## Responsible Use

The model should support human judgement rather than fully automate marketing decisions. A high predicted probability should be treated as one input into a decision, not as a command to contact a customer. Human oversight is needed to consider customer preferences, opt-outs, vulnerability, fairness and campaign appropriateness.

The model should also be used with clear boundaries. It is suitable for analysis and prioritisation, but it should not be used to deny essential services, make credit decisions or make sensitive decisions about individuals.

## Privacy and Consent

Marketing data often contains personal or behavioural information. A real deployment would need a lawful basis for processing, transparent privacy notices, appropriate consent or legitimate-interest assessment, secure storage, access controls and retention limits. Customers should have clear ways to opt out of marketing contact. The fact that a model can make a prediction does not mean that using the data is automatically ethical or lawful.

## Customer Profiling and Unfair Targeting

The model learns from historical data. If previous campaigns targeted some groups more often than others, the model may reproduce those patterns. Features such as age, job, education and marital status may be directly or indirectly related to protected or sensitive characteristics. Even when a feature is not legally protected, it can still contribute to unfair or inappropriate segmentation.

The project includes a simple fairness slice analysis by age group and, where available, education, job and marital status. This is only a diagnostic check. It can reveal whether conversion rates, predicted positive rates, precision or recall differ across groups, but it cannot prove that the model is fair. A real audit would require deeper legal, statistical and stakeholder review.

## Vulnerable Customers

Marketing financial products can create risks for vulnerable customers. A model could identify people who are more responsive to contact, but responsiveness is not the same as suitability. A responsible organisation should avoid using predictions to pressure customers, exploit behavioural weaknesses or encourage unsuitable financial decisions.

## Transparency and Explainability

The project uses permutation importance to identify which original features most affect model performance. This improves explainability because it helps users understand the broad factors influencing predictions. However, permutation importance is not causal proof and can be affected by correlated features. For real deployment, explanations should be combined with documentation, monitoring and human review.

## Limitations of Historical Data

Historical marketing data reflects the past. Customer behaviour, economic conditions, product offers and regulations can change. A model trained on old campaigns may become less useful over time. If deployed, it would need monitoring for data drift, performance decline and changing fairness outcomes.

## Overall Position

The project demonstrates that machine learning can support marketing prioritisation, but it also shows why responsible use matters. The best use of the model is as a decision-support tool that helps people ask better questions about campaign targeting, not as a fully automated system for deciding how customers should be treated.
