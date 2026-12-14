# Research Questions and Hypotheses

## Main research question
**How effectively can machine learning predict telecom customer churn from customer account and service information, and which factors are most strongly associated with churn?**

## Sub-questions
| ID | Question | Type | Answered in |
|---|---|---|---|
| RQ1 | What proportion of customers churn, and how imbalanced are the classes? | Descriptive | Notebook 03 |
| RQ2 | Is churn associated with contract type, and do month-to-month customers churn more? | Inferential (chi-square) | Notebook 03 |
| RQ3 | Do customers who churn differ from those who stay in tenure, monthly charges and total charges? | Inferential (Mann-Whitney U) | Notebook 03 |
| RQ4 | Which of Logistic Regression, Decision Tree and Random Forest detects churners best under cross-validation on training data? | Predictive | Notebook 04 |
| RQ5 | Does the selected model detect churners better than the majority-class baseline on unseen data, and at what cost in false alarms? | Predictive / inferential | Notebook 05 |
| RQ6 | Which features contribute most to the selected model's predictions? | Interpretive | Notebook 05 |

## Hypotheses

### Hypothesis A: about the data (RQ2)
- **H₀:** Churn is independent of contract type; churn proportions are equal across contract categories.
- **H₁:** Churn is associated with contract type; at least one category has a different churn proportion.
- **Expectation:** month-to-month customers have the highest churn rate.
- **Test:** chi-square test of independence, α = 0.05. Assumptions: independent customer records and expected counts ≥ 5. Effect size: Cramér's V.
- **Caution:** significance shows association in observational data, not causation.

### Hypothesis B: about the model (RQ5)
- **H₀:** The selected model's recall for churned customers is no higher than the majority-class baseline's recall.
- **H₁:** The selected model's recall for churned customers is higher than the baseline's.
- **Test:** one-sided exact McNemar (binomial) test on the actual churners in the held-out test set, α = 0.05.
- **Design:** the model is chosen by 5-fold stratified cross-validation on the training set only, and the test set is used once.
- **Caution:** because the baseline never predicts churn (recall = 0), rejecting H₀ is expected. We therefore also compare the selected model with the other real models and report precision, F1 and confusion matrices.

## Success criteria
- Primary metric: **recall for Churn = Yes**, reported with a 95% confidence interval.
- Supporting metrics: precision, F1-score, accuracy, ROC-AUC and confusion matrices, so high recall is not achieved by flagging nearly everyone.
- A model is **not** called successful on accuracy alone.

## Status from the reference run
These are results from our run and should be re-checked against your own notebook outputs.

| Item | Result |
|---|---|
| Churn rate | 26.5% of 7,043 customers |
| Hypothesis A | H₀ rejected (χ² = 1184.6, df = 2, p < 0.001; Cramér's V = 0.41). Churn is 42.7% for month-to-month, 11.3% for one-year and 2.8% for two-year contracts |
| Model selected (CV recall) | Logistic Regression (0.801) |
| Hypothesis B | H₀ rejected (one-sided exact p ≈ 6 × 10⁻⁸⁹). Test recall 0.783, 95% CI [0.739, 0.822] |
| Cost of that recall | Precision 0.504: 288 loyal customers flagged for 293 correctly detected churners |
| Most influential features | tenure, internet service, contract, monthly charges |

## Scope and ethics
- Public sample data, not from a Nepalese provider; no personal data is collected, and `customerID` is excluded from modelling.
- Predictions support human review of retention offers. They should not automatically determine how a customer is treated.
