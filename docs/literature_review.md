# Literature Review

> **Note to the group (delete before submitting):** these sources are real and widely cited, but the summaries are written at a general level. Open each paper, confirm the details match how you cite it, and add 2–4 more sources you have actually read. Do not cite anything you have not checked.

## 1. Why churn matters
Customer retention has long been treated as an economic priority. Reichheld and Sasser (1990) argued that even small improvements in customer retention can produce large gains in profit, because retained customers cost less to serve than newly acquired ones. In telecommunications, where services are subscription-based and competition is strong, this logic makes churn prediction a standard analytical task. Studies of the sector also examine *why* customers leave. Ahn, Han and Lee (2006), for example, studied determinants of churn in the mobile market and found that factors such as call quality, tariff and customer characteristics were associated with leaving. This supports our use of account, service and billing variables as predictors, while reminding us that such factors describe associations rather than proven causes.

## 2. Machine-learning approaches to churn prediction
A large body of work treats churn as a supervised classification problem. Vafeiadis et al. (2015) compared several techniques, including neural networks, decision trees, support vector machines, naive Bayes and logistic regression, on a telecom dataset, and also examined boosting. Their work illustrates the common practice of benchmarking several model families rather than relying on one. Verbeke et al. (2012) evaluated a wide range of classification techniques for telecom churn and argued that models should be judged by their business value (for example profit from a retention campaign) and not only by statistical accuracy. This motivates our focus on a metric tied to the retention decision, recall for churners, together with precision so that the cost of false alarms stays visible.

Our chosen models follow this tradition. **Logistic regression** is a long-established, interpretable method that models the probability of a binary outcome (Hosmer, Lemeshow & Sturdivant, 2013). **Decision trees** produce human-readable rules and capture non-linear patterns. **Random forests** (Breiman, 2001) combine many trees trained on random subsets of data and features, which usually improves generalisation and reduces overfitting relative to a single tree. Using one model from each of these families gives a balanced comparison between interpretability and flexibility.

## 3. Class imbalance and evaluation metrics
Churners are usually a minority of customers, and this imbalance affects both training and evaluation. Burez and Van den Poel (2009) studied methods for handling class imbalance in churn prediction and showed that the choice of technique and evaluation measure matters. We address imbalance with stratified splitting and class weighting inside the training pipeline. On evaluation, a model that predicts "no churn" for everyone can look accurate while detecting no churners, so accuracy is a poor primary metric. Saito and Rehmsmeier (2015) show that precision–recall plots are more informative than ROC curves when the positive class is rare, which is why we report both ROC-AUC and precision–recall results alongside recall, precision and F1.

## 4. Validation, leakage and statistical comparison
Fair evaluation requires that no information from the test data influences training. Kaufman et al. (2012) describe how such **data leakage** produces over-optimistic results in data-mining projects. To avoid it, we fit imputation, scaling and encoding inside scikit-learn pipelines (Pedregosa et al., 2011), select models with cross-validation on training data only, and use the test set once at the end. To compare classifiers statistically on the same test cases, McNemar's test for paired outcomes is a recognised choice (Dietterich, 1998). We use its exact (binomial) form for our hypothesis about the model's recall.

## 5. Gap and contribution
Most published churn studies use proprietary operator data or focus on maximising predictive performance. This project uses an open sample dataset and emphasises a transparent, leakage-free and reproducible workflow, a statistical test for the data hypothesis (contract type and churn) and for the model hypothesis (recall versus baseline), and a plain discussion of limitations. Its contribution is therefore methodological and educational. It demonstrates good practice on an accessible dataset, and does not claim new findings about any real operator.

## References
Ahn, J.-H., Han, S.-P., & Lee, Y.-S. (2006). Customer churn analysis: Churn determinants and mediation effects of partial defection in the Korean mobile telecommunications service industry. *Telecommunications Policy, 30*(10–11), 552–568.

Breiman, L. (2001). Random forests. *Machine Learning, 45*(1), 5–32.

Burez, J., & Van den Poel, D. (2009). Handling class imbalance in customer churn prediction. *Expert Systems with Applications, 36*(3), 4626–4636.

Dietterich, T. G. (1998). Approximate statistical tests for comparing supervised classification learning algorithms. *Neural Computation, 10*(7), 1895–1923.

Hosmer, D. W., Lemeshow, S., & Sturdivant, R. X. (2013). *Applied logistic regression* (3rd ed.). Wiley.

Kaufman, S., Rosset, S., Perlich, C., & Stitelman, O. (2012). Leakage in data mining: Formulation, detection, and avoidance. *ACM Transactions on Knowledge Discovery from Data, 6*(4), Article 15.

Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research, 12*, 2825–2830.

Reichheld, F. F., & Sasser, W. E. (1990). Zero defections: Quality comes to services. *Harvard Business Review, 68*(5), 105–111.

Saito, T., & Rehmsmeier, M. (2015). The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets. *PLOS ONE, 10*(3), e0118432.

Vafeiadis, T., Diamantaras, K. I., Sarigiannidis, G., & Chatzisavvas, K. C. (2015). A comparison of machine learning techniques for customer churn prediction. *Simulation Modelling Practice and Theory, 55*, 1–9.

Verbeke, W., Dejaeger, K., Martens, D., Hur, J., & Baesens, B. (2012). New insights into churn prediction in the telecommunication sector: A profit driven data mining approach. *European Journal of Operational Research, 218*(1), 211–229.

IBM / BlastChar. *Telco Customer Churn* [Data set]. Kaggle. https://www.kaggle.com/datasets/blastchar/telco-customer-churn
