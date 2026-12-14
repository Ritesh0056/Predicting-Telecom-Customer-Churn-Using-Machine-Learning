# Introduction

**Project:** Predicting Telecom Customer Churn Using Machine Learning
**Course:** AIM 402 – Statistics for Data Analysis Using Python, International American University
**Group 6:** Ritesh Shrestha · Prajwol Shrestha · Samir Rasaili · Dev Bade · Rishav KC · Aryan Dhakal

## 1. Background
Telecommunication companies earn most of their income from recurring subscriptions. When a customer cancels or switches provider, an event called **churn**, the company loses that revenue and must spend more to acquire a replacement customer. Because the market is saturated and switching is easy, keeping existing customers is a central business concern. Retention teams cannot contact every customer, so they need a way to decide whom to prioritise. Machine learning can support that decision by estimating, from information the company already holds, which customers are at higher risk of leaving.

## 2. Problem statement
Given a customer's account, subscription, service and billing information, can we predict whether the customer will leave (`Churn = Yes`) or stay (`Churn = No`), and which characteristics are most strongly associated with leaving?

This is a **supervised binary classification** problem. The output of the model is a predicted class and a risk score. It is an estimate to support human review, not a guaranteed outcome.

## 3. Aim and objectives
**Aim:** to build and evaluate an explainable, reproducible churn-prediction workflow that combines statistical analysis with machine learning.

**Objectives**
1. Obtain, check and clean the IBM Telco Customer Churn dataset, documenting every decision.
2. Explore the data and test whether churn is associated with contract type, tenure and charges.
3. Train a majority-class baseline and three models (Logistic Regression, Decision Tree, Random Forest) without data leakage.
4. Select a model using cross-validation on training data only, then evaluate it once on a held-out test set, with recall for churners as the primary metric.
5. Identify the factors most associated with churn.
6. Deliver the selected model through a simple prediction interface and a reproducible repository.

## 4. Data
We use the IBM **Telco Customer Churn** sample dataset, distributed on Kaggle by BlastChar (https://www.kaggle.com/datasets/blastchar/telco-customer-churn). It contains **7,043 customers and 21 columns**: demographics, account information (tenure, contract, payment method), subscribed services, monthly and total charges, and the `Churn` label. About **26.5%** of customers churned, so the classes are imbalanced. The identifier `customerID` is excluded from modelling.

This is a public sample dataset. It is **not** data from a Nepalese telecom provider, and its results should not automatically be generalised to other companies or markets.

## 5. Scope and limitations
- The data are a single snapshot with no dates, so we predict *who* is at risk, not *when* they will leave.
- Findings are **associations** in observational data. We do not claim that any factor causes churn.
- Accuracy alone is misleading on imbalanced data, so we report recall, precision, F1, ROC-AUC and confusion matrices.
- The scope is limited to the baseline plus three models, in line with the project plan.

## 6. Structure of the repository
| Item | Content |
|---|---|
| `notebooks/01`–`05` | Introduction, cleaning, EDA, model training, model evaluation |
| `models/` | Saved model pipeline and result tables |
| `app/app.py` | Streamlit prediction interface |
| `reports/` | Charts and the final report |
| `docs/` | This introduction, the literature review and the research questions |
