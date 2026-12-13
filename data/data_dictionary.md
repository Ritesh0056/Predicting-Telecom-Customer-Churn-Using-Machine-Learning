# Data Dictionary: `data/cleaned_telco.csv`

Source: IBM Telco Customer Churn sample dataset (Kaggle, BlastChar). 7,043 rows x 21 columns. One row = one customer.

| Column | Type | Missing | Description | Values / Range |
|---|---|---|---|---|
| customerID | identifier | 0 | Unique customer identifier (not used as a model feature) | 7,043 unique IDs |
| gender | categorical | 0 | Customer gender | Female, Male |
| SeniorCitizen | binary (0/1) | 0 | Whether the customer is a senior citizen (1 = yes, 0 = no) | 0, 1 |
| Partner | categorical | 0 | Whether the customer has a partner | No, Yes |
| Dependents | categorical | 0 | Whether the customer has dependents | No, Yes |
| tenure | numeric | 0 | Months the customer has stayed with the company | 0 to 72 |
| PhoneService | categorical | 0 | Whether the customer has phone service | No, Yes |
| MultipleLines | categorical | 0 | Whether the customer has multiple phone lines | No, No phone service, Yes |
| InternetService | categorical | 0 | Type of internet service | DSL, Fiber optic, No |
| OnlineSecurity | categorical | 0 | Online security add-on | No, No internet service, Yes |
| OnlineBackup | categorical | 0 | Online backup add-on | No, No internet service, Yes |
| DeviceProtection | categorical | 0 | Device protection add-on | No, No internet service, Yes |
| TechSupport | categorical | 0 | Tech support add-on | No, No internet service, Yes |
| StreamingTV | categorical | 0 | Streams TV through the company | No, No internet service, Yes |
| StreamingMovies | categorical | 0 | Streams movies through the company | No, No internet service, Yes |
| Contract | categorical | 0 | Contract term | Month-to-month, One year, Two year |
| PaperlessBilling | categorical | 0 | Whether the customer uses paperless billing | No, Yes |
| PaymentMethod | categorical | 0 | How the customer pays | Bank transfer (automatic), Credit card (automatic), Electronic check, Mailed check |
| MonthlyCharges | numeric | 0 | Amount charged per month (dataset currency units) | 18.25 to 118.75 |
| TotalCharges | numeric | 11 | Total amount charged to date (dataset currency units) | 18.8 to 8684.8 |
| Churn | categorical (target) | 0 | TARGET: whether the customer left (Yes) or stayed (No) | No, Yes |

## Cleaning log: what changed from the raw file

- Raw shape: 7,043 rows x 21 columns; cleaned shape: 7,043 x 21
- `TotalCharges` converted from text to numeric; 11 blank values (all customers with tenure = 0) set to missing
- Missing `TotalCharges` is **not** filled here. Notebook 04 imputes it (median) inside the training pipeline to avoid data leakage
- Duplicate rows: 0; duplicate customer IDs: 0; no rows removed
- Leading/trailing whitespace stripped from text columns
- Category labels checked against the expected lists, and found consistent
- `No internet service` and `No phone service` are kept on purpose (consistent with the service columns; the app and EDA use them)
- `SeniorCitizen` kept as 0/1; `Churn` kept as Yes/No; `customerID` kept
- No outliers removed (all values in valid ranges)
- Column names and order unchanged
