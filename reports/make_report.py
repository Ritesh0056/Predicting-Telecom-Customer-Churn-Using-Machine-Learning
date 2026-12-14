"""Builds reports/final_report.pdf (an auto-generated DRAFT) from saved results and charts.

Run from the project root after notebooks 01-05:   python reports/make_report.py
Numbers come from models/*.csv, so the draft always matches your latest run.
Edit the TEXT blocks below (or write the final version in Word) before submitting.
"""
from pathlib import Path

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

ROOT = Path(__file__).resolve().parent.parent
CH, MD, DATA = ROOT / "reports" / "charts", ROOT / "models", ROOT / "data"
OUT = ROOT / "reports" / "final_report.pdf"

cv = pd.read_csv(MD / "cv_results.csv")
test = pd.read_csv(MD / "test_results.csv")
imp = pd.read_csv(MD / "feature_importance.csv")
df = pd.read_csv(DATA / "cleaned_telco.csv")
best = cv.iloc[0]["Model"]
bt = test[test["Model"] == best].iloc[0]
churn_rate = (df["Churn"] == "Yes").mean() * 100
by_contract = df.groupby("Contract")["Churn"].apply(lambda s: (s == "Yes").mean() * 100)

ss = getSampleStyleSheet()
H1 = ParagraphStyle("H1", parent=ss["Heading1"], fontSize=16, spaceBefore=10, textColor=colors.HexColor("#1f4e5f"))
H2 = ParagraphStyle("H2", parent=ss["Heading2"], fontSize=12, textColor=colors.HexColor("#1f4e5f"))
B = ParagraphStyle("B", parent=ss["BodyText"], fontSize=10, leading=14)
SM = ParagraphStyle("SM", parent=B, fontSize=8, textColor=colors.grey)


def table(frame, fmt="{:.3f}"):
    rows = [list(frame.columns)] + [[fmt.format(v) if isinstance(v, float) else str(v) for v in r] for r in frame.values]
    t = Table(rows, hAlign="LEFT")
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f4e5f")),
                           ("TEXTCOLOR", (0, 0), (-1, 0), colors.white), ("FONTSIZE", (0, 0), (-1, -1), 8),
                           ("GRID", (0, 0), (-1, -1), 0.3, colors.lightgrey),
                           ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f2f6f7")])]))
    return t


def fig(name, width=15):
    p = CH / name
    if not p.exists():
        return Spacer(1, 0)
    from reportlab.lib.utils import ImageReader
    w, h = ImageReader(str(p)).getSize()
    return Image(str(p), width=width * cm, height=width * cm * h / w)


S = []
S += [Paragraph("Predicting Telecom Customer Churn Using Machine Learning", ss["Title"]),
      Paragraph("AIM 402 - Statistics for Data Analysis Using Python · Group 6 · International American University", B),
      Paragraph("Ritesh Shrestha · Prajwol Shrestha · Samir Rasaili · Dev Bade · Rishav KC · Aryan Dhakal", B),
      Paragraph("<b>AUTO-GENERATED DRAFT.</b> Review and rewrite in the group's own words before submission.", SM),
      Spacer(1, 8)]

S += [Paragraph("1. Introduction", H1),
      Paragraph("Customer churn reduces recurring revenue for telecom companies. This project asks: <i>How effectively can "
                "machine learning predict telecom customer churn from account and service information, and which factors are "
                "most strongly associated with churn?</i> We use the public IBM Telco Customer Churn sample "
                f"({len(df):,} customers, 21 columns). It is not data from a Nepalese provider, so conclusions should not be "
                "generalized automatically.", B)]

S += [Paragraph("2. Data and cleaning", H1),
      Paragraph("No duplicate customers or invalid labels were found. <b>TotalCharges</b> was stored as text; 11 blank values "
                "(all customers with tenure = 0) were converted to missing and median-imputed inside the training pipeline to "
                "avoid leakage. <b>customerID</b> was excluded from the features. No rows were removed.", B),
      Paragraph(f"Overall churn rate: <b>{churn_rate:.1f}%</b>, so the classes are imbalanced and a majority-class model reaches "
                f"~{100 - churn_rate:.0f}% accuracy while detecting no churners.", B), fig("eda_01_class_balance.png", 8)]

S += [Paragraph("3. Exploratory analysis and hypothesis A", H1),
      Paragraph("Churn rate by contract: " + "; ".join(f"{k} {v:.1f}%" for k, v in by_contract.items()) + ". A chi-square test "
                "of independence rejects H0 (churn independent of contract type) at alpha = 0.05; see notebook 03 for the "
                "statistic, p-value and Cramer's V. This is an association in observational data, not proof of causation.", B),
      fig("eda_02_churn_by_contract.png", 12), fig("eda_07_churn_by_tenure_band.png", 11), PageBreak()]

S += [Paragraph("4. Modelling approach", H1),
      Paragraph("Stratified 80/20 train-test split (random_state 42). All preprocessing (imputation, scaling, one-hot encoding) is "
                "inside scikit-learn pipelines. Models: majority baseline, Logistic Regression, Decision Tree and Random Forest "
                "(class-weighted). Selection used 5-fold stratified cross-validation on the training set only, with recall for "
                "churners as the primary metric (ties broken by F1).", B),
      Paragraph("Cross-validation results (training data)", H2), table(cv.round(3))]

S += [Spacer(1, 8), Paragraph("5. Held-out test results", H1),
      Paragraph(f"Selected model: <b>{best}</b>. On the untouched test set it detected <b>{int(bt.TP)}</b> of "
                f"{int(bt.TP + bt.FN)} churners (recall {bt.Recall:.3f}), with precision {bt.Precision:.3f}, F1 {bt.F1:.3f}, "
                f"accuracy {bt.Accuracy:.3f} and ROC-AUC {bt['ROC-AUC']:.3f}. It wrongly flagged {int(bt.FP)} loyal customers.", B),
      table(test.round(3)), Spacer(1, 6), fig("eval_01_model_comparison.png", 12), fig("eval_02_confusion_matrices.png", 17), PageBreak()]

S += [Paragraph("6. Hypothesis B and interpretation", H1),
      Paragraph("A one-sided exact McNemar (binomial) test on actual churners compares the selected model with the majority "
                "baseline. Because the baseline never predicts churn, rejecting H0 is expected and is a low bar; the more informative "
                "comparison is between the real models, where differences are small (see notebook 05).", B),
      Paragraph("Most influential features (permutation importance)", H2),
      table(imp.head(8).round(4)), Spacer(1, 6), fig("eval_04_permutation_importance.png", 11),
      fig("eval_05_threshold_tradeoff.png", 11)]

S += [Paragraph("7. Limitations and recommendations", H1),
      Paragraph("• Public IBM sample, not a real regional provider. • No time dimension, so we cannot forecast when customers leave. "
                "• Associations are not causes. • Class weighting inflates predicted probabilities, so scores are best used for ranking. "
                "• Precision is modest: roughly half of flagged customers would not have churned, so outreach should be low-cost "
                "and predictions reviewed by humans. Recommended next steps: tune the decision threshold to the retention budget, "
                "test on data from the target market, and monitor model drift.", B)]

S += [Paragraph("8. Reproducibility", H1),
      Paragraph("Code, notebooks and the Streamlit app are in the project repository; run notebooks 01-05 in order, then "
                "<font face='Courier'>streamlit run app/app.py</font>. See README.md.", B)]

SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm, bottomMargin=1.8 * cm,
                  title="Predicting Telecom Customer Churn").build(S)
print("Saved", OUT)
