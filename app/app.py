"""Streamlit app: predict churn risk for one telecom customer.

Run from the project root:   streamlit run app/app.py
Requires models/telco_churn_model.joblib (created by notebooks/04_model_training.ipynb).
"""
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "telco_churn_model.joblib"

st.set_page_config(page_title="Telco Churn Predictor", page_icon="📉", layout="wide")


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


st.title("📉 Telecom Customer Churn Predictor")
st.caption("AIM 402 · Group 6 · Trained on the public IBM Telco sample dataset (not data from a Nepalese provider).")

if not MODEL_PATH.exists():
    st.error("Model file not found. Run notebooks 01-04 first (notebook 04 saves `models/telco_churn_model.joblib`).")
    st.stop()

model = load_model()

# ---------------------------------------------------------------- inputs
with st.sidebar:
    st.header("Customer profile")
    st.subheader("Account")
    tenure = st.slider("Tenure (months)", 0, 72, 12)
    contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
    paperless = st.selectbox("Paperless billing", ["Yes", "No"])
    payment = st.selectbox("Payment method", ["Electronic check", "Mailed check",
                                              "Bank transfer (automatic)", "Credit card (automatic)"])
    monthly = st.number_input("Monthly charges", 0.0, 200.0, 70.0, step=0.5)
    auto_total = st.checkbox("Estimate total charges as tenure x monthly", value=True)
    total = tenure * monthly if auto_total else st.number_input("Total charges", 0.0, 10000.0, 840.0, step=10.0)

    st.subheader("Demographics")
    gender = st.selectbox("Gender", ["Female", "Male"])
    senior = st.selectbox("Senior citizen", ["No", "Yes"])
    partner = st.selectbox("Partner", ["No", "Yes"])
    dependents = st.selectbox("Dependents", ["No", "Yes"])

    st.subheader("Services")
    phone = st.selectbox("Phone service", ["Yes", "No"])
    multiple = st.selectbox("Multiple lines", ["No", "Yes", "No phone service"])
    internet = st.selectbox("Internet service", ["Fiber optic", "DSL", "No"])

    add_on_options = ["No", "Yes"] if internet != "No" else ["No internet service"]
    online_sec = st.selectbox("Online security", add_on_options)
    online_bkp = st.selectbox("Online backup", add_on_options)
    device = st.selectbox("Device protection", add_on_options)
    tech = st.selectbox("Tech support", add_on_options)
    stv = st.selectbox("Streaming TV", add_on_options)
    smv = st.selectbox("Streaming movies", add_on_options)

# Keep dependent fields consistent with the dataset's categories
if phone == "No":
    multiple = "No phone service"

customer = pd.DataFrame([{
    "gender": gender, "SeniorCitizen": 1 if senior == "Yes" else 0, "Partner": partner,
    "Dependents": dependents, "tenure": tenure, "PhoneService": phone, "MultipleLines": multiple,
    "InternetService": internet, "OnlineSecurity": online_sec, "OnlineBackup": online_bkp,
    "DeviceProtection": device, "TechSupport": tech, "StreamingTV": stv, "StreamingMovies": smv,
    "Contract": contract, "PaperlessBilling": paperless, "PaymentMethod": payment,
    "MonthlyCharges": monthly, "TotalCharges": total,
}])

# ---------------------------------------------------------------- output
prob = float(model.predict_proba(customer)[0, 1])
pred = int(model.predict(customer)[0])

col1, col2 = st.columns([1, 1])
with col1:
    st.subheader("Prediction")
    if pred == 1:
        st.error("⚠️ Flagged as **likely to churn**")
    else:
        st.success("✅ Flagged as **likely to stay**")
    st.metric("Churn risk score", f"{prob:.0%}")
    st.progress(min(max(prob, 0.0), 1.0))
    band = "High" if prob >= 0.7 else "Medium" if prob >= 0.4 else "Low"
    st.write(f"Risk band: **{band}**")
    st.caption("The model is class-weighted, so this score over-states real-world probability. "
               "Use it to rank customers for review, not as a literal probability. "
               "Predictions should support human decisions, not replace them.")

with col2:
    st.subheader("Customer summary")
    st.dataframe(customer.T.rename(columns={0: "Value"}).astype(str), width="stretch", height=420)

with st.expander("About this model"):
    st.markdown(
        "- **Task:** binary classification (`Churn = Yes/No`)\n"
        "- **Pipeline:** imputation, scaling, one-hot encoding and classifier saved together\n"
        "- **Primary metric:** recall for churners; see `reports/` and notebook 05 for test results\n"
        "- **Limitations:** public sample data, observational associations only, no time dimension"
    )