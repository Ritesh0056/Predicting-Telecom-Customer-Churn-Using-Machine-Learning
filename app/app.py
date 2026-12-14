import joblib
import pandas as pd
import streamlit as st

st.title("Customer Churn Prediction")
st.write("Fill in the customer details and click Predict.")

# load the model made by Aryan

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "telco_churn_model.joblib"

model = joblib.load(MODEL_PATH)

yes_no = ["No", "Yes"]

st.header("Customer details")
gender = st.selectbox("Gender", ["Female", "Male"])
senior = st.selectbox("Senior citizen", yes_no)
partner = st.selectbox("Partner", yes_no)
dependents = st.selectbox("Dependents", yes_no)
tenure = st.number_input("Months with the company", 0, 100, 12)

st.header("Services")
phone = st.selectbox("Phone service", yes_no)
lines = st.selectbox("Multiple lines", ["No", "Yes", "No phone service"])
internet = st.selectbox("Internet service", ["DSL", "Fiber optic", "No"])

extra = ["No", "Yes", "No internet service"]
security = st.selectbox("Online security", extra)
backup = st.selectbox("Online backup", extra)
protection = st.selectbox("Device protection", extra)
support = st.selectbox("Tech support", extra)
tv = st.selectbox("Streaming TV", extra)
movies = st.selectbox("Streaming movies", extra)

st.header("Billing")
contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
paperless = st.selectbox("Paperless billing", yes_no)
payment = st.selectbox("Payment method", ["Electronic check", "Mailed check",
                       "Bank transfer (automatic)", "Credit card (automatic)"])
monthly = st.number_input("Monthly charges", 0.0, 500.0, 70.0)
total = st.number_input("Total charges", 0.0, 50000.0, 840.0)

if st.button("Predict"):
    # column names must be same as the dataset
    customer = pd.DataFrame([{
        "gender": gender,
        "SeniorCitizen": 1 if senior == "Yes" else 0,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone,
        "MultipleLines": lines,
        "InternetService": internet,
        "OnlineSecurity": security,
        "OnlineBackup": backup,
        "DeviceProtection": protection,
        "TechSupport": support,
        "StreamingTV": tv,
        "StreamingMovies": movies,
        "Contract": contract,
        "PaperlessBilling": paperless,
        "PaymentMethod": payment,
        "MonthlyCharges": monthly,
        "TotalCharges": total,
    }])

    result = model.predict(customer)[0]
    # second value is the chance of leaving
    chance = model.predict_proba(customer)[0][1]

    if result == "Yes" or result == 1:
        st.error("This customer may leave.")
    else:
        st.success("This customer will probably stay.")

    st.write(f"Chance of leaving: {chance:.0%}")