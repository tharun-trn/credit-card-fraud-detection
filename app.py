import joblib
import pandas as pd
import shap
import streamlit as st

st.set_page_config(page_title="Credit Card Fraud Detector", page_icon="🛡️")
st.title("🛡️ Credit Card Fraud Detection System")

pipeline = joblib.load("fraud_pipeline.joblib")
model = pipeline["model"]
scaler = pipeline["scaler"]
threshold = pipeline["threshold"]
features = pipeline["features"]

uploaded_file = st.file_uploader(
    "Upload a CSV file with transactions", type=["csv"]
)

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    X_input = df[features].copy()
    
    X_input_scaled = scaler.transform(X_input)

    probs = model.predict_proba(X_input_scaled)[:, 1]
    preds = (probs >= threshold).astype(int)

    df["Fraud_Probability"] = probs
    df["Prediction"] = ["FRAUD" if p == 1 else "Legitimate" for p in preds]

    st.metric("Transactions Scanned", len(df))
    st.metric("Flagged as Fraud", int(preds.sum()))
    st.dataframe(df.head(20))