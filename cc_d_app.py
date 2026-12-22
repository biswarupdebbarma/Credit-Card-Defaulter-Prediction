import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# Import custom transformers so joblib can unpickle the pipeline
from src.transformers import TaiwanCreditFeatureEngineer, CategoricalCaster

st.set_page_config(page_title="Credit Card Default Predictor", page_icon="💳", layout="wide")

# Load model and threshold once using caching
@st.cache_resource
def load_artifact():
    model_path = Path("models/credit_default_model.pkl")
    return joblib.load(model_path)

artifact = load_artifact()
model = artifact["model"]
default_threshold = artifact.get("threshold", 0.50)

st.title("💳 Credit Card Defaulter Prediction")
st.write("Assess default risk using customer demographics, credit limit, repayment history, and billing statements.")

# Sidebar for threshold adjustment
st.sidebar.header("Model Settings")
threshold = st.sidebar.slider(
    "Classification Probability Threshold",
    min_value=0.05,
    max_value=0.95,
    value=float(default_threshold),
    step=0.01,
    help="Lower thresholds increase Recall (catch more defaulters) at the cost of more false alarms."
)

tab1, tab2 = st.tabs(["Single Customer Assessment", "Batch Prediction (CSV)"])

# --- TAB 1: SINGLE CUSTOMER ---
with tab1:
    with st.form("customer_form"):
        st.subheader("1. Customer Profile & Credit Limit")
        col1, col2, col3, col4, col5 = st.columns(5)
        
        limit_bal = col1.number_input("Credit Limit (LIMIT_BAL)", min_value=1000, value=50000, step=5000)
        age = col2.number_input("Age", min_value=18, max_value=100, value=30)
        
        sex_map = {"Male (1)": 1, "Female (2)": 2}
        sex = sex_map[col3.selectbox("Gender (SEX)", list(sex_map.keys()))]
        
        edu_map = {"Graduate School (1)": 1, "University (2)": 2, "High School (3)": 3, "Others (4)": 4}
        education = edu_map[col4.selectbox("Education", list(edu_map.keys()), index=1)]
        
        mar_map = {"Married (1)": 1, "Single (2)": 2, "Others (3)": 3}
        marriage = mar_map[col5.selectbox("Marital Status", list(mar_map.keys()), index=1)]

        st.subheader("2. Repayment Status (Past 6 Months)")
        st.caption("-2: No consumption | -1: Paid in full | 0: Revolving credit | 1–8: Months delayed")
        pay_cols = st.columns(6)
        pay_keys = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
        pay_labels = ["Sept (PAY_0)", "Aug (PAY_2)", "Jul (PAY_3)", "Jun (PAY_4)", "May (PAY_5)", "Apr (PAY_6)"]
        pay_vals = {}
        for col, key, label in zip(pay_cols, pay_keys, pay_labels):
            pay_vals[key] = col.selectbox(label, options=[-2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8], index=2)

        st.subheader("3. Bill Statement Amounts (Past 6 Months)")
        bill_cols = st.columns(6)
        bill_vals = {}
        for i, col in enumerate(bill_cols, start=1):
            bill_vals[f"BILL_AMT{i}"] = col.number_input(f"BILL_AMT{i}", value=10000.0, step=1000.0)

        st.subheader("4. Previous Payment Amounts (Past 6 Months)")
        pamt_cols = st.columns(6)
        pamt_vals = {}
        for i, col in enumerate(pamt_cols, start=1):
            pamt_vals[f"PAY_AMT{i}"] = col.number_input(f"PAY_AMT{i}", min_value=0.0, value=2000.0, step=500.0)

        submitted = st.form_submit_button("Predict Default Risk", type="primary")

    if submitted:
        input_data = {
            "LIMIT_BAL": limit_bal,
            "SEX": sex,
            "EDUCATION": education,
            "MARRIAGE": marriage,
            "AGE": age,
            **pay_vals,
            **bill_vals,
            **pamt_vals,
        }
        input_df = pd.DataFrame([input_data])

        prob = model.predict_proba(input_df)[0, 1]
        prediction = int(prob >= threshold)

        st.divider()
        res_col1, res_col2 = st.columns(2)
        res_col1.metric("Default Probability", f"{prob:.2%}")
        if prediction == 1:
            res_col2.error(f"High Risk: Predicted **Defaulter** (Threshold: {threshold:.2f})")
        else:
            res_col2.success(f"Low Risk: Predicted **Non-Defaulter** (Threshold: {threshold:.2f})")

# --- TAB 2: BATCH CSV UPLOAD ---
with tab2:
    st.write("Upload a CSV containing customer records (e.g., `sample_customers.csv`).")
    uploaded_file = st.file_uploader("Choose a CSV file", type="csv")

    if uploaded_file is not None:
        batch_df = pd.read_csv(uploaded_file)
        st.write("Preview of uploaded data:", batch_df.head())

        # Drop target or ID columns if present before predicting
        feature_df = batch_df.drop(columns=["ID", "Defaulter", "default.payment.next.month"], errors="ignore")

        if st.button("Run Batch Predictions"):
            probs = model.predict_proba(feature_df)[:, 1]
            results_df = batch_df.copy()
            results_df["Default_Probability"] = probs.round(4)
            results_df["Predicted_Defaulter"] = (probs >= threshold).astype(int)

            st.dataframe(results_df, use_container_width=True)

            csv_out = results_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="Download Predictions CSV",
                data=csv_out,
                file_name="credit_default_predictions.csv",
                mime="text/csv",
            )
