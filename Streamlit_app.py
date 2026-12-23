import joblib
import numpy as np
import pandas as pd
import streamlit as st

# ---------------------------------------------------------
# 1. Page Config & Artifact Loading
# ---------------------------------------------------------
st.set_page_config(
    page_title="Credit Default Risk Workbench",
    page_icon="💳",
    layout="wide",
)

MODEL_PATH = "credit_default_model.pkl"  # <-- Set to your exact filename in GitHub


@st.cache_resource
def load_artifact(path: str):
    try:
        data = joblib.load(path)
        if isinstance(data, dict) and "model" in data:
            return data
        return {"model": data}
    except Exception as e:
        st.error(f"Failed to load model artifact from `{path}`: {e}")
        return None


artifact = load_artifact(MODEL_PATH)

# ---------------------------------------------------------
# 2. Extract Metadata & Helper Functions
# ---------------------------------------------------------
RAW_COLUMNS = [
    "LIMIT_BAL", "SEX", "EDUCATION", "MARRIAGE", "AGE",
    "PAY_1", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6",
    "BILL_AMT1", "BILL_AMT2", "BILL_AMT3", "BILL_AMT4", "BILL_AMT5", "BILL_AMT6",
    "PAY_AMT1", "PAY_AMT2", "PAY_AMT3", "PAY_AMT4", "PAY_AMT5", "PAY_AMT6",
]

MONTH_NAMES = ["September", "August", "July", "June", "May", "April"]


def compute_age_category(age: int) -> str:
    """Matches the exact en-dash bins stored in artifact['category_values']['AGE_CATEGORY']."""
    if age < 30:
        return "20–29"
    elif age < 40:
        return "30–39"
    elif age < 50:
        return "40–49"
    elif age < 60:
        return "50–59"
    return "60–79"


def prepare_features(df: pd.DataFrame, expected_cols: list[str]) -> pd.DataFrame:
    """Computes AGE_CATEGORY, enforces categorical dtypes, and aligns column order."""
    out = df.copy()
    if "AGE_CATEGORY" not in out.columns:
        out["AGE_CATEGORY"] = out["AGE"].apply(compute_age_category)

    for col in ["SEX", "EDUCATION", "MARRIAGE"]:
        out[col] = out[col].astype(int)
    out["AGE_CATEGORY"] = out["AGE_CATEGORY"].astype(str)

    return out[expected_cols]


# Fallback defaults matching your artifact's stored defaults
DEFAULT_VALUES = {
    "LIMIT_BAL": 150000, "SEX": 2, "EDUCATION": 2, "MARRIAGE": 1, "AGE": 34,
    "PAY_1": 0, "PAY_2": 0, "PAY_3": 0, "PAY_4": 0, "PAY_5": 0, "PAY_6": 0,
    "BILL_AMT1": 45000, "BILL_AMT2": 42000, "BILL_AMT3": 40000,
    "BILL_AMT4": 38000, "BILL_AMT5": 35000, "BILL_AMT6": 32000,
    "PAY_AMT1": 5000, "PAY_AMT2": 5000, "PAY_AMT3": 5000,
    "PAY_AMT4": 5000, "PAY_AMT5": 5000, "PAY_AMT6": 5000,
}

PRESETS = {
    "Default Baseline Profile": DEFAULT_VALUES,
    "Low-Risk Customer (Pays Duly)": {
        **DEFAULT_VALUES,
        "LIMIT_BAL": 300000, "SEX": 1, "EDUCATION": 1, "AGE": 42,
        "PAY_1": -1, "PAY_2": -1, "PAY_3": -1, "PAY_4": -1, "PAY_5": -1, "PAY_6": -1,
        "BILL_AMT1": 18000, "BILL_AMT2": 22000, "BILL_AMT3": 15000,
        "BILL_AMT4": 19000, "BILL_AMT5": 14000, "BILL_AMT6": 16000,
        "PAY_AMT1": 18000, "PAY_AMT2": 22000, "PAY_AMT3": 15000,
        "PAY_AMT4": 19000, "PAY_AMT5": 14000, "PAY_AMT6": 16000,
    },
    "Borderline Customer (High Utilization)": {
        **DEFAULT_VALUES,
        "LIMIT_BAL": 80000, "MARRIAGE": 2, "AGE": 29,
        "PAY_3": 1,
        "BILL_AMT1": 74000, "BILL_AMT2": 72000, "BILL_AMT3": 70000,
        "BILL_AMT4": 68000, "BILL_AMT5": 65000, "BILL_AMT6": 62000,
        "PAY_AMT1": 2500, "PAY_AMT2": 2500, "PAY_AMT3": 0,
        "PAY_AMT4": 2500, "PAY_AMT5": 2500, "PAY_AMT6": 2500,
    },
    "High-Risk Customer (Repeated Delays)": {
        **DEFAULT_VALUES,
        "LIMIT_BAL": 50000, "SEX": 1, "EDUCATION": 3, "MARRIAGE": 2, "AGE": 26,
        "PAY_1": 2, "PAY_2": 2, "PAY_3": 2, "PAY_4": 3, "PAY_5": 2, "PAY_6": 2,
        "BILL_AMT1": 49500, "BILL_AMT2": 48800, "BILL_AMT3": 47500,
        "BILL_AMT4": 46000, "BILL_AMT5": 44000, "BILL_AMT6": 42000,
        "PAY_AMT1": 0, "PAY_AMT2": 1000, "PAY_AMT3": 0,
        "PAY_AMT4": 0, "PAY_AMT5": 1500, "PAY_AMT6": 1000,
    },
}

if artifact is not None:
    model = artifact["model"]
    expected_features = artifact.get("feature_names", RAW_COLUMNS + ["AGE_CATEGORY"])
    cat_options = artifact.get("category_options", {})
    importances = artifact.get("_prediction_values_change", None)
else:
    model = None
    expected_features = RAW_COLUMNS + ["AGE_CATEGORY"]
    cat_options = {}
    importances = None

# ---------------------------------------------------------
# 3. Sidebar Controls
# ---------------------------------------------------------
st.sidebar.header("Workbench Controls")

selected_preset = st.sidebar.selectbox(
    "Quick-Fill Sample Profile",
    options=list(PRESETS.keys()),
    index=0,
)
defaults = PRESETS[selected_preset]

threshold = st.sidebar.slider(
    "Default Decision Threshold",
    min_value=0.05,
    max_value=0.95,
    value=0.50,
    step=0.01,
    help="Note: This CatBoost model uses Balanced class weights (1 : 3.52).",
)

st.sidebar.divider()
st.sidebar.markdown(
    "**Model Metadata**\n"
    "- Estimator: `CatBoostClassifier`\n"
    "- Class Weights: `Balanced`\n"
    "- Features: 23 Raw + `AGE_CATEGORY`"
)

# ---------------------------------------------------------
# 4. Main Screen Tabs
# ---------------------------------------------------------
st.title("💳 Credit Default Risk Workbench")
st.caption("Powered by CatBoostClassifier trained on the Taiwan Credit Card Default dataset.")

tab_single, tab_batch, tab_insights = st.tabs(
    ["Single Applicant Evaluation", "Batch CSV Scoring", "Model Feature Importance"]
)

# =========================================================
# TAB 1: SINGLE APPLICANT EVALUATION
# =========================================================
with tab_single:
    with st.form("applicant_form"):
        sub_profile, sub_pay, sub_bills = st.tabs(
            ["1. Profile & Limit", "2. Repayment Status (PAY_1–6)", "3. Bills & Payments"]
        )

        # Helper to read label->code dicts directly from your artifact
        sex_map = cat_options.get("SEX", {"Male": 1, "Female": 2})
        edu_map = cat_options.get("EDUCATION", {"Graduate school": 1, "University": 2, "High school": 3, "Other": 4})
        mar_map = cat_options.get("MARRIAGE", {"Married": 1, "Single": 2, "Other": 3})
        pay_map = cat_options.get(
            "PAY_1",
            {"No consumption": -2, "Paid duly": -1, "Revolving credit": 0, **{f"Payment delayed {i} month(s)": i for i in range(1, 9)}},
        )

        def default_index(mapping: dict, target_code: int) -> int:
            codes = list(mapping.values())
            return codes.index(target_code) if target_code in codes else 0

        with sub_profile:
            c1, c2, c3 = st.columns(3)
            limit_bal = c1.number_input(
                "Credit Limit (LIMIT_BAL)", min_value=1000, max_value=2000000,
                value=int(defaults["LIMIT_BAL"]), step=5000
            )
            age = c2.number_input(
                "Age (AGE)", min_value=20, max_value=79, value=int(defaults["AGE"]), step=1,
                help=f"Automatically binned into AGE_CATEGORY (currently: {compute_age_category(int(defaults['AGE']))})"
            )
            sex_label = c3.selectbox("Sex", options=list(sex_map.keys()), index=default_index(sex_map, defaults["SEX"]))

            c4, c5 = st.columns(2)
            edu_label = c4.selectbox("Education", options=list(edu_map.keys()), index=default_index(edu_map, defaults["EDUCATION"]))
            mar_label = c5.selectbox("Marital Status", options=list(mar_map.keys()), index=default_index(mar_map, defaults["MARRIAGE"]))

        with sub_pay:
            pay_inputs = {}
            cols = st.columns(3)
            for idx, month in enumerate(MONTH_NAMES):
                col_name = f"PAY_{idx + 1}"
                col_map = cat_options.get(col_name, pay_map)
                with cols[idx % 3]:
                    chosen_label = st.selectbox(
                        f"{month} ({col_name})",
                        options=list(col_map.keys()),
                        index=default_index(col_map, defaults[col_name]),
                    )
                    pay_inputs[col_name] = col_map[chosen_label]

        with sub_bills:
            bill_inputs = {}
            pay_amt_inputs = {}
            for idx, month in enumerate(MONTH_NAMES):
                b_col = f"BILL_AMT{idx + 1}"
                p_col = f"PAY_AMT{idx + 1}"
                c_left, c_right = st.columns(2)
                bill_inputs[b_col] = c_left.number_input(
                    f"{month} Bill ({b_col})", value=float(defaults[b_col]), step=1000.0
                )
                pay_amt_inputs[p_col] = c_right.number_input(
                    f"{month} Payment ({p_col})", min_value=0.0, value=float(defaults[p_col]), step=500.0
                )

        submitted = st.form_submit_button("Evaluate Credit Risk", type="primary", use_container_width=True)

    if submitted and model is not None:
        raw_row = {
            "LIMIT_BAL": limit_bal,
            "SEX": sex_map[sex_label],
            "EDUCATION": edu_map[edu_label],
            "MARRIAGE": mar_map[mar_label],
            "AGE": age,
            **pay_inputs,
            **bill_inputs,
            **pay_amt_inputs,
        }
        X_input = prepare_features(pd.DataFrame([raw_row]), expected_features)
        prob_default = float(model.predict_proba(X_input)[0, 1])
        is_high_risk = prob_default >= threshold

        st.divider()
        st.subheader("Risk Assessment Summary")

        utilization = (bill_inputs["BILL_AMT1"] / limit_bal * 100) if limit_bal > 0 else 0.0
        total_billed = sum(bill_inputs.values())
        total_paid = sum(pay_amt_inputs.values())
        pay_ratio = (total_paid / total_billed * 100) if total_billed > 0 else 100.0

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Default Risk Score", f"{prob_default:.1%}")
        m2.metric(
            "Decision",
            "HIGH RISK / FLAG" if is_high_risk else "APPROVE",
            delta=f"Cutoff: {threshold:.0%}",
            delta_color="inverse" if is_high_risk else "normal",
        )
        m3.metric("Current Utilization", f"{utilization:.1f}%")
        m4.metric("Age Group", X_input["AGE_CATEGORY"].iloc[0])

        chart_col, notes_col = st.columns([3, 2])
        with chart_col:
            st.markdown("**6-Month Bill vs. Payment Trend (Chronological)**")
            trend_df = pd.DataFrame({
                "Month": MONTH_NAMES[::-1],
                "Bill Statement": [bill_inputs[f"BILL_AMT{i}"] for i in range(6, 0, -1)],
                "Amount Paid": [pay_amt_inputs[f"PAY_AMT{i}"] for i in range(6, 0, -1)],
            }).set_index("Month")
            st.line_chart(trend_df)

        with notes_col:
            st.markdown("**Key Risk Indicators**")
            delayed_months = sum(1 for v in pay_inputs.values() if v >= 1)
            if delayed_months > 0:
                st.warning(f"Payment delays recorded in **{delayed_months} of 6** months.")
            else:
                st.success("No payment delays recorded in the past 6 months.")

            if utilization > 80:
                st.warning(f"High credit utilization (**{utilization:.1f}%** of limit).")
            elif utilization > 50:
                st.info(f"Moderate credit utilization (**{utilization:.1f}%** of limit).")
            else:
                st.success(f"Healthy credit utilization (**{utilization:.1f}%** of limit).")

            if total_billed > 0 and pay_ratio < 15:
                st.warning(f"Low repayment coverage (**{pay_ratio:.1f}%** of 6-month bills paid).")

# =========================================================
# TAB 2: BATCH CSV SCORING
# =========================================================
with tab_batch:
    st.markdown("Upload a CSV with the 23 raw columns (`AGE_CATEGORY` is generated automatically if missing).")

    # Create a sample CSV from your presets so users can download it before uploading
    sample_template = pd.DataFrame(
        [PRESETS[k] for k in list(PRESETS.keys())[1:]]
    )[RAW_COLUMNS]

    st.download_button(
        label="⬇️ Download sample CSV template",
        data=sample_template.to_csv(index=False).encode("utf-8"),
        file_name="credit_risk_sample.csv",
        mime="text/csv",
    )

    uploaded_file = st.file_uploader("Upload Customer CSV", type=["csv"])

    if uploaded_file is not None and model is not None:
        batch_df = pd.read_csv(uploaded_file)
        missing_cols = [c for c in RAW_COLUMNS if c not in batch_df.columns]

        if missing_cols:
            st.error(f"Missing required columns: `{missing_cols}`")
        else:
            X_batch = prepare_features(batch_df, expected_features)
            probs = model.predict_proba(X_batch)[:, 1]

            results_df = batch_df.copy()
            results_df["AGE_CATEGORY"] = X_batch["AGE_CATEGORY"]
            results_df["Default_Probability"] = np.round(probs, 4)
            results_df["Risk_Decision"] = np.where(probs >= threshold, "High Risk", "Approve")

            st.success(f"Scored {len(results_df)} applicants using threshold {threshold:.0%}.")
            st.dataframe(results_df.head(25), use_container_width=True)

            st.download_button(
                label="Download Predictions (CSV)",
                data=results_df.to_csv(index=False).encode("utf-8"),
                file_name="catboost_credit_predictions.csv",
                mime="text/csv",
            )

# =========================================================
# TAB 3: MODEL FEATURE IMPORTANCE
# =========================================================
with tab_insights:
    st.subheader("CatBoost Feature Importance (PredictionValuesChange)")
    if importances is not None:
        imp_df = (
            pd.DataFrame({"Feature": expected_features, "Importance": importances})
            .sort_values("Importance", ascending=False)
            .set_index("Feature")
        )
        st.bar_chart(imp_df)
    else:
        st.info("Feature importance values were not found in the artifact.")
