from pathlib import Path
import pickle

import numpy as np
import pandas as pd
import streamlit as st


st.set_page_config(
    page_title="Credit Risk Predictor",
    page_icon="💳",
    layout="wide",
)

st.markdown(
    """
    <style>
    .stApp { background: linear-gradient(135deg, #f5f8ff 0%, #eef4f7 100%); }
    .block-container { max-width: 1200px; padding-top: 2rem; }
    .hero {
        padding: 1.5rem 2rem; border-radius: 18px; color: white;
        background: linear-gradient(110deg, #142d4e, #267c88);
        margin-bottom: 1.2rem;
    }
    div[data-testid="stMetric"] {
        background: white; padding: 1rem; border-radius: 12px;
        border: 1px solid #e4eaf0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_bundle():
    path = Path(__file__).with_name("credit_default_model.pkl")
    with path.open("rb") as file:
        return pickle.load(file)


st.markdown(
    """
    <div class="hero">
      <h1>💳 Credit Risk Predictor</h1>
      <p>Score one customer or upload a CSV to score a batch.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

try:
    bundle = load_bundle()
    model = bundle["model"]
    features = bundle["feature_names"]
    cat_features = set(bundle.get("cat_features", []))
    category_values = bundle.get("category_values", {})
    category_options = bundle.get("category_options", {})
    defaults = bundle.get("feature_defaults", {})
except Exception as exc:
    st.error(f"Could not load the model bundle: {exc}")
    st.stop()

missing_categories = [
    column for column in cat_features
    if column not in category_values and column not in category_options
]
if missing_categories:
    st.error(
        "The model bundle is missing category values for "
        f"{missing_categories}. Update and rerun the notebook's pickle-export cell."
    )
    st.stop()


def choices_for(column):
    mapping = category_options.get(column)
    if mapping:
        return list(mapping.items())
    return [(str(value), value) for value in category_values[column]]


def predict(data):
    ordered = data.loc[:, features]
    labels = np.asarray(model.predict(ordered)).reshape(-1)
    probabilities = model.predict_proba(ordered)

    classes = list(model.classes_)
    default_index = classes.index(1) if 1 in classes else len(classes) - 1
    default_probability = probabilities[:, default_index]

    results = data.copy()
    results["Prediction"] = labels
    results["Defaulter probability (%)"] = (default_probability * 100).round(2)
    return results


single_tab, bulk_tab = st.tabs(["👤 Single customer", "📂 Bulk CSV upload"])

with single_tab:
    st.subheader("Enter customer details")
    st.caption("Complete all model features. Categorical options reflect the training data.")

    inputs = {}
    columns = st.columns(3)

    with st.form("customer_form"):
        for index, feature in enumerate(features):
            with columns[index % 3]:
                default = defaults.get(feature)

                if feature in cat_features:
                    choices = choices_for(feature)
                    labels = [label for label, _ in choices]
                    selected_label = st.selectbox(feature, labels, key=f"single_{feature}")
                    inputs[feature] = dict(choices)[selected_label]
                else:
                    if default is None or pd.isna(default):
                        default = 0
                    if isinstance(default, (int, np.integer)):
                        inputs[feature] = st.number_input(
                            feature, value=int(default), step=1, key=f"single_{feature}"
                        )
                    else:
                        inputs[feature] = st.number_input(
                            feature, value=float(default), step=0.1, key=f"single_{feature}"
                        )

        submitted = st.form_submit_button(
            "Predict defaulter risk", type="primary", use_container_width=True
        )

    if submitted:
        try:
            result = predict(pd.DataFrame([inputs], columns=features))
            prediction = result.loc[0, "Prediction"]
            probability = result.loc[0, "Defaulter probability (%)"]

            metric1, metric2 = st.columns(2)
            metric1.metric("Predicted class", str(prediction))
            metric2.metric("Defaulter probability", f"{probability:.2f}%")
            st.caption("The model target uses 1 for defaulter and 0 for non-defaulter.")
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")

with bulk_tab:
    st.subheader("Score a CSV file")
    st.write("Download the template, fill in one customer per row, then upload it.")

    template = pd.DataFrame(
        [[defaults.get(feature, "") for feature in features]],
        columns=features,
    )
    st.download_button(
        "⬇️ Download sample CSV template",
        template.to_csv(index=False).encode("utf-8"),
        file_name="credit_risk_sample.csv",
        mime="text/csv",
    )

    uploaded = st.file_uploader("Upload customer data (CSV)", type=["csv"])

    if uploaded is not None:
        try:
            data = pd.read_csv(uploaded)
            missing = [feature for feature in features if feature not in data.columns]

            if missing:
                st.error(f"CSV is missing required columns: {', '.join(missing)}")
            elif data.empty:
                st.warning("The uploaded CSV has no customer rows.")
            elif data[features].isna().any().any():
                st.error("Required feature columns contain blank values. Fill them and upload again.")
            else:
                results = predict(data)
                st.success(f"Scored {len(results):,} customer row(s).")
                st.dataframe(results, use_container_width=True)

                st.download_button(
                    "⬇️ Download predictions",
                    results.to_csv(index=False).encode("utf-8"),
                    file_name="credit_risk_predictions.csv",
                    mime="text/csv",
                )
        except Exception as exc:
            st.error(f"Could not process the CSV: {exc}")

st.caption(
    "Predictions are estimates from the trained model and should not be used as the sole "
    "basis for credit decisions."
)