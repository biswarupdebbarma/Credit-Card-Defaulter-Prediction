"""Streamlit dashboard for single and bulk credit-default predictions.

Provide a trained scikit-learn-compatible model as ``model.joblib`` beside
this app, or set ``CREDIT_MODEL_PATH`` to its location.
"""

import os
import pickle
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st


st.set_page_config(page_title="CreditWise | Default Risk", page_icon="💳", layout="wide")

DEFAULT_FEATURES = [
	"LIMIT_BAL", "SEX", "EDUCATION", "MARRIAGE", "AGE",
	"PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6",
	"BILL_AMT1", "BILL_AMT2", "BILL_AMT3", "BILL_AMT4", "BILL_AMT5", "BILL_AMT6",
	"PAY_AMT1", "PAY_AMT2", "PAY_AMT3", "PAY_AMT4", "PAY_AMT5", "PAY_AMT6",
]

st.markdown(
	"""
	<style>
	.stApp { background: linear-gradient(135deg,#f5f8fc,#edf3fa); }
	[data-testid="stSidebar"] { background:#10243a; }
	[data-testid="stSidebar"] * { color:#eef5ff; }
	.hero { padding:1.5rem 1.8rem; border-radius:20px; color:white;
	  background:linear-gradient(115deg,#10243a,#176b87); margin-bottom:1.2rem; }
	.hero h1 { margin:0 0 .35rem; font-size:2rem; }
	.hero p { margin:0; opacity:.88; }
	div[data-testid="stMetric"] { background:white; padding:1rem;
	  border:1px solid #e3eaf2; border-radius:14px; }
	</style>
	""",
	unsafe_allow_html=True,
)


@st.cache_resource
def load_model(model_path):
    path = Path(model_path).expanduser()

    if not path.is_absolute():
        path = Path(__file__).resolve().parent / path

    if not path.is_file():
        return None, f"Model file not found: {path}"

    try:
        try:
            return joblib.load(path), None
        except Exception:
            with path.open("rb") as model_file:
                return pickle.load(model_file), None
    except Exception as exc:
        return None, f"Could not load model ({type(exc).__name__}): {exc}"

def get_features(model):
	names = getattr(model, "feature_names_in_", None)
	if names is not None:
		return [str(name) for name in names]
	count = int(getattr(model, "n_features_in_", len(DEFAULT_FEATURES)))
	if count == len(DEFAULT_FEATURES):
		return DEFAULT_FEATURES.copy()
	return [f"feature_{i + 1}" for i in range(count)]


def default_value(name):
	upper = name.upper()
	if "AGE" in upper:
		return 35.0
	if "LIMIT" in upper:
		return 50000.0
	if upper in {"SEX", "EDUCATION", "MARRIAGE"}:
		return 1.0
	return 0.0


def positive_class_index(model):
	classes = list(getattr(model, "classes_", []))
	for index, label in enumerate(classes):
		if str(label).strip().lower() in {"1", "true", "yes", "default", "bad"}:
			return index
	return len(classes) - 1 if classes else 1


model_path = os.environ.get(
    "CREDIT_MODEL_PATH",
    "credit_default_model.pkl",
)
model, model_error = load_model(model_path)
features = get_features(model) if model is not None else DEFAULT_FEATURES

with st.sidebar:
	st.markdown("## 💳 CreditWise")
	st.caption("Customer default-risk assessment")
	st.markdown("---")
	st.markdown("**Model status**")
	if model is not None:
		st.success(f"Ready · {Path(model_path).name}")
	else:
		st.warning("Model not loaded")
		st.caption(model_error)
	st.markdown("---")
	st.caption("Predictions support decision-making and should not be the sole basis for a credit decision.")

st.markdown(
	'<div class="hero"><h1>Credit default risk</h1>'
	'<p>Estimate customer risk individually or score an entire portfolio from a CSV.</p></div>',
	unsafe_allow_html=True,
)

single_tab, bulk_tab, guide_tab = st.tabs(["✦ Single customer", "⇧ Bulk CSV scoring", "ⓘ How to use"])

with single_tab:
	st.subheader("Customer profile")
	st.caption("Enter numeric values for the features expected by your trained model.")
	if model is None:
		st.info("Add a trained model file to enable predictions. The expected path is shown in the sidebar; alternatively set `CREDIT_MODEL_PATH`.")

	values = {}
	input_columns = st.columns(3)
	for index, feature in enumerate(features):
		with input_columns[index % 3]:
			values[feature] = st.number_input(
				feature.replace("_", " ").title(),
				value=float(default_value(feature)),
				key=f"single_{feature}",
			)

	if st.button("Assess default risk", type="primary", disabled=model is None, use_container_width=True):
		try:
			row = pd.DataFrame([[values[name] for name in features]], columns=features)
			prediction = model.predict(row)[0]
			labels = list(getattr(model, "classes_", []))
			index = positive_class_index(model)
			if labels and len(labels) > 1:
				is_default = prediction == labels[index]
			else:
				is_default = str(prediction).strip().lower() in {"1", "true", "yes", "default", "bad"}

			st.markdown("### Assessment")
			result_col, probability_col = st.columns(2)
			result_col.metric("Predicted outcome", "Higher risk · Default" if is_default else "Lower risk · No default")
			if hasattr(model, "predict_proba"):
				probabilities = model.predict_proba(row)
				if probabilities.shape[1] > index:
					risk = float(probabilities[0, index])
					probability_col.metric("Estimated default probability", f"{risk:.1%}")
					st.progress(min(max(risk, 0.0), 1.0))
			else:
				probability_col.metric("Model output", str(prediction))
		except Exception as exc:
			st.error(f"Prediction failed. Check that the input fields match the model: {exc}")

with bulk_tab:
	st.subheader("Score a customer portfolio")
	st.write("Upload a CSV with one customer per row and a column for every model feature. Extra columns are preserved in results.")
	sample = pd.DataFrame([{name: default_value(name) for name in features}])
	st.download_button(
		"Download sample CSV",
		data=sample.to_csv(index=False).encode("utf-8"),
		file_name="credit_prediction_sample.csv",
		mime="text/csv",
	)
	uploaded = st.file_uploader("Choose a customer CSV", type=["csv"])
	if uploaded is not None:
		try:
			data = pd.read_csv(uploaded)
			missing = [name for name in features if name not in data.columns]
			if missing:
				st.error("Missing required model columns: " + ", ".join(missing))
			elif data.empty:
				st.warning("The uploaded CSV has no customer rows.")
			else:
				st.caption(f"{len(data):,} customer row(s) · {len(features)} required feature(s)")
				st.dataframe(data.head(8), use_container_width=True)
				if st.button("Run bulk predictions", type="primary", disabled=model is None):
					try:
						inputs = data.loc[:, features].copy()
						for column in features:
							inputs[column] = pd.to_numeric(inputs[column], errors="raise")
						predictions = model.predict(inputs)
						results = data.copy()
						results["prediction"] = predictions
						if hasattr(model, "predict_proba"):
							probabilities = model.predict_proba(inputs)
							index = positive_class_index(model)
							if probabilities.shape[1] > index:
								risk = probabilities[:, index]
								results["default_probability"] = risk
								results["risk_level"] = np.where(risk >= 0.5, "Higher risk", "Lower risk")
						st.success("Scoring complete.")
						st.dataframe(results, use_container_width=True)
						st.download_button(
							"Download predictions CSV",
							data=results.to_csv(index=False).encode("utf-8"),
							file_name="credit_predictions.csv",
							mime="text/csv",
						)
					except Exception as exc:
						st.error(f"Bulk prediction failed. Check column types and model compatibility: {exc}")
		except Exception as exc:
			st.error(f"Could not read the CSV: {exc}")

with guide_tab:
	st.subheader("Getting started")
	st.markdown(
		"""
		1. Save a trained scikit-learn-compatible classifier as `model.joblib` beside this app, or set `CREDIT_MODEL_PATH`.
		2. Run the app with `streamlit run cc_d_app.py`.
		3. Use **Single customer** to enter feature values, or download the sample CSV and populate it for bulk scoring.

		The model should accept a pandas DataFrame. If it has `feature_names_in_`, those names determine the input fields and order. Probability estimates appear when the model supports `predict_proba`.
		"""
	)
