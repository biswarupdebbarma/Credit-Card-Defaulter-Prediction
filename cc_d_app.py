"""Streamlit interface for individual and batch credit-risk predictions.

Run with: streamlit run cc_d_app.py
Place a trusted .joblib/.pkl model file alongside this script (or select one in
the sidebar). The model should accept a pandas DataFrame at predict time.
"""

import __main__
from pathlib import Path
import pickle

import joblib
import pandas as pd
import streamlit as st

from features import RAW_FEATURES, TaiwanCreditFeatureEngineer


setattr(__main__, "TaiwanCreditFeatureEngineer", TaiwanCreditFeatureEngineer)

APP_DIR = Path(__file__).resolve().parent
MODEL_EXTENSIONS = {".joblib", ".pkl", ".pickle"}


@st.cache_resource(show_spinner="Loading model...")
def load_model(path, modified_time):
	"""Load a local model. Only load model files from trusted sources."""
	del modified_time  # Included in the cache key so replacing a model reloads it.
	model_path = Path(path)
	if model_path.suffix.lower() == ".joblib":
		artifact = joblib.load(model_path)
	else:
		with model_path.open("rb") as model_file:
			artifact = pickle.load(model_file)
	if isinstance(artifact, dict) and "pipeline" in artifact:
		return artifact["pipeline"]
	return artifact


def feature_columns(model):
	steps = getattr(model, "steps", [])
	if steps and isinstance(steps[0][1], TaiwanCreditFeatureEngineer):
		return list(RAW_FEATURES)
	names = getattr(model, "feature_names_in_", None)
	if names is not None:
		return [str(name) for name in names]
	# Also support a Pipeline whose final estimator retains the input columns.
	for step in reversed(getattr(model, "steps", [])):
		names = getattr(step[1], "feature_names_in_", None)
		if names is not None:
			return [str(name) for name in names]
	return []


def prediction_frame(model, frame, columns):
	if columns:
		missing = [column for column in columns if column not in frame.columns]
		if missing:
			raise ValueError("Missing required model feature(s): " + ", ".join(missing))
		frame = frame.loc[:, columns]
	return model.predict(frame)


def positive_class_probability(model, frame):
	if not hasattr(model, "predict_proba"):
		return None
	probabilities = model.predict_proba(frame)
	if probabilities.ndim != 2 or probabilities.shape[1] == 0:
		return None
	classes = list(getattr(model, "classes_", []))
	# Prefer the conventional positive/approved-risk class when identifiable;
	# otherwise show the probability of the final class.
	positive_index = len(classes) - 1 if classes else probabilities.shape[1] - 1
	for candidate in (1, "1", "Yes", "yes", "Bad", "bad", "Default", "default"):
		if candidate in classes:
			positive_index = classes.index(candidate)
			break
	return probabilities[:, positive_index]


st.set_page_config(page_title="Credit Customer Prediction", page_icon="💳", layout="wide")
st.title("Credit Customer Prediction")
st.write("Predict a single customer or score a CSV file with the trained model.")

model_files = sorted(
	[path for path in APP_DIR.iterdir() if path.is_file() and path.suffix.lower() in MODEL_EXTENSIONS],
	key=lambda path: path.name.lower(),
)
with st.sidebar:
	st.header("Model")
	if not model_files:
		st.warning("No .joblib or .pkl model was found beside this app.")
		st.caption("Add your trained model file to this folder, then refresh the app.")
		st.stop()
	selected_model = st.selectbox("Choose a model", model_files, format_func=lambda path: path.name)

try:
	model = load_model(str(selected_model), selected_model.stat().st_mtime)
except Exception as exc:
	st.error(f"Could not load the selected model: {exc}")
	st.stop()

columns = feature_columns(model)
if not columns:
	st.warning(
		"The model does not expose its training feature names. Upload a CSV whose columns "
		"match the model's expected inputs; individual prediction requires a model trained "
		"with named DataFrame columns."
	)

individual_tab, batch_tab = st.tabs(["Individual customer", "Upload CSV"])

with individual_tab:
	st.subheader("Enter customer details")
	if columns:
		type_source = st.file_uploader(
			"Optional example data (used to infer field types)",
			type=["csv"],
			key="individual_schema_csv",
			help="Upload a representative CSV with the model's input columns. No rows are scored.",
		)
		example = None
		if type_source is not None:
			try:
				example = pd.read_csv(type_source)
			except Exception as exc:
				st.error(f"Could not read example CSV: {exc}")

		values = {}
		with st.form("individual_prediction_form"):
			for column in columns:
				series = example[column] if example is not None and column in example.columns else None
				if series is not None and (pd.api.types.is_object_dtype(series) or pd.api.types.is_categorical_dtype(series) or pd.api.types.is_bool_dtype(series)):
					choices = [value for value in series.dropna().unique().tolist()]
					if choices:
						values[column] = st.selectbox(column, choices)
					else:
						values[column] = st.text_input(column)
				elif series is not None or not column:
					numeric_values = pd.to_numeric(series, errors="coerce").dropna() if series is not None else pd.Series(dtype=float)
					default = float(numeric_values.median()) if not numeric_values.empty else 0.0
					values[column] = st.number_input(column, value=default)
				else:
					# Most scikit-learn models expect numeric inputs. A sample CSV
					# can be provided above to identify categorical fields.
					values[column] = st.number_input(column, value=0.0)
			submitted = st.form_submit_button("Predict customer")

		if submitted:
			try:
				row = pd.DataFrame([values], columns=columns)
				result = prediction_frame(model, row, columns)
				st.success(f"Predicted class: **{result[0]}**")
				probability = positive_class_probability(model, row)
				if probability is not None:
					st.metric("Probability for the positive/last class", f"{probability[0]:.1%}")
			except Exception as exc:
				st.error(f"Prediction failed: {exc}")

with batch_tab:
	st.subheader("Score customers from a CSV file")
	st.write("Upload a CSV with one customer per row and the same input columns used to train the model.")
	if columns:
		sample = pd.DataFrame([{column: "" for column in columns}])
		st.download_button(
			"Download sample CSV format",
			data=sample.to_csv(index=False).encode("utf-8"),
			file_name="customer_upload_template.csv",
			mime="text/csv",
		)
		st.caption("The template contains the required column names. Replace blank values with customer data.")

	uploaded_file = st.file_uploader("Choose customer CSV", type=["csv"], key="batch_csv")
	if uploaded_file is not None:
		try:
			customers = pd.read_csv(uploaded_file)
			if customers.empty:
				st.error("The uploaded CSV has no customer rows.")
			else:
				scored = customers.copy()
				predictions = prediction_frame(model, customers, columns)
				scored["prediction"] = predictions
				probabilities = positive_class_probability(model, customers.loc[:, columns] if columns else customers)
				if probabilities is not None:
					scored["positive_class_probability"] = probabilities
				st.success(f"Scored {len(scored):,} customer(s).")
				st.dataframe(scored.head(100), use_container_width=True)
				st.download_button(
					"Download predictions CSV",
					data=scored.to_csv(index=False).encode("utf-8"),
					file_name="customer_predictions.csv",
					mime="text/csv",
				)
		except Exception as exc:
			st.error(f"Could not score this CSV: {exc}")
