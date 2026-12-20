"""Credit decision dashboard with individual and CSV batch predictions."""

from pathlib import Path
import pickle

import joblib
import numpy as np
import pandas as pd
import streamlit as st


st.set_page_config(
	page_title="CreditWise | Credit Risk Studio",
	page_icon="💳",
	layout="wide",
	initial_sidebar_state="expanded",
)

st.markdown(
	"""
	<style>
	.stApp { background: linear-gradient(135deg, #f6f8fc, #edf3fb); }
	[data-testid="stSidebar"] { background: #14213d; }
	[data-testid="stSidebar"] * { color: #eef4ff !important; }
	.hero { padding: 1.8rem 2rem; border-radius: 20px; color: white;
	  background: linear-gradient(110deg, #14254a, #2458a6 65%, #4989db);
	  box-shadow: 0 12px 30px #1b3d7025; margin-bottom: 1.2rem; }
	.hero h1 { margin: 0; font-size: 2rem; }
	.hero p { margin: .45rem 0 0; color: #dce9ff; }
	div.stButton > button { border-radius: 10px; font-weight: 650; }
	</style>
	<div class="hero"><h1>💳 CreditWise</h1>
	<p>Credit risk insights, made simple. Evaluate an applicant or score a portfolio.</p></div>
	""",
	unsafe_allow_html=True,
)


def find_models():
	"""List serialized model files stored beside the app or in its models folder."""
	folder = Path(__file__).resolve().parent
	model_folders = [folder, folder / "models"]
	files = [
		path
		for model_folder in model_folders
		for suffix in ("*.joblib", "*.pkl", "*.pickle")
		for path in model_folder.glob(suffix)
	]
	return sorted(set(files), key=lambda path: path.name.lower())


@st.cache_resource(show_spinner=False)
def load_model(model_path):
	"""Load a trusted model artifact selected by the application owner."""
	path = Path(model_path)
	if path.suffix.lower() == ".joblib":
		return joblib.load(path)
	with path.open("rb") as file:
		return pickle.load(file)


def get_features(model):
	"""Return named features, or generated names for models without a feature schema."""
	if model is None:
		return None
	names = getattr(model, "feature_names_in_", None)
	if names is not None:
		return [str(name) for name in names]

	feature_count = getattr(model, "n_features_in_", None)
	if feature_count is not None:
		return [f"Feature_{index + 1}" for index in range(int(feature_count))]
	return None


def good_probability(model, frame):
	"""Return probability for the recognized good/approved class when available."""
	if not hasattr(model, "predict_proba"):
		return None
	probabilities = np.asarray(model.predict_proba(frame))
	classes = list(getattr(model, "classes_", range(probabilities.shape[1])))
	if probabilities.ndim != 2 or probabilities.shape[1] == 0:
		return None
	positive_index = next(
		(i for i, label in enumerate(classes)
		 if str(label).strip().lower() in {"1", "good", "approved", "yes", "true"}),
		probabilities.shape[1] - 1,
	)
	return probabilities[:, positive_index] * 100


def predict_frame(model, source):
	expected = get_features(model)
	inputs = source.copy()
	if expected:
		missing = [name for name in expected if name not in inputs.columns]
		if missing:
			raise ValueError("Missing required model feature(s): " + ", ".join(missing))
		inputs = inputs.loc[:, expected]
	predictions = model.predict(inputs)
	output = source.copy()
	output["Prediction"] = predictions
	probabilities = good_probability(model, inputs)
	if probabilities is not None:
		output["Good-credit probability (%)"] = np.round(probabilities, 2)
	return output, probabilities


st.sidebar.markdown("### ⚙️ Model setup")
model_files = find_models()
model = None
if model_files:
	selected_file = model_files[0]
	st.sidebar.caption(f"Auto-selected model · {selected_file.name}")
	try:
		model = load_model(str(selected_file))
		st.sidebar.success(f"Ready · {selected_file.name}")
	except Exception as error:
		st.sidebar.error(f"Could not load model: {error}")
else:
	st.sidebar.warning("No model artifact found beside this app or in its models folder.")
	st.sidebar.caption(
		"Include a trusted .joblib, .pkl, or .pickle model file beside this app "
		"or in its models folder."
	)
st.sidebar.markdown("---")
st.sidebar.caption("The model and input data must use the same feature schema.")

if model is None:
	st.info("Add or select a trained model artifact to enable predictions.")

single_tab, batch_tab, about_tab = st.tabs(
	["✨ Single applicant", "📂 Batch CSV scoring", "ℹ️ About"]
)

with single_tab:
	st.subheader("Applicant assessment")
	st.write("Enter the model's input features to get an instant prediction.")
	feature_names = get_features(model) if model is not None else None
	if model is None:
		st.info("Load a trained model from the sidebar to assess an applicant.")
	elif not feature_names:
		st.warning("This model does not expose feature names. Use CSV scoring to provide its inputs.")
	else:
		with st.form("single_prediction"):
			st.markdown("#### Applicant details")
			fields = st.columns(2)
			values = {}
			for index, name in enumerate(feature_names):
				with fields[index % 2]:
					values[name] = st.number_input(
						name.replace("_", " ").title(), value=0.0,
						format="%.4f", key=f"feature_{index}",
					)
			submit = st.form_submit_button(
				"Assess applicant", type="primary", use_container_width=True
			)
		if submit:
			try:
				applicant = pd.DataFrame([values], columns=feature_names)
				decision = model.predict(applicant)[0]
				probability = good_probability(model, applicant)
				st.markdown("#### Assessment result")
				metrics = st.columns(2)
				metrics[0].metric("Model decision", str(decision))
				if probability is not None:
					metrics[1].metric("Good-credit probability", f"{probability[0]:.1f}%")
					st.progress(float(np.clip(probability[0] / 100, 0, 1)))
				st.caption("Use this output as decision support, alongside appropriate human review.")
			except Exception as error:
				st.error(f"Prediction failed: {error}")

with batch_tab:
	st.subheader("Score a portfolio")
	st.write("Upload a CSV with one applicant per row. Original columns are preserved in the results.")
	uploaded_file = st.file_uploader("Choose applicant data (.csv)", type=["csv"])
	if uploaded_file is not None:
		try:
			applicants = pd.read_csv(uploaded_file)
			if applicants.empty:
				st.warning("The uploaded CSV contains no rows.")
			else:
				st.markdown(f"**{len(applicants):,} applicants** · **{len(applicants.columns):,} columns**")
				with st.expander("Preview uploaded data", expanded=True):
					st.dataframe(applicants.head(8), use_container_width=True)
				if model is None:
					st.info("Load a trained model from the sidebar to score this file.")
				else:
					expected = get_features(model)
					missing = [name for name in expected or [] if name not in applicants.columns]
					if missing:
						st.error("CSV is missing required columns: " + ", ".join(missing))
					elif st.button("Score all applicants", type="primary", use_container_width=True):
						try:
							with st.spinner("Scoring applicants…"):
								results, _ = predict_frame(model, applicants)
							is_good = results["Prediction"].astype(str).str.strip().str.lower().isin(
								["1", "good", "approved", "yes", "true"]
							)
							summary = st.columns(3)
							summary[0].metric("Applicants scored", f"{len(results):,}")
							summary[1].metric("Good-credit predictions", f"{int(is_good.sum()):,}")
							summary[2].metric("Other predictions", f"{int((~is_good).sum()):,}")
							st.dataframe(results, use_container_width=True, height=380)
							st.download_button(
								"⬇️ Download scored results",
								results.to_csv(index=False).encode("utf-8"),
								file_name="credit_predictions.csv",
								mime="text/csv",
								use_container_width=True,
							)
						except Exception as error:
							st.error(f"Scoring failed: {error}")
		except Exception as error:
			st.error(f"Could not read the CSV: {error}")

with about_tab:
	st.subheader("Designed for clear, careful review")
	columns = st.columns(3)
	columns[0].markdown("**🔎 Individual assessment**\n\nReview a single applicant using the model's named features.")
	columns[1].markdown("**⚡ Portfolio-ready**\n\nScore CSV files and download the predictions for further review.")
	columns[2].markdown("**🛡️ Human oversight**\n\nPredictions support analysis and do not replace fair-lending checks or a complete credit decision.")
	st.caption("Expected model files: .joblib, .pkl, or .pickle beside this app or in its models folder.")
