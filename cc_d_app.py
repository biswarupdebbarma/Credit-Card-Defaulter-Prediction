"""Streamlit interface for exploring and testing a credit-risk classifier."""

import io

import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


st.set_page_config(page_title="Credit Model Explorer", page_icon="📊", layout="wide")
st.title("Credit Model Explorer")
st.caption("Train and review a classification model using your own tabular data.")
st.warning(
	"Model outputs are estimates for review only. They are not credit decisions; "
	"validate performance and fairness, and use qualified human review before any action."
)


def load_csv(upload):
	"""Read an uploaded CSV, with a helpful message for common file errors."""
	try:
		return pd.read_csv(upload)
	except Exception as exc:
		st.error(f"Could not read the CSV: {exc}")
		return None


def build_pipeline(features, model_name):
	numeric_features = features.select_dtypes(include="number").columns.tolist()
	categorical_features = [name for name in features.columns if name not in numeric_features]

	numeric_pipeline = Pipeline(
		[("imputer", SimpleImputer(strategy="median")), ("scale", StandardScaler())]
	)
	categorical_pipeline = Pipeline(
		[
			("imputer", SimpleImputer(strategy="most_frequent")),
			("encode", OneHotEncoder(handle_unknown="ignore")),
		]
	)
	preprocess = ColumnTransformer(
		[
			("numeric", numeric_pipeline, numeric_features),
			("categorical", categorical_pipeline, categorical_features),
		]
	)

	if model_name == "Logistic regression":
		estimator = LogisticRegression(max_iter=1000, class_weight="balanced")
	else:
		estimator = RandomForestClassifier(
			n_estimators=250, class_weight="balanced", random_state=42, n_jobs=-1
		)
	return Pipeline([("preprocess", preprocess), ("classifier", estimator)])


with st.sidebar:
	st.header("1. Training data")
	training_file = st.file_uploader("Upload a labeled CSV", type=["csv"], key="training")

if training_file is None:
	st.info("Upload a CSV with a label column to get started.")
	st.stop()

data = load_csv(training_file)
if data is None or data.empty:
	st.stop()
if len(data.columns) < 2:
	st.error("The CSV needs at least one feature column and one target column.")
	st.stop()

st.subheader("Data preview")
st.write(f"{len(data):,} rows · {len(data.columns):,} columns")
st.dataframe(data.head(10), use_container_width=True)

with st.sidebar:
	st.header("2. Configure model")
	target = st.selectbox("Target / label column", data.columns.tolist())
	model_name = st.selectbox("Classifier", ["Logistic regression", "Random forest"])
	test_size = st.slider("Test set (%)", min_value=10, max_value=40, value=20) / 100

features = data.drop(columns=[target])
valid_rows = data[target].notna()
features = features.loc[valid_rows].copy()
labels = data.loc[valid_rows, target].astype(str)

if features.shape[1] == 0:
	st.error("Select a target while leaving at least one feature column.")
	st.stop()
if labels.nunique() < 2:
	st.error("The selected target must contain at least two classes.")
	st.stop()
if len(labels) < 5:
	st.error("At least five labeled rows are required for a train/test split.")
	st.stop()

st.subheader("Target distribution")
st.bar_chart(labels.value_counts().rename("Rows"))

if st.button("Train and evaluate", type="primary"):
	counts = labels.value_counts()
	stratify = labels if counts.min() >= 2 else None
	try:
		x_train, x_test, y_train, y_test = train_test_split(
			features,
			labels,
			test_size=test_size,
			random_state=42,
			stratify=stratify,
		)
		model = build_pipeline(x_train, model_name)
		model.fit(x_train, y_train)
		predictions = model.predict(x_test)
		st.session_state["credit_model"] = model
		st.session_state["credit_features"] = features.columns.tolist()
		st.session_state["credit_target"] = target
		st.session_state["credit_classes"] = sorted(labels.unique().tolist())

		st.subheader("Held-out test results")
		metric_cols = st.columns(4)
		metric_cols[0].metric("Accuracy", f"{accuracy_score(y_test, predictions):.3f}")
		metric_cols[1].metric(
			"Precision (weighted)",
			f"{precision_score(y_test, predictions, average='weighted', zero_division=0):.3f}",
		)
		metric_cols[2].metric(
			"Recall (weighted)",
			f"{recall_score(y_test, predictions, average='weighted', zero_division=0):.3f}",
		)
		metric_cols[3].metric(
			"F1 (weighted)",
			f"{f1_score(y_test, predictions, average='weighted', zero_division=0):.3f}",
		)
		st.caption("These aggregate metrics do not establish fairness or suitability for deployment.")
	except Exception as exc:
		st.error(f"Model training failed: {exc}")


if "credit_model" in st.session_state:
	st.divider()
	st.subheader("3. Review estimates for new records")
	st.caption(f"Expected input columns are based on the training data (target: {st.session_state['credit_target']}).")
	prediction_file = st.file_uploader("Upload an unlabeled CSV", type=["csv"], key="prediction")
	if prediction_file is not None:
		incoming = load_csv(prediction_file)
		if incoming is not None:
			expected = st.session_state["credit_features"]
			missing = [column for column in expected if column not in incoming.columns]
			if missing:
				st.error("Missing required feature columns: " + ", ".join(map(str, missing)))
			else:
				model = st.session_state["credit_model"]
				prepared = incoming.reindex(columns=expected)
				try:
					result = incoming.copy()
					result["Model estimate"] = model.predict(prepared)
					if hasattr(model, "predict_proba"):
						probabilities = model.predict_proba(prepared)
						result["Estimate confidence"] = probabilities.max(axis=1)
					st.dataframe(result.head(20), use_container_width=True)
					csv_bytes = result.to_csv(index=False).encode("utf-8")
					st.download_button(
						"Download estimates as CSV",
						data=csv_bytes,
						file_name="model_estimates.csv",
						mime="text/csv",
					)
				except Exception as exc:
					st.error(f"Could not generate estimates: {exc}")
