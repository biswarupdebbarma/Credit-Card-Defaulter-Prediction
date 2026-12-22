from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


st.set_page_config(
    page_title="Credit Risk | Default Prediction",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded",
)

MODEL_DIR = Path(__file__).parent
MODEL_EXTENSIONS = {".joblib", ".pkl", ".pickle"}
CATEGORICAL_HINTS = (
    "status", "history", "purpose", "type", "category", "housing",
    "property", "job", "telephone", "worker", "gender", "education",
)


def find_models():
    return sorted(
        path for path in MODEL_DIR.rglob("*")
        if path.is_file()
        and path.suffix.lower() in MODEL_EXTENSIONS
        and not any(part.startswith(".") for part in path.parts)
    )


@st.cache_resource(show_spinner="Loading prediction model...")
def load_model(model_path, modified_time):
    # Load only model files you trust.
    return joblib.load(model_path)


def get_feature_names(model):
    names = getattr(model, "feature_names_in_", None)
    if names is not None:
        return list(names)

    # Support pipelines where the final estimator exposes feature names.
    for step in reversed(getattr(model, "steps", [])):
        names = getattr(step[1], "feature_names_in_", None)
        if names is not None:
            return list(names)

    return []


def get_classes(model):
    classes = getattr(model, "classes_", None)
    if classes is None:
        for step in reversed(getattr(model, "steps", [])):
            classes = getattr(step[1], "classes_", None)
            if classes is not None:
                break
    return list(classes) if classes is not None else []


def likely_categorical(feature_name):
    name = str(feature_name).lower()
    return any(hint in name for hint in CATEGORICAL_HINTS)


def likely_default_class(value):
    text = str(value).strip().lower()
    return text in {"1", "yes", "true", "default", "defaulter", "bad"} or any(
        term in text for term in ("default", "defaulter", "bad debt")
    )


def predict_default_probability(model, data, positive_class, classes):
    if not hasattr(model, "predict_proba") or not classes:
        return None

    probabilities = model.predict_proba(data)
    positive_index = classes.index(positive_class)
    return probabilities[:, positive_index]


# Styling
st.markdown(
    """
    <style>
    .stApp {
        background: linear-gradient(135deg, #f5f8ff 0%, #f8fafc 55%, #eef5ff 100%);
    }
    .block-container { padding-top: 2rem; padding-bottom: 3rem; }
    .hero {
        padding: 1.7rem 2rem;
        border-radius: 20px;
        color: white;
        background: linear-gradient(115deg, #102a43, #176b87);
        margin-bottom: 1.5rem;
    }
    .hero h1 { margin: 0; font-size: 2.2rem; }
    .hero p { margin: .55rem 0 0; color: #d9edf5; }
    [data-testid="stMetric"] {
        background: white; padding: 1rem; border-radius: 14px;
        border: 1px solid #e6edf5;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="hero">
        <h1>💳 Credit Default Assessment</h1>
        <p>Evaluate an application or score a portfolio using your trained model.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("⚙️ Model settings")
    model_files = find_models()

    if model_files:
        selected_model = st.selectbox(
            "Select a model",
            model_files,
            format_func=lambda path: str(path.relative_to(MODEL_DIR)),
        )
    else:
        selected_model = None
        st.warning("No model file found.")

    st.caption(
        "Place a trusted `.joblib`, `.pkl`, or `.pickle` model file in this "
        "project folder or a subfolder such as `models/`."
    )

    threshold = st.slider(
        "Default-risk threshold",
        min_value=0.05,
        max_value=0.95,
        value=0.50,
        step=0.05,
        help="Applicants at or above this default probability are flagged as higher risk.",
    )

if selected_model is None:
    st.info(
        "Add your trained model file to the project folder, then refresh the app. "
        "The model should expose `predict()` and, ideally, `predict_proba()`."
    )
    st.stop()

try:
    model = load_model(str(selected_model), selected_model.stat().st_mtime)
except Exception as exc:
    st.error(f"Could not load the model: {exc}")
    st.stop()

feature_names = get_feature_names(model)
classes = get_classes(model)

if not classes:
    st.warning(
        "The model does not expose class labels. Predictions can still be shown, "
        "but default probabilities and risk flags may not be available."
    )

positive_class = None
if classes:
    suggested = next((value for value in classes if likely_default_class(value)), classes[-1])
    positive_class = st.selectbox(
        "Which class represents a defaulter?",
        options=classes,
        index=classes.index(suggested),
        format_func=str,
    )

tab_single, tab_batch = st.tabs(["🔎 Single application", "📁 Batch scoring"])

with tab_single:
    st.subheader("Assess an applicant")
    st.write("Enter the applicant’s values using the same format as the model’s training data.")

    if not feature_names:
        st.info(
            "This model does not expose input feature names, so the single-applicant "
            "form cannot be generated. Use the batch scoring tab with a CSV instead."
        )
    else:
        with st.form("applicant_form"):
            columns = st.columns(2)
            values = {}

            for index, feature in enumerate(feature_names):
                with columns[index % 2]:
                    if likely_categorical(feature):
                        values[feature] = st.text_input(
                            str(feature), placeholder="Enter category"
                        )
                    else:
                        values[feature] = st.number_input(
                            str(feature),
                            value=0.0,
                            format="%.4f",
                        )

            submitted = st.form_submit_button(
                "Assess default risk",
                type="primary",
                use_container_width=True,
            )

        if submitted:
            applicant = pd.DataFrame([values], columns=feature_names)

            try:
                prediction = model.predict(applicant)[0]
                probability = (
                    predict_default_probability(
                        model, applicant, positive_class, classes
                    )
                    if positive_class is not None
                    else None
                )

                if probability is not None:
                    default_probability = float(probability[0])
                    risk = default_probability >= threshold

                    metric_col, decision_col = st.columns(2)
                    metric_col.metric(
                        "Estimated default probability",
                        f"{default_probability:.1%}",
                    )

                    if risk:
                        decision_col.error("Higher-risk result — review this application.")
                    else:
                        decision_col.success("Lower-risk result at the selected threshold.")

                    st.progress(min(max(default_probability, 0.0), 1.0))
                    st.caption(
                        f"Model prediction: **{prediction}** · "
                        f"Risk threshold: **{threshold:.0%}**"
                    )
                else:
                    st.metric("Model prediction", str(prediction))
                    st.info("This model does not provide class probabilities.")
            except Exception as exc:
                st.error(
                    "Prediction failed. Check that the input values and categories "
                    f"match the model’s training data. Details: {exc}"
                )

with tab_batch:
    st.subheader("Score a portfolio")
    st.write("Upload a CSV containing the model’s input columns.")

    uploaded_file = st.file_uploader("Choose a CSV file", type=["csv"])

    if uploaded_file is not None:
        try:
            input_data = pd.read_csv(uploaded_file)

            if feature_names:
                missing = [name for name in feature_names if name not in input_data.columns]
                if missing:
                    st.error(f"CSV is missing required columns: {', '.join(map(str, missing))}")
                    st.stop()
                input_data = input_data[feature_names]

            st.caption(f"Rows to score: {len(input_data):,}")
            st.dataframe(input_data.head(10), use_container_width=True)

            if st.button("Score CSV", type="primary"):
                predictions = model.predict(input_data)
                results = pd.read_csv(uploaded_file)
                results["model_prediction"] = predictions

                probabilities = (
                    predict_default_probability(
                        model, input_data, positive_class, classes
                    )
                    if positive_class is not None
                    else None
                )

                if probabilities is not None:
                    results["default_probability"] = probabilities
                    results["higher_risk"] = probabilities >= threshold

                st.success(f"Scored {len(results):,} applications.")
                st.dataframe(results.head(20), use_container_width=True)

                csv_data = results.to_csv(index=False).encode("utf-8")
                st.download_button(
                    "Download scored results",
                    data=csv_data,
                    file_name="credit_default_predictions.csv",
                    mime="text/csv",
                )
        except Exception as exc:
            st.error(f"Could not process this CSV: {exc}")