from pathlib import Path

import pandas as pd
import streamlit as st

try:
    import joblib
except ImportError:
    joblib = None


APP_TITLE = "Heart Disease Prediction Demo"
MODEL_FILENAME = "heart_disease_model.pkl"
MODEL_PATH = Path(__file__).resolve().parent / MODEL_FILENAME


st.set_page_config(
    page_title=APP_TITLE,
    page_icon="❤️",
    layout="centered",
)

# Keep the styling compact while preserving the navy-and-gold project theme.
st.markdown(
    """
    <style>
        :root {
            --navy-dark: #071528;
            --navy: #12314C;
            --blue: #2B5D7A;
            --gold: #D2B34C;
            --cream: #F4F0E2;
            --muted: #B9C7D2;
        }

        .stApp {
            color: var(--cream);
            background:
                radial-gradient(circle at 85% 5%, rgba(43, 93, 122, 0.35), transparent 28rem),
                linear-gradient(145deg, var(--navy-dark), #0B2238 55%, var(--navy));
        }

        [data-testid="stHeader"] {
            background: transparent;
        }

        .block-container {
            max-width: 1000px;
            padding-top: 2.2rem;
            padding-bottom: 3.5rem;
        }

        .project-header {
            padding: 1.8rem 2rem;
            margin-bottom: 1rem;
            border: 1px solid rgba(210, 179, 76, 0.5);
            border-radius: 20px;
            background: linear-gradient(120deg, rgba(18, 49, 76, 0.98), rgba(43, 93, 122, 0.88));
            box-shadow: 0 18px 45px rgba(0, 0, 0, 0.24);
        }

        .project-label {
            color: var(--gold);
            font-size: 0.76rem;
            font-weight: 800;
            letter-spacing: 0.13em;
        }

        .project-header h1 {
            margin: 0.75rem 0 0.6rem;
            color: var(--cream);
            font-size: clamp(2rem, 5vw, 3rem);
            line-height: 1.1;
        }

        .project-header p {
            max-width: 720px;
            margin: 0;
            color: #D7E0E6;
            line-height: 1.6;
        }

        .project-details {
            display: flex;
            flex-wrap: wrap;
            gap: 0.55rem;
            margin-top: 1.15rem;
        }

        .detail-chip {
            padding: 0.4rem 0.7rem;
            border: 1px solid rgba(244, 240, 226, 0.18);
            border-radius: 999px;
            background: rgba(7, 21, 40, 0.4);
            color: #D7E0E6;
            font-size: 0.78rem;
        }

        .notice {
            padding: 0.9rem 1rem;
            margin-bottom: 1rem;
            border-left: 3px solid var(--gold);
            border-radius: 0 12px 12px 0;
            background: rgba(18, 49, 76, 0.72);
            color: #D7E0E6;
            font-size: 0.88rem;
            line-height: 1.55;
        }

        .notice strong,
        .section-title {
            color: var(--cream);
        }

        .section-title {
            margin: 0.25rem 0 0.15rem;
            font-size: 1.05rem;
            font-weight: 750;
        }

        .section-number {
            display: inline-grid;
            place-items: center;
            width: 1.75rem;
            height: 1.75rem;
            margin-right: 0.45rem;
            border-radius: 50%;
            background: var(--gold);
            color: var(--navy-dark);
            font-size: 0.82rem;
            font-weight: 900;
        }

        .section-copy {
            margin: 0 0 0.8rem 2.25rem;
            color: var(--muted);
            font-size: 0.82rem;
        }

        .section-divider {
            height: 1px;
            margin: 1.1rem 0;
            background: linear-gradient(90deg, rgba(210, 179, 76, 0.5), transparent);
        }

        div[data-testid="stForm"] {
            padding: 1.4rem 1.5rem 1.2rem;
            border: 1px solid rgba(210, 179, 76, 0.35);
            border-radius: 18px;
            background: rgba(7, 21, 40, 0.66);
            box-shadow: 0 18px 45px rgba(0, 0, 0, 0.2);
        }

        div[data-testid="stForm"] label,
        div[data-testid="stForm"] [data-testid="stMarkdownContainer"] p {
            color: var(--cream);
            font-weight: 600;
        }

        div[data-baseweb="input"] > div,
        div[data-baseweb="select"] > div {
            min-height: 2.8rem;
            border-color: rgba(185, 199, 210, 0.34);
            border-radius: 10px;
            background: rgba(18, 49, 76, 0.88);
        }

        div[data-baseweb="input"] > div:focus-within,
        div[data-baseweb="select"] > div:focus-within {
            border-color: var(--gold);
            box-shadow: 0 0 0 3px rgba(210, 179, 76, 0.14);
        }

        div[data-baseweb="input"] input,
        div[data-baseweb="select"] * {
            color: var(--cream);
        }

        div[data-baseweb="select"] svg {
            fill: var(--gold);
        }

        ul[role="listbox"] {
            border: 1px solid rgba(210, 179, 76, 0.35);
            background: var(--navy);
        }

        li[role="option"] {
            color: var(--cream);
        }

        li[role="option"]:hover {
            background: var(--blue);
        }

        div[data-testid="stFormSubmitButton"] button {
            min-height: 3rem;
            margin-top: 0.5rem;
            border: 1px solid var(--gold);
            border-radius: 10px;
            background: linear-gradient(135deg, var(--gold), #E1C765);
            color: var(--navy-dark);
            font-weight: 800;
            box-shadow: 0 10px 22px rgba(210, 179, 76, 0.2);
        }

        div[data-testid="stFormSubmitButton"] button:hover {
            border-color: #ECD476;
            color: var(--navy-dark);
            filter: brightness(1.04);
        }

        [data-testid="stAlert"],
        [data-testid="stMetric"] {
            border: 1px solid rgba(210, 179, 76, 0.3);
            border-radius: 12px;
            background: rgba(18, 49, 76, 0.86);
            color: var(--cream);
        }

        [data-testid="stMetric"] {
            padding: 0.8rem 1rem;
        }

        [data-testid="stMetricValue"] {
            color: var(--gold);
        }

        [data-testid="stCaptionContainer"] {
            color: var(--muted);
        }

        @media (max-width: 640px) {
            .block-container {
                padding-top: 1.2rem;
            }

            .project-header {
                padding: 1.4rem 1.2rem;
                border-radius: 16px;
            }

            div[data-testid="stForm"] {
                padding: 1.1rem 1rem;
            }
        }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_model():
    """Load the saved preprocessing and Logistic Regression pipeline once."""
    return joblib.load(MODEL_PATH)


def get_model():
    """Return the model or a short setup message for the user."""
    if joblib is None:
        return None, "Install joblib before running predictions."

    if not MODEL_PATH.exists():
        return None, f"Place {MODEL_FILENAME} beside this app file."

    try:
        return load_model(), None
    except Exception:
        return None, "The model could not be loaded. Check the scikit-learn version."


def section_heading(number, title, description):
    """Display a consistent heading for each part of the form."""
    st.markdown(
        f"""
        <div class="section-title">
            <span class="section-number">{number}</span>{title}
        </div>
        <div class="section-copy">{description}</div>
        """,
        unsafe_allow_html=True,
    )


def make_example_dataframe(
    age,
    sex,
    chest_pain,
    resting_bp,
    cholesterol,
    fasting_bs,
    resting_ecg,
    max_heart_rate,
    exercise_angina,
    oldpeak,
    slope,
    major_vessels,
    thal,
):
    """Create one row using the same columns and data types as training."""
    return pd.DataFrame(
        [
            {
                "age": int(age),
                "sex": sex,
                "cp": chest_pain,
                "trestbps": float(resting_bp),
                "chol": float(cholesterol),
                "fbs": bool(fasting_bs),
                "restecg": resting_ecg,
                "thalch": float(max_heart_rate),
                "exang": bool(exercise_angina),
                "oldpeak": float(oldpeak),
                "slope": slope,
                "ca": float(major_vessels),
                "thal": thal,
            }
        ]
    )


def show_prediction(model_pipeline, example):
    """Run the pipeline and show its class prediction and probability."""
    prediction = int(model_pipeline.predict(example)[0])
    probability = float(model_pipeline.predict_proba(example)[0][1])

    if prediction == 1:
        st.warning("Model result: Higher predicted likelihood of heart disease.")
    else:
        st.success("Model result: Lower predicted likelihood of heart disease.")

    st.metric(
        "Predicted probability for heart disease",
        f"{probability * 100:.1f}%",
    )
    st.caption(
        "The model uses a 0.50 decision threshold. This student project is "
        "for demonstration only and must not be used as a medical diagnosis."
    )


model_pipeline, model_error = get_model()
model_status = "Model loaded" if model_pipeline is not None else "Model unavailable"

st.markdown(
    f"""
    <div class="project-header">
        <div class="project-label">MACHINE LEARNING FOR DEVELOPERS · STUDENT PROJECT</div>
        <h1>{APP_TITLE}</h1>
        <p>
            Enter an example set of measurements to see how the final
            Logistic Regression model makes a binary prediction.
        </p>
        <div class="project-details">
            <span class="detail-chip">{model_status}</span>
            <span class="detail-chip">13 input features</span>
            <span class="detail-chip">Final model: Logistic Regression</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="notice">
        <strong>Before using the demo:</strong>
        Use fictional or anonymised values only. Do not enter real patient
        information. This student-built screening prototype is intended for
        educational demonstration and is not approved for clinical use.
    </div>
    """,
    unsafe_allow_html=True,
)

with st.expander("About this model"):
    st.write(
        "The final model is a tuned Logistic Regression pipeline trained on "
        "13 features from the UCI Heart Disease dataset. It applies missing-"
        "value handling, scaling and one-hot encoding before prediction."
    )
    st.write(
        "On the held-out test set, it achieved 84.8% accuracy, 90.2% recall "
        "and 92.7% ROC-AUC. It missed 10 heart-disease cases and produced "
        "18 unnecessary referrals."
    )

if model_error:
    st.caption(f"Setup status: {model_error}")


with st.form("example_form", clear_on_submit=False):
    section_heading(
        1,
        "Example profile",
        "Enter the basic information recorded in the source dataset.",
    )

    profile_age, profile_sex, profile_cp = st.columns([0.8, 1, 1.45])

    with profile_age:
        age = st.number_input(
            "Age",
            min_value=28,
            max_value=77,
            value=54,
            step=1,
            help="Age in whole years. The allowed range matches the training data: 28 to 77.",
        )

    with profile_sex:
        sex = st.selectbox(
            "Sex",
            ["Male", "Female"],
            index=None,
            placeholder="Select sex",
            help=(
                "Select the biological sex category recorded in the source "
                "dataset. The dataset only contains Male and Female."
            ),
        )

    with profile_cp:
        chest_pain = st.selectbox(
            "Chest pain type",
            [
                "typical angina",
                "atypical angina",
                "non-anginal",
                "asymptomatic",
            ],
            index=None,
            placeholder="Select chest pain type",
            help=(
                "Select the chest-pain category recorded for the example: "
                "typical angina, atypical angina, non-anginal pain, or no "
                "reported chest-pain symptoms."
            ),
        )

    st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)
    section_heading(
        2,
        "Measurements",
        "Enter the recorded blood-pressure, cholesterol and exercise values.",
    )

    measure_bp, measure_chol, measure_hr = st.columns(3)

    with measure_bp:
        resting_bp = st.number_input(
            "Resting blood pressure (mmHg)",
            min_value=80,
            max_value=200,
            value=130,
            step=1,
            help=(
                "Resting systolic blood pressure measured in millimetres of "
                "mercury. Allowed training-data range: 80 to 200 mmHg."
            ),
        )

    with measure_chol:
        cholesterol = st.number_input(
            "Cholesterol (mg/dL)",
            min_value=85,
            max_value=603,
            value=223,
            step=1,
            help=(
                "Serum cholesterol measured in milligrams per decilitre. "
                "Allowed training-data range: 85 to 603 mg/dL."
            ),
        )

    with measure_hr:
        max_heart_rate = st.number_input(
            "Maximum heart rate (bpm)",
            min_value=60,
            max_value=202,
            value=140,
            step=1,
            help=(
                "Highest heart rate recorded during the exercise test, in "
                "beats per minute. Allowed range: 60 to 202 bpm."
            ),
        )

    measure_fbs, measure_oldpeak = st.columns(2)

    with measure_fbs:
        fasting_bs_label = st.selectbox(
            "Fasting blood sugar above 120 mg/dL",
            ["No", "Yes"],
            index=None,
            placeholder="Select an option",
            help=(
                "Choose Yes when the recorded fasting blood sugar is above "
                "120 mg/dL; otherwise choose No."
            ),
        )

    with measure_oldpeak:
        oldpeak = st.number_input(
            "ST depression (oldpeak)",
            min_value=-2.6,
            max_value=6.2,
            value=0.5,
            step=0.1,
            format="%.1f",
            help=(
                "ST depression caused by exercise compared with rest, as "
                "recorded in the source dataset. Allowed range: -2.6 to 6.2."
            ),
        )

    st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)
    section_heading(
        3,
        "Test results",
        "Complete the ECG, exercise and imaging fields.",
    )

    result_ecg, result_angina, result_slope = st.columns(3)

    with result_ecg:
        resting_ecg = st.selectbox(
            "Resting ECG result",
            ["normal", "st-t abnormality", "lv hypertrophy"],
            index=None,
            placeholder="Select ECG result",
            help=(
                "Select the recorded ECG category: normal, ST-T wave "
                "abnormality, or left-ventricular hypertrophy."
            ),
        )

    with result_angina:
        exercise_angina_label = st.selectbox(
            "Exercise-induced angina",
            ["No", "Yes"],
            index=None,
            placeholder="Select an option",
            help="Choose whether angina was recorded during the exercise test.",
        )

    with result_slope:
        slope = st.selectbox(
            "ST-segment slope",
            ["upsloping", "flat", "downsloping"],
            index=None,
            placeholder="Select slope",
            help=(
                "Select the slope of the peak exercise ST segment: "
                "upsloping, flat, or downsloping."
            ),
        )

    result_vessels, result_thal = st.columns(2)

    with result_vessels:
        major_vessels = st.selectbox(
            "Number of major vessels",
            [0, 1, 2, 3],
            index=None,
            placeholder="Select vessel count",
            help=(
                "Number of major vessels coloured by fluoroscopy in the "
                "source dataset. Select a value from 0 to 3."
            ),
        )

    with result_thal:
        thal_display = st.selectbox(
            "Thallium test result",
            ["Normal", "Fixed defect", "Reversible defect"],
            index=None,
            placeholder="Select test result",
            help=(
                "Select the thallium stress-test result recorded in the "
                "dataset: normal, fixed defect, or reversible defect."
            ),
        )

    submitted = st.form_submit_button(
        "Run model prediction",
        type="primary",
        use_container_width=True,
    )


if submitted:
    required_fields = {
        "sex": sex,
        "chest pain type": chest_pain,
        "fasting blood sugar": fasting_bs_label,
        "resting ECG": resting_ecg,
        "exercise-induced angina": exercise_angina_label,
        "ST-segment slope": slope,
        "major vessels": major_vessels,
        "thallium result": thal_display,
    }
    missing_fields = [
        name for name, value in required_fields.items() if value is None
    ]

    if missing_fields:
        st.error(
            "Complete these fields before running the model: "
            + ", ".join(missing_fields)
            + "."
        )
    elif model_pipeline is None:
        st.error(model_error)
    else:
        thal_mapping = {
            "Normal": "normal",
            "Fixed defect": "fixed defect",
            "Reversible defect": "reversable defect",
        }

        example = make_example_dataframe(
            age=age,
            sex=sex,
            chest_pain=chest_pain,
            resting_bp=resting_bp,
            cholesterol=cholesterol,
            fasting_bs=fasting_bs_label == "Yes",
            resting_ecg=resting_ecg,
            max_heart_rate=max_heart_rate,
            exercise_angina=exercise_angina_label == "Yes",
            oldpeak=oldpeak,
            slope=slope,
            major_vessels=major_vessels,
            thal=thal_mapping[thal_display],
        )

        try:
            show_prediction(model_pipeline, example)
        except Exception:
            st.error(
                "Prediction failed. Check that the saved model matches the "
                "current notebook and dependency versions."
            )
