
import streamlit as st
import pandas as pd
import numpy as np
import pickle
import plotly.graph_objects as go
from pathlib import Path
import sklearn

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="22nm FinFET Gate Leakage Predictor",
    page_icon="⚡",
    layout="wide"
)

MODEL_PATH = Path(__file__).parent / "models.pkl"

FEATURES = [
    "Tox_nm",
    "Vgs_V",
    "Lgate_nm",
    "Hfin_nm",
    "Wfin_nm",
    "Na_cm3",
    "T_K",
    "Nfin"
]

# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.title("⚡ 22nm FinFET Gate Leakage Predictor")

st.caption(
    "Semiconductor Device Gate Leakage Current "
    "Prediction Using Artificial Intelligence"
)

st.markdown(
    """
    **Academic Project | 2026**

    **Developed by A S AKASH and Dr Sundar**  
    Amrita School of Engineering, Amritapuri  
    M.Tech VLSI Design
    """
)

st.divider()

# --------------------------------------------------
# MODEL LOADING
# --------------------------------------------------

@st.cache_resource
def load_model_bundle(model_path):

    with open(model_path, "rb") as file:
        return pickle.load(file)


if not MODEL_PATH.exists():

    st.error(
        "models.pkl not found. "
        "Please upload the trained model file."
    )
    st.stop()


try:

    bundle = load_model_bundle(MODEL_PATH)

except Exception as error:

    st.error("Unable to load the trained ML models.")

    st.warning(
        "This may be caused by a Scikit-learn version "
        "mismatch between model training and deployment."
    )

    st.code(
        f"{type(error).__name__}: {error}"
    )

    st.info(
        "Use the same Scikit-learn version used during "
        "model training. If necessary, retrain and save "
        "the models using the deployment environment."
    )

    st.stop()


# --------------------------------------------------
# EXTRACT MODEL INFORMATION
# --------------------------------------------------

if not isinstance(bundle, dict):

    st.error(
        "Invalid models.pkl format. "
        "Expected a dictionary containing trained models."
    )
    st.stop()


models = bundle.get("models", {})

feature_names = bundle.get("features", FEATURES)

target_name = bundle.get("target", "log10_Ig")

metrics = bundle.get("metrics", {})


if not models:

    st.error("No trained ML models found in models.pkl.")
    st.stop()


if not isinstance(feature_names, (list, tuple)):

    st.error("Invalid feature information in models.pkl.")
    st.stop()


if set(feature_names) != set(FEATURES):

    st.error(
        "Model features do not match the eight application inputs. "
        "Check the feature columns used during training."
    )
    st.stop()


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

st.sidebar.title("⚙️ Prediction Settings")

model_name = st.sidebar.selectbox(
    "Select Machine Learning Model",
    list(models.keys())
)

st.sidebar.caption(
    "Enter device parameters within the range "
    "represented by your training dataset."
)

st.sidebar.divider()

st.sidebar.write("Model information")

st.sidebar.write(
    f"Target variable: {target_name}"
)

st.sidebar.write(
    f"Scikit-learn runtime: {sklearn.__version__}"
)


# --------------------------------------------------
# DEVICE PARAMETER DEFAULTS
# --------------------------------------------------

defaults = {

    "Tox_nm": 1.5,
    "Vgs_V": 0.8,
    "Lgate_nm": 22.0,
    "Hfin_nm": 11.0,
    "Wfin_nm": 11.0,
    "Na_cm3": 1e17,
    "T_K": 300.0,
    "Nfin": 5

}


ranges = {

    "Tox_nm": (0.5, 3.0, 0.05),
    "Vgs_V": (0.0, 1.2, 0.01),
    "Lgate_nm": (5.0, 60.0, 0.5),
    "Hfin_nm": (5.0, 50.0, 0.5),
    "Wfin_nm": (5.0, 30.0, 0.5),
    "Na_cm3": (1e15, 1e19, 1e15),
    "T_K": (200.0, 500.0, 1.0),
    "Nfin": (1, 10, 1)

}


# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------

if "history" not in st.session_state:

    st.session_state.history = []


# --------------------------------------------------
# INPUT FORM
# --------------------------------------------------

st.header("🔬 FinFET Device Parameters")

st.write(
    "Enter the physical and electrical parameters "
    "of the FinFET device."
)


with st.form("prediction_form"):

    cols = st.columns(4)

    values = {}

    for i, feature in enumerate(FEATURES):

        lo, hi, step = ranges[feature]

        values[feature] = cols[i % 4].number_input(

            feature,

            min_value=float(lo),

            max_value=float(hi),

            value=float(defaults[feature]),

            step=float(step),

            format="%.5g"

        )

    submitted = st.form_submit_button(
        "⚡ Predict Gate Leakage",
        use_container_width=True
    )


# --------------------------------------------------
# PREDICTION
# --------------------------------------------------

if submitted:

    input_df = pd.DataFrame(
        [[values[f] for f in feature_names]],
        columns=feature_names
    )

    estimator = models[model_name]

    try:

        predicted_log = float(
            np.asarray(
                estimator.predict(input_df)
            ).reshape(-1)[0]
        )

        if not np.isfinite(predicted_log):

            st.error("Invalid model prediction.")
            st.stop()

        predicted_current = float(
            np.power(10.0, predicted_log)
        )

        if not np.isfinite(predicted_current):

            st.error("Predicted current is outside numerical limits.")
            st.stop()

    except Exception as error:

        st.error("Prediction failed.")

        st.code(
            f"{type(error).__name__}: {error}"
        )

        st.stop()


    # --------------------------------------------------
    # RESULTS
    # --------------------------------------------------

    st.divider()

    st.header("📊 Prediction Results")

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Predicted log₁₀(Ig)",
        f"{predicted_log:.5f}"
    )

    c2.metric(
        "Predicted Gate Leakage Current",
        f"{predicted_current:.4e} A"
    )

    c3.metric(
        "Selected ML Model",
        model_name
    )


    # --------------------------------------------------
    # GAUGE
    # --------------------------------------------------

    st.subheader("Gate Leakage Current Level")

    gauge_min = -60
    gauge_max = -30

    gauge_value = min(
        max(predicted_log, gauge_min),
        gauge_max
    )

    fig = go.Figure(

        go.Indicator(

            mode="gauge+number",

            value=gauge_value,

            number={
                "valueformat": ".3f",
                "suffix": " log₁₀(A)"
            },

            title={
                "text": "Predicted Gate Leakage Level"
            },

            gauge={

                "axis": {
                    "range": [
                        gauge_min,
                        gauge_max
                    ]
                },

                "bar": {
                    "color": "#00CC96"
                },

                "steps": [

                    {
                        "range": [-60, -50],
                        "color": "#D9F2E6"
                    },

                    {
                        "range": [-50, -40],
                        "color": "#FFF1C7"
                    },

                    {
                        "range": [-40, -30],
                        "color": "#F8D7DA"
                    }

                ]

            }

        )

    )

    fig.update_layout(
        height=350
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )


    # --------------------------------------------------
    # PHYSICAL CURRENT EXPLANATION
    # --------------------------------------------------

    st.subheader("Physical Current Interpretation")

    st.write(
        f"Predicted log₁₀(Ig) = {predicted_log:.8f}"
    )

    st.write(
        f"Predicted Ig = 10^({predicted_log:.8f})"
    )

    st.success(
        f"Predicted Gate Leakage Current: "
        f"{predicted_current:.6e} A"
    )

    st.info(
        "The physical current is calculated directly "
        "as 10 raised to the predicted log10(Ig). "
        "No arbitrary offset or calibration constant is added."
    )


    # --------------------------------------------------
    # SAVE PREDICTION HISTORY
    # --------------------------------------------------

    st.session_state.history.append({

        **values,

        "Model": model_name,

        "Predicted_log10_Ig": predicted_log,

        "Predicted_Ig_A": predicted_current

    })


# --------------------------------------------------
# PREDICTION HISTORY
# --------------------------------------------------

st.divider()

st.header("📁 Prediction History")

if st.session_state.history:

    history_df = pd.DataFrame(
        st.session_state.history
    )

    st.dataframe(
        history_df,
        use_container_width=True
    )

    st.download_button(

        label="⬇️ Download Prediction History (CSV)",

        data=history_df.to_csv(
            index=False
        ).encode("utf-8"),

        file_name="finfet_prediction_history.csv",

        mime="text/csv",

        use_container_width=True

    )

    if st.button("Clear Prediction History"):

        st.session_state.history = []

        st.rerun()

else:

    st.write(
        "No predictions yet. "
        "Submit device parameters to create a history entry."
    )


# --------------------------------------------------
# MODEL PERFORMANCE
# --------------------------------------------------

if metrics:

    st.divider()

    st.header("📈 Model Performance")

    st.caption(
        "Performance metrics from the held-out test dataset."
    )

    metrics_df = pd.DataFrame(metrics).T

    st.dataframe(
        metrics_df,
        use_container_width=True
    )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "22nm FinFET Gate Leakage Prediction Using Machine Learning"
)

st.caption(
    "Academic Project | 2026 | A. S. Akash"
)

st.caption(
    "M.Tech VLSI Design | Amrita School of Engineering, Amritapuri"
)
