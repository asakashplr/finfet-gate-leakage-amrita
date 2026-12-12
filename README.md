# finfet-gate-leakage-amrita
Machine learning-based surrogate modeling application for rapid gate leakage current ($I_G$) and $\log_{10}(I_G)$ prediction in 22nm FinFET devices. Developed at Amrita Vishwa Vidyapeetham, Amritapuri Campus.
import streamlit as st
import pandas as pd
import numpy as np
import pickle
import plotly.graph_objects as go
from pathlib import Path

st.set_page_config(page_title="22nm FinFET Gate Leakage Predictor", page_icon="⚡", layout="wide")

MODEL_PATH = Path("models.pkl")
FEATURES = ["Tox_nm", "Vgs_V", "Lgate_nm", "Hfin_nm", "Wfin_nm", "Na_cm3", "T_K", "Nfin"]

st.title("22nm FinFET Gate Leakage Predictor")
st.caption("Machine-learning-based prediction of FinFET gate leakage current")

@st.cache_resource
def load_model_bundle(path):
    with open(path, "rb") as f:
        return pickle.load(f)

if not MODEL_PATH.exists():
    st.error("models.pkl was not found. Run train_models.py first to train and save the models.")
    st.stop()

bundle = load_model_bundle(MODEL_PATH)
# Supports the dictionary format produced by train_models.py.
models = bundle.get("models", {})
feature_names = bundle.get("features", FEATURES)
target_name = bundle.get("target", "log10_Ig")

if not models:
    st.error("No trained models were found in models.pkl. Please retrain using train_models.py.")
    st.stop()

st.sidebar.header("Prediction settings")
model_name = st.sidebar.selectbox("Select ML model", list(models.keys()))
st.sidebar.caption("Enter device parameters within the range represented by your training dataset.")

defaults = {
    "Tox_nm": 1.5, "Vgs_V": 0.8, "Lgate_nm": 22.0,
    "Hfin_nm": 11.0, "Wfin_nm": 11.0, "Na_cm3": 1e17,
    "T_K": 300.0, "Nfin": 5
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

with st.form("prediction_form"):
    st.subheader("FinFET device parameters")
    cols = st.columns(4)
    values = {}
    for i, feature in enumerate(FEATURES):
        lo, hi, step = ranges[feature]
        values[feature] = cols[i % 4].number_input(
            feature, min_value=float(lo), max_value=float(hi),
            value=float(defaults[feature]), step=float(step), format="%.5g"
        )
    submitted = st.form_submit_button("Predict gate leakage")

if "history" not in st.session_state:
    st.session_state.history = []

if submitted:
    input_df = pd.DataFrame([[values[f] for f in feature_names]], columns=feature_names)
    estimator = models[model_name]
    predicted_log = float(np.asarray(estimator.predict(input_df)).reshape(-1)[0])
    predicted_current = float(10 ** predicted_log)

    st.subheader("Prediction result")
    c1, c2, c3 = st.columns(3)
    c1.metric("Predicted log₁₀(Ig)", f"{predicted_log:.5f}")
    c2.metric("Predicted gate leakage (A)", f"{predicted_current:.4e}")
    c3.metric("Selected model", model_name)

    # Gauge displays the predicted log10 current. The axis is a display scale,
    # not a physical limit or a pass/fail criterion.
    gauge_min, gauge_max = -60, -30
    gauge_value = min(max(predicted_log, gauge_min), gauge_max)
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=gauge_value,
        number={"valueformat": ".3f", "suffix": " log₁₀(A)"},
        title={"text": "Predicted gate leakage level"},
        gauge={"axis": {"range": [gauge_min, gauge_max]}}
    ))
    st.plotly_chart(fig, use_container_width=True)

    st.session_state.history.append({
        **values, "Model": model_name,
        "Predicted_log10_Ig": predicted_log,
        "Predicted_Ig_A": predicted_current
    })

    st.info(
        "The current is calculated directly as 10**predicted_log10_Ig. "
        "No arbitrary offset or calibration constant is added."
    )

st.divider()
st.subheader("Prediction history")
if st.session_state.history:
    history_df = pd.DataFrame(st.session_state.history)
    st.dataframe(history_df, use_container_width=True)
    st.download_button(
        "Download prediction history (CSV)",
        history_df.to_csv(index=False).encode("utf-8"),
        file_name="finfet_prediction_history.csv",
        mime="text/csv"
    )
else:
    st.write("No predictions yet. Submit device parameters to create a history entry.")

if "metrics" in bundle and bundle["metrics"]:
    st.divider()
    st.subheader("Model performance (held-out test set)")
    metrics_df = pd.DataFrame(bundle["metrics"]).T
    st.dataframe(metrics_df, use_container_width=True)

st.divider()
st.caption(
    "Academic project | Developed by A. S. Akash | M.Tech VLSI Design | "
    "Amrita School of Engineering, Amritapuri"
)
