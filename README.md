import joblib
import pickle
import numpy as np
import pandas as pd
import streamlit as st
import sklearn

# പേജ് സെറ്റിംഗ്സ്
st.set_page_config(
    page_title="22nm FinFET Gate Leakage Predictor",
    page_icon="⚡",
    layout="wide"
)

# മോഡൽ ലോഡ് ചെയ്യാനുള്ള ഫംഗ്ഷൻ (Version Mismatch ക്രാഷുകൾ ഒഴിവാക്കാൻ)
@st.cache_resource
def load_models():
    model_path = "model.pkl"  # നിന്റെ മോഡൽ ഫയലിന്റെ കൃത്യമായ പേര് ഇവിടെ നൽകുക
    try:
        return joblib.load(model_path)
    except Exception:
        try:
            with open(model_path, "rb") as file:
                return pickle.load(file)
        except Exception as e:
            st.error(f"Model loading failed: {e}")
            st.info(
                f"Installed scikit-learn version: {sklearn.__version__}. "
                "Please ensure requirements.txt matches your local training version."
            )
            st.stop()

# ഹെഡർ
st.title("⚡ 22nm FinFET Gate Leakage Current Predictor")
st.markdown(
    "Predict gate leakage current ($I_{gate}$) for 22nm FinFET devices based on TCAD device parameters."
)
st.divider()

# മോഡൽ ലോഡ് ചെയ്യുന്നു
model = load_models()

# സൈഡ്ബാർ - Device Parameters Input
st.sidebar.header("Device Parameters")

def get_user_inputs():
    # നിന്റെ മോഡലിൽ ട്രെയിൻ ചെയ്ത കൃത്യമായ ഫീച്ചറുകൾക്കും റേഞ്ചിനും അനുസരിച്ച് ഇവ മാറ്റുക
    lg = st.sidebar.slider("Gate Length, Lg (nm)", min_value=14.0, max_value=30.0, value=22.0, step=0.5)
    tox = st.sidebar.slider("Oxide Thickness, Tox (nm)", min_value=0.5, max_value=2.5, value=1.0, step=0.05)
    hfin = st.sidebar.slider("Fin Height, Hfin (nm)", min_value=20.0, max_value=50.0, value=30.0, step=1.0)
    tfin = st.sidebar.slider("Fin Thickness, Tfin (nm)", min_value=5.0, max_value=15.0, value=8.0, step=0.5)
    vgs = st.sidebar.slider("Gate-to-Source Voltage, Vgs (V)", min_value=0.0, max_value=1.2, value=0.8, step=0.05)
    vds = st.sidebar.slider("Drain-to-Source Voltage, Vds (V)", min_value=0.0, max_value=1.2, value=0.8, step=0.05)
    na = st.sidebar.number_input("Channel Doping, Na (cm⁻³)", min_value=1e15, max_value=1e18, value=1e16, format="%.2e")
    temp = st.sidebar.slider("Temperature (K)", min_value=250.0, max_value=400.0, value=300.0, step=5.0)

    data = {
        "Lg": lg,
        "Tox": tox,
        "Hfin": hfin,
        "Tfin": tfin,
        "Vgs": vgs,
        "Vds": vds,
        "Na": na,
        "Temp": temp,
    }
    return pd.DataFrame([data])

input_df = get_user_inputs()

# മെയിൻ ഏരിയ - ഇൻപുട്ട് പ്രിവ്യൂ & പ്രെഡിക്ഷൻ
col1, col2 = st.columns([1.2, 1])

with col1:
    st.subheader("Selected Device Parameters")
    st.dataframe(input_df, use_container_width=True, hide_index=True)

with col2:
    st.subheader("Prediction Result")
    if st.button("Predict Gate Leakage", type="primary", use_container_width=True):
        try:
            prediction = model.predict(input_df)
            predicted_value = float(np.ravel(prediction)[0])
            st.metric(
                label="Estimated Gate Leakage Current (I_gate)",
                value=f"{predicted_value:.4e} A"
            )
        except Exception as pred_err:
            st.error(f"Prediction error: {pred_err}")
            st.caption("Check if the input column names and order match your trained model.")
