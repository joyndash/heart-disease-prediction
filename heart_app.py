
import streamlit as st
import pandas as pd
import joblib

from tensorflow.keras.models import load_model
from tensorflow.keras.layers import Dense
from tensorflow.keras.initializers import GlorotUniform

# --------------------------------------------------
# COMPATIBILITY FIX 1: DENSE LAYER
# --------------------------------------------------

original_dense_from_config = Dense.from_config

@classmethod
def compatible_dense_from_config(cls, config):
    config = dict(config)

    if config.get("quantization_config") is None:
        config.pop("quantization_config", None)

    return original_dense_from_config(config)

Dense.from_config = compatible_dense_from_config

# --------------------------------------------------
# COMPATIBILITY FIX 2: GLOROT UNIFORM INITIALIZER
# --------------------------------------------------

original_glorot_init = GlorotUniform.__init__

def compatible_glorot_init(self, *args, **kwargs):
    kwargs = dict(kwargs)

    if kwargs.get("input_axes") is None:
        kwargs.pop("input_axes", None)

    if kwargs.get("output_axes") is None:
        kwargs.pop("output_axes", None)

    original_glorot_init(self, *args, **kwargs)

GlorotUniform.__init__ = compatible_glorot_init

# --------------------------------------------------
# LOAD EXISTING MODEL AND SCALER
# --------------------------------------------------

model = load_model("heart_model.h5", compile=False)
scaler = joblib.load("scaler.pkl")

# --------------------------------------------------
# STREAMLIT INTERFACE
# --------------------------------------------------

st.title("❤️ Heart Disease Predictor")
st.write("Enter the patient details to check the risk of heart disease.")

# --------------------------------------------------
# USER INPUTS
# --------------------------------------------------

def user_input_features():

    age = st.slider("Age", 29, 77, 54)
    sex = st.selectbox("Sex (1 = male, 0 = female)", [0, 1])
    cp = st.selectbox("Chest Pain Type (0-3)", [0, 1, 2, 3])
    trestbps = st.slider("Resting BP", 94, 200, 130)
    chol = st.slider("Cholesterol", 126, 564, 246)
    fbs = st.selectbox("Fasting Blood Sugar > 120 mg/dl", [0, 1])
    restecg = st.selectbox("Resting ECG (0-2)", [0, 1, 2])
    thalach = st.slider("Max Heart Rate Achieved", 71, 202, 150)
    exang = st.selectbox("Exercise Induced Angina (1 = yes; 0 = no)", [0, 1])
    oldpeak = st.slider("ST Depression", 0.0, 6.2, 1.0)
    slope = st.selectbox("Slope of ST Segment (0-2)", [0, 1, 2])
    ca = st.selectbox("Major Vessels Colored (0-4)", [0, 1, 2, 3, 4])
    thal = st.selectbox("Thal (0-3)", [0, 1, 2, 3])

    data = {
        "age": age,
        "sex": sex,
        "cp": cp,
        "trestbps": trestbps,
        "chol": chol,
        "fbs": fbs,
        "restecg": restecg,
        "thalach": thalach,
        "exang": exang,
        "oldpeak": oldpeak,
        "slope": slope,
        "ca": ca,
        "thal": thal
    }

    return pd.DataFrame(data, index=[0])


input_df = user_input_features()

# --------------------------------------------------
# PREDICTION
# --------------------------------------------------

if st.button("Predict"):

    input_scaled = scaler.transform(input_df)

    prediction = model.predict(input_scaled, verbose=0)

    if prediction[0][0] > 0.5:
        st.subheader("Prediction: High Risk ⚠️")
    else:
        st.subheader("Prediction: Low Risk ✅")

    st.caption(
        "This is an educational prediction tool, not a medical diagnosis."
    )
