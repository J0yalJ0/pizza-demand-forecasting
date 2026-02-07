import streamlit as st
import pandas as pd
import joblib

# Load trained model
MODEL_PATH = "models/xgboost.pkl"
model = joblib.load(MODEL_PATH)

st.set_page_config(
    page_title="Pizza Demand Forecasting",
    page_icon="🍕",
    layout="centered"
)

st.title("🍕 Pizza Demand Forecasting Dashboard")
st.write(
    "Predict the number of pizza orders per hour using machine learning."
)

st.divider()

# -------------------------
# User Inputs
# -------------------------
hour = st.slider("Hour of Day", 0, 23, 18)
day_of_week = st.selectbox(
    "Day of Week",
    options=[
        (0, "Monday"),
        (1, "Tuesday"),
        (2, "Wednesday"),
        (3, "Thursday"),
        (4, "Friday"),
        (5, "Saturday"),
        (6, "Sunday"),
    ],
    format_func=lambda x: x[1]
)[0]

is_weekend = 1 if day_of_week >= 5 else 0

temperature = st.slider("Temperature (°C)", -5, 35, 14)
rain = st.selectbox("Is it raining?", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
promotion = st.selectbox("Is there a promotion?", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
prev_hour_orders = st.number_input(
    "Orders in Previous Hour",
    min_value=0,
    max_value=500,
    value=130
)

st.divider()

# -------------------------
# Prediction
# -------------------------
input_df = pd.DataFrame([{
    "hour": hour,
    "day_of_week": day_of_week,
    "is_weekend": is_weekend,
    "temperature": temperature,
    "rain": rain,
    "promotion": promotion,
    "prev_hour_orders": prev_hour_orders
}])

if st.button("🔮 Predict Orders"):
    prediction = model.predict(input_df)[0]
    st.success(f"🍕 Expected Orders: **{int(prediction)}**")
