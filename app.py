from pathlib import Path
import pandas as pd
import streamlit as st

from src.spam_model import (
    build_model,
    load_dataset,
    predict_message,
    summarize_dataset,
)

# -------------------------
# Page Configuration
# -------------------------
st.set_page_config(
    page_title="Spam SMS Detector",
    page_icon="📱",
    layout="wide"
)

st.title("📱 Spam SMS Detector")
st.write(
    "This app classifies SMS messages as **Spam** or **Ham (Not Spam)** "
    "using a machine learning model."
)

# -------------------------
# Dataset Path
# -------------------------
ROOT_DIR = Path(__file__).resolve().parent

DATA_CANDIDATES = [
    ROOT_DIR / "spam.csv",
    ROOT_DIR / "data" / "spam.csv",
]

DATA_PATH = next((path for path in DATA_CANDIDATES if path.exists()), None)

if DATA_PATH is None:
    st.error("❌ spam.csv not found. Please place it in the project folder.")
    st.stop()

# -------------------------
# Load Dataset
# -------------------------
@st.cache_data
def get_data():
    return load_dataset(DATA_PATH)

# -------------------------
# Load Model
# -------------------------
@st.cache_resource
def get_model():
    return build_model(get_data())

df = get_data()
model = get_model()
summary = summarize_dataset(df)

# -------------------------
# Sidebar
# -------------------------
with st.sidebar:
    st.header("📊 Dataset Overview")
    st.metric("Rows", summary["rows"])
    st.metric("Ham", summary["ham"])
    st.metric("Spam", summary["spam"])
    st.caption("Model: Naive Bayes + TF-IDF")

# -------------------------
# Main Layout
# -------------------------
col1, col2 = st.columns([1.5, 1])

with col1:
    st.subheader("Sample Messages")
    st.dataframe(df.head(10), use_container_width=True)

with col2:
    st.subheader("Label Distribution")
    st.bar_chart(summary["distribution"])

# -------------------------
# Prediction
# -------------------------
st.subheader("📩 Predict Spam Message")

message = st.text_area(
    "Enter your SMS message",
    value="Congratulations! You have won a free prize. Call now to claim it.",
    height=120,
)

if st.button("Predict"):

    if message.strip() == "":
        st.warning("Please enter a message.")
    else:
        label, confidence = predict_message(model, message)

        if label.lower() == "spam":
            st.error(f"🚨 Spam ({confidence:.2%})")
        else:
            st.success(f"✅ Ham ({confidence:.2%})")

# -------------------------
# Metrics
# -------------------------
st.subheader("📈 Model Performance")
st.dataframe(summary["metrics"], use_container_width=True)