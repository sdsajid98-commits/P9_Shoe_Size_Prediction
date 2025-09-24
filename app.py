import streamlit as st
import pickle
import numpy as np

# ================= Load Model & Encoder ================= #
@st.cache_resource
def load_model():
    with open("assets/model.pkl", "rb") as f:
        model = pickle.load(f)
    with open("assets/label_Encoder.pkl", "rb") as f:
        label_encoder = pickle.load(f)
    return model, label_encoder

model, label_encoder = load_model()

# ================= Streamlit UI ================= #
st.set_page_config(
    page_title="👟 Shoe Size Predictor",
    page_icon="👟",
    layout="centered"
)

# Pastel styling
st.markdown(
    """
    <style>
    body {
        background-color: #fef6f6;
    }
    .stApp {
        background-color: #fef6f6;
    }
    h1, h2, h3, label {
        color: #1d3557;
        font-family: 'Segoe UI';
    }
    .css-1n543e5 {
        background: #e8f4f8 !important;
        border-radius: 12px;
        padding: 15px;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# Title
st.title("👟 Shoe Size Prediction App")
st.write("Enter your details below and get a predicted shoe size instantly!")

# Sidebar Inputs
st.sidebar.header("Input Features")

gender = st.sidebar.selectbox("Gender", label_encoder.classes_)
age = st.sidebar.number_input("Age", min_value=1, max_value=100, step=1)
height = st.sidebar.number_input("Height (cm)", min_value=50, max_value=250, step=1)

# Prediction
if st.sidebar.button("Predict"):
    try:
        gender_encoded = label_encoder.transform([gender])[0]
        features = np.array([[gender_encoded, age, height]])
        prediction = model.predict(features)[0]

        st.success(f"✅ Predicted Shoe Size: **{prediction}**")

    except Exception as e:
        st.error(f"⚠️ Error: {e}")

# Footer
st.markdown("---")
st.markdown("Made with ❤️ using Streamlit")
