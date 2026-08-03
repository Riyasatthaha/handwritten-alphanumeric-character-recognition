import streamlit as st
import tempfile
import numpy as np
import joblib

from preprocess import preprocess_image

# ===============================
# Load Saved Model
# ===============================

model = joblib.load("classifier.pkl")
scaler = joblib.load("scaler.pkl")
label_encoder = joblib.load("label_encoder.pkl")


# ===============================
# Prediction Function
# ===============================

def predict_character(image_path):

    image = preprocess_image(image_path)

    feature_vector = image.flatten().reshape(1, -1)

    feature_vector = scaler.transform(feature_vector)

    prediction = model.predict(feature_vector)

    probabilities = model.predict_proba(feature_vector)[0]

    confidence = np.max(probabilities) * 100

    predicted_character = label_encoder.inverse_transform(prediction)[0]

    top3_indices = np.argsort(probabilities)[-3:][::-1]

    top3 = []

    for idx in top3_indices:
        character = label_encoder.inverse_transform([idx])[0]
        score = probabilities[idx] * 100
        top3.append((character, score))

    return predicted_character, confidence, top3


# ===============================
# Streamlit UI
# ===============================

st.set_page_config(
    page_title="Handwritten Character Recognition",
    page_icon="✍️",
    layout="centered"
)

st.title("✍️ Handwritten Character Recognition")

st.write("Upload a handwritten digit or alphabet image.")

uploaded_file = st.file_uploader(
    "Choose an Image",
    type=["png", "jpg", "jpeg"]
)

if uploaded_file is not None:

    st.image(uploaded_file, caption="Uploaded Image", width=250)

    with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as temp_file:
        temp_file.write(uploaded_file.read())
        temp_path = temp_file.name

    character, confidence, top3 = predict_character(temp_path)

    st.success(f"Predicted Character : {character}")

    st.metric(
        label="Confidence",
        value=f"{confidence:.2f}%"
    )

    st.subheader("Top 3 Predictions")

    for char, score in top3:
        st.write(f"**{char}** : {score:.2f}%")