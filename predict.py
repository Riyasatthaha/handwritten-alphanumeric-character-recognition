import joblib
import numpy as np

from preprocess import preprocess_image


# ==============================
# Load Saved Objects
# ==============================

model = joblib.load("classifier.pkl")

scaler = joblib.load("scaler.pkl")

label_encoder = joblib.load("label_encoder.pkl")


# ==============================
# Prediction Function
# ==============================

def predict_character(image_path):

    # Preprocess Image
    image = preprocess_image(
        image_path,
        size=(64, 64)
    )

    # Flatten Image
    feature_vector = image.flatten()

    # Convert to 2D
    feature_vector = feature_vector.reshape(1, -1)

    # Scale Features
    feature_vector = scaler.transform(feature_vector)

    # Predict Class
    prediction = model.predict(feature_vector)

    # Predict Probabilities
    probabilities = model.predict_proba(feature_vector)

    # Highest Probability
    confidence = np.max(probabilities) * 100

    # Convert Numerical Label -> Character
    predicted_character = label_encoder.inverse_transform(prediction)[0]

    return predicted_character, confidence


# ==============================
# Test Prediction
# ==============================

if __name__ == "__main__":

    IMAGE_PATH = r"C:\Users\riyas\Downloads\archive (5)\handwritten-english-characters-and-digits\combined_folder\train\k\k.017.png"

    character, confidence = predict_character(IMAGE_PATH)

    print("=" * 35)
    print("Predicted Character :", character)
    print(f"Confidence          : {confidence:.2f}%")
    print("=" * 35)