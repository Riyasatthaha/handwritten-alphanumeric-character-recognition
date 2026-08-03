import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, classification_report

from load_data import load_dataset


# -------------------------------------------------
# Load Dataset
# -------------------------------------------------

DATASET_PATH = r"C:\Users\riyas\Downloads\archive (5)\handwritten-english-characters-and-digits\combined_folder\train"

X, y, label_encoder = load_dataset(DATASET_PATH)

print("Dataset Loaded\n")

# -------------------------------------------------
# Train Test Split
# -------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Train Shape :", X_train.shape)
print("Test Shape  :", X_test.shape)

# -------------------------------------------------
# Feature Scaling
# -------------------------------------------------

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)

X_test = scaler.transform(X_test)

print("Feature Scaling Completed\n")


model = MLPClassifier(
    hidden_layer_sizes=(512, 256),
    activation="relu",
    solver="adam",
    max_iter=300,
    random_state=42
)

model.fit(X_train, y_train)

print("Training Complete\n")

# -------------------------------------------------
# Prediction
# -------------------------------------------------

predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print(f"Accuracy : {accuracy:.4f}\n")

print(classification_report(
    y_test,
    predictions,
    target_names=label_encoder.classes_
))

# -------------------------------------------------
# Save Everything
# -------------------------------------------------

joblib.dump(model, "classifier.pkl")

joblib.dump(scaler, "scaler.pkl")

joblib.dump(label_encoder, "label_encoder.pkl")

print("Model Saved Successfully")