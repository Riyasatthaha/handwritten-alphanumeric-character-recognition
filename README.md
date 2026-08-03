# ✍️ Handwritten Alphanumeric Character Recognition

A Machine Learning project that recognizes handwritten digits (0–9), uppercase letters (A–Z), and lowercase letters (a–z) from images using an **MLP (Multi-Layer Perceptron) Classifier**. The project includes image preprocessing, model training, prediction with confidence scores, and a Streamlit web application for easy interaction.

Live Demo: https://handwritten-alphanumeric-character-recognition-kstr3kkp4npufco.streamlit.app/
---

## 🚀 Features

- Recognizes **62 handwritten classes**
  - Digits (0–9)
  - Uppercase letters (A–Z)
  - Lowercase letters (a–z)
- Automatic image preprocessing
- Character cropping and centering
- Image normalization
- Feature scaling using StandardScaler
- MLP-based classifier
- Prediction confidence score
- Top-3 prediction probabilities
- Interactive Streamlit web application

---

## 📂 Project Structure

```
handwritten-alphanumeric-character-recognition/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── models/
│   ├── classifier.pkl
│   ├── scaler.pkl
│   └── label_encoder.pkl
│
├── src/
│   ├── inspect_dataset.py
│   ├── visualize_dataset.py
│   ├── preprocess.py
│   ├── load_data.py
│   ├── train.py
│   └── predict.py
│
└── dataset/ (excluded from GitHub)
```

---

## 🧠 Machine Learning Pipeline

```
Input Image
      │
      ▼
Convert to Grayscale
      │
      ▼
Crop Character
      │
      ▼
Center & Pad Image
      │
      ▼
Resize to 32 × 32
      │
      ▼
Normalize Pixel Values
      │
      ▼
Flatten Image
      │
      ▼
StandardScaler
      │
      ▼
MLPClassifier
      │
      ▼
Predicted Character
      │
      ▼
Confidence Score
```

---

## 📊 Dataset

- **Total Classes:** 62
- **Total Images:** 2728
- **Images per Class:** 44
- **Image Format:** PNG
- **Balanced Dataset**

Classes include:

- Digits: `0–9`
- Uppercase: `A–Z`
- Lowercase: `a–z`

---

## 🤖 Model

**Algorithm:** Multi-Layer Perceptron (MLPClassifier)

### Best Configuration

- Image Size: **32 × 32**
- Hidden Layers: **(512, 256)**
- Activation: ReLU
- Optimizer: Adam
- Feature Scaling: StandardScaler
- Early Stopping Enabled

### Best Accuracy

**75.04%**

---

## 🛠 Technologies Used

- Python
- NumPy
- OpenCV
- Scikit-learn
- Streamlit
- Joblib
- Pillow
- Matplotlib

---

## ▶️ Installation

Clone the repository:

```bash
git clone https://github.com/Riyasatthaha/handwritten-alphanumeric-character-recognition.git
```

Move into the project folder:

```bash
cd handwritten-alphanumeric-character-recognition
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## ▶️ Run the Application

```bash
streamlit run app.py
```

---

## 📈 Results

- Image preprocessing pipeline
- Character recognition
- Confidence score for predictions
- Top-3 predicted characters
- Interactive Streamlit interface

---

## 👨‍💻 Author

**Riyasat Thaha**

GitHub:
https://github.com/Riyasatthaha
