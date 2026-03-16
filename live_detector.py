import pandas as pd
import numpy as np
import joblib
import time
from tensorflow.keras.models import load_model


print("Loading ransomware detection model...")

model = load_model("models/ransomware_model.keras")

scaler = joblib.load("models/scaler.pkl")

label_encoder = joblib.load("models/class_encoder.pkl")


# Load dataset

data = pd.read_csv("datasets/Obfuscated-MalMem2022.csv")

features = data.drop(["Class", "Category"], axis=1)


print("\nStarting live ransomware detection simulation...\n")


for i in range(10):

    sample = features.sample(1)

    sample_scaled = scaler.transform(sample)

    prediction = model.predict(sample_scaled)

    predicted_index = np.argmax(prediction)

    confidence = np.max(prediction) * 100

    predicted_class = label_encoder.inverse_transform([predicted_index])[0]


    if predicted_class.lower() == "benign":

        result = "✓ Benign Process"

    else:

        result = f"⚠ Malware Detected: {predicted_class}"


    print(result, f"(Confidence: {confidence:.2f}%)")

    time.sleep(1)