import pandas as pd
import numpy as np
import joblib
from tensorflow.keras.models import load_model

print("Loading model...")

model = load_model("models/ransomware_model.keras")
scaler = joblib.load("models/scaler.pkl")
label_encoder = joblib.load("models/class_encoder.pkl")

# Load dataset
data = pd.read_csv("datasets/Obfuscated-MalMem2022.csv")

# Take 20 random samples
samples = data.sample(20)

print("\n----- Running Predictions on 20 Random Records -----\n")

for i, (_, sample) in enumerate(samples.iterrows(), start=1):

    # Actual label
    true_label = sample["Class"]

    # Prepare features
    sample_features = sample.drop(["Class", "Category"]).values.reshape(1, -1)
    sample_scaled = scaler.transform(sample_features)

    # Predict
    prediction_probs = model.predict(sample_scaled, verbose=0)

    predicted_index = np.argmax(prediction_probs)
    confidence = np.max(prediction_probs) * 100

    predicted_label = label_encoder.inverse_transform([predicted_index])[0]

    print(f"\nRecord {i}")
    print("Actual Class   :", true_label)
    print("Predicted Class:", predicted_label)
    print("Confidence     : %.2f%%" % confidence)

    print("\nClass Probabilities")
    for j, prob in enumerate(prediction_probs[0]):
        class_name = label_encoder.inverse_transform([j])[0]
        print(f"{class_name}: {prob*100:.2f}%")

    print("-" * 50)