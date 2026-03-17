import os
import pandas as pd
import numpy as np
import joblib
import time
import warnings

# Suppress background noise for a clean "Live" look
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3' 
warnings.filterwarnings("ignore", category=UserWarning)

from tensorflow.keras.models import load_model

print("="*45)
print("🛡️  INITIALIZING REAL-TIME MEMORY MONITOR")
print("="*45)
print("Loading AI Model...")

# Load our updated category-based model and tools
model = load_model("models/ransomware_model.keras")
scaler = joblib.load("models/scaler.pkl")
cat_encoder = joblib.load("models/category_encoder.pkl")

# Load dataset to simulate incoming memory snapshots
data = pd.read_csv("datasets/Obfuscated-MalMem2022.csv")
features_df = data.drop(["Class", "Category"], axis=1)

print("System Status: ACTIVE")
print("Monitoring process memory for threats...\n")
print(f"{'TIMESTAMP':<15} | {'STATUS':<18}  | {'CONFIDENCE':<10}")
print("-" * 50)

try:
    # Simulating a continuous loop (run 20 times)
    for i in range(20):
        # 1. Grab a random memory snapshot (simulating a live process)
        sample = features_df.sample(1)
        
        # 2. Preprocess
        sample_scaled = scaler.transform(sample)

        # 3. AI Inference
        prediction_probs = model.predict(sample_scaled, verbose=0)[0]
        pred_idx = np.argmax(prediction_probs)
        confidence = prediction_probs[pred_idx] * 100
        
        # 4. Get Category Name
        predicted_cat = cat_encoder.classes_[pred_idx]
        timestamp = time.strftime("%H:%M:%S")

        # 5. Logic: Determine if it's a threat
        if predicted_cat == "Benign":
            status_msg = "✅ SAFE"
        else:
            status_msg = f"🚨 {predicted_cat.upper()}"

        # 6. Display result
        print(f"{timestamp:<15} | {status_msg:<18} | {confidence:>8.2f}%")

        # Pause for 1.5 seconds to simulate real-time monitoring
        time.sleep(1.5)

except KeyboardInterrupt:
    print("\n\nMonitor stopped by user.")

print("-" * 50)
print("Monitoring Session Ended.")