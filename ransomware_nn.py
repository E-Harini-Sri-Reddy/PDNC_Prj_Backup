import os
import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import classification_report
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, Input
from tensorflow.keras.callbacks import EarlyStopping

os.makedirs("models", exist_ok=True)

# Load Dataset
data = pd.read_csv("datasets/Obfuscated-MalMem2022.csv")

# ---------------------------------------------------------
# FIX: Clean the Category names to prevent "Thousands of Classes" error
# This turns "Ransomware-GandCrab-10" into just "Ransomware"
# ---------------------------------------------------------
def clean_category(cat):
    if 'Benign' in cat: return 'Benign'
    if 'Ransomware' in cat: return 'Ransomware'
    if 'Spyware' in cat: return 'Spyware'
    if 'Trojan' in cat: return 'Trojan'
    return 'Malware'

data['Category'] = data['Category'].apply(clean_category)
print("Unique Categories after cleaning:", data['Category'].unique())

# Encode Category (Target)
cat_encoder = LabelEncoder()
data['Category_Encoded'] = cat_encoder.fit_transform(data['Category'])
joblib.dump(cat_encoder, "models/category_encoder.pkl")

# Split Features / Target
X = data.drop(["Class", "Category", "Category_Encoded"], axis=1)
y = data["Category_Encoded"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Feature Scaling
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
joblib.dump(scaler, "models/scaler.pkl")

# -------------------------
# Neural Network Model
# -------------------------
num_classes = len(cat_encoder.classes_)

model = Sequential([
    Input(shape=(X_train.shape[1],)), # Using Input(shape) to avoid the UserWarning
    Dense(128, activation='relu'),
    Dropout(0.3),
    Dense(64, activation='relu'),
    Dropout(0.3),
    Dense(32, activation='relu'),
    Dense(num_classes, activation='softmax')
])

model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

early_stop = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)

print("\nStarting Training...")
model.fit(X_train, y_train, epochs=25, batch_size=128, 
          validation_split=0.2, callbacks=[early_stop], verbose=1)

# Save
model.save("models/ransomware_model.keras")
print("\nModel saved successfully!")

# Evaluation
y_pred_probs = model.predict(X_test)
y_pred = np.argmax(y_pred_probs, axis=1)

print("\nClassification Report:\n")
# Filter target names to only include classes present in the test set to avoid errors
present_labels = np.unique(np.concatenate((y_test, y_pred)))
target_names = [cat_encoder.classes_[i] for i in present_labels]

print(classification_report(y_test, y_pred, target_names=target_names))