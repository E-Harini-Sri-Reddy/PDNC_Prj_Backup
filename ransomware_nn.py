# ---------------------------------------------
# Ransomware Detection using Neural Networks
# Dataset: CIC-MalMem-2022
# ---------------------------------------------

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

# -------------------------
# Create folders if missing
# -------------------------

os.makedirs("models", exist_ok=True)
os.makedirs("plots", exist_ok=True)

# -------------------------
# Load Dataset
# -------------------------

data = pd.read_csv("datasets/Obfuscated-MalMem2022.csv")
print("Dataset Shape:", data.shape)

# -------------------------
# Encode Category column
# -------------------------

cat_encoder = LabelEncoder()
data['Category'] = cat_encoder.fit_transform(data['Category'])

# -------------------------
# Encode Class column
# -------------------------

class_encoder = LabelEncoder()
data['Class'] = class_encoder.fit_transform(data['Class'])

# Save encoder
joblib.dump(class_encoder, "models/class_encoder.pkl")

# -------------------------
# Split Features / Target
# -------------------------

X = data.drop(["Class", "Category"], axis=1)
y = data["Class"]

# -------------------------
# Train Test Split
# -------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# -------------------------
# Feature Scaling
# -------------------------

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

joblib.dump(scaler, "models/scaler.pkl")

# -------------------------
# Number of classes
# -------------------------

num_classes = len(np.unique(y))
print("Number of classes:", num_classes)

# -------------------------
# Neural Network Model
# -------------------------

model = Sequential()

model.add(Dense(128, activation='relu', input_dim=X_train.shape[1]))
model.add(Dropout(0.3))

model.add(Dense(64, activation='relu'))
model.add(Dropout(0.3))

model.add(Dense(32, activation='relu'))

model.add(Dense(num_classes, activation='softmax'))

# -------------------------
# Compile Model
# -------------------------

model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# -------------------------
# Early Stopping
# -------------------------

early_stop = EarlyStopping(
    monitor='val_loss',
    patience=5,
    restore_best_weights=True
)

# -------------------------
# Train Model
# -------------------------

history = model.fit(
    X_train,
    y_train,
    epochs=25,
    batch_size=128,
    validation_split=0.2,
    callbacks=[early_stop]
)

# -------------------------
# Evaluate Model
# -------------------------

loss, accuracy = model.evaluate(X_test, y_test)

print("\nTest Accuracy:", accuracy)

# -------------------------
# Save Model
# -------------------------

model.save("models/ransomware_model.keras")

print("Model saved successfully!")

# -------------------------
# Predictions
# -------------------------

predictions = model.predict(X_test)
y_pred = np.argmax(predictions, axis=1)

# -------------------------
# Classification Report
# -------------------------

print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

# -------------------------
# Confusion Matrix
# -------------------------

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(7,6))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")

plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.savefig("plots/confusion_matrix.png")
plt.show()

# -------------------------
# Accuracy Graph
# -------------------------

plt.plot(history.history['accuracy'])
plt.plot(history.history['val_accuracy'])

plt.title("Model Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend(["Train","Validation"])

plt.savefig("plots/accuracy.png")
plt.show()

# -------------------------
# ROC Curve (Binary only)
# -------------------------

if num_classes == 2:

    y_probs = predictions[:,1]

    fpr, tpr, _ = roc_curve(y_test, y_probs)

    roc_auc = auc(fpr, tpr)

    plt.figure()

    plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.4f}")
    plt.plot([0,1],[0,1],'--')

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")

    plt.legend()

    plt.savefig("plots/roc_curve.png")

    plt.show()

else:
    print("ROC curve skipped: multi-class classification detected.")

print("\nTraining pipeline completed.")