import os
import numpy as np
import librosa
import joblib
from sklearn.svm import SVC
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

# =====================
# CONFIG
# =====================
AUDIO_DIR = "data/raw/audio"
SAMPLE_RATE = 16000
N_MFCC = 40

# =====================
# MFCC EXTRACTION
# =====================
def extract_mfcc(file_path):
    y, sr = librosa.load(file_path, sr=SAMPLE_RATE, mono=True, duration=3.0)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=N_MFCC)
    return np.mean(mfcc.T, axis=0)

# =====================
# LOAD DATA
# =====================
X = []
y = []

for label in ["pure", "adulterated"]:
    folder = os.path.join(AUDIO_DIR, label)
    for file in os.listdir(folder):
        if file.endswith(".wav"):
            path = os.path.join(folder, file)
            try:
                features = extract_mfcc(path)
                X.append(features)
                y.append(label)
            except Exception as e:
                print(f"Skipping {file}: {e}")

X = np.array(X)
y = np.array(y)

print(f"Total samples: {len(y)}")

# =====================
# ENCODE LABELS
# =====================
le = LabelEncoder()
y_encoded = le.fit_transform(y)

# =====================
# TRAIN-TEST SPLIT
# =====================
X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
)

# =====================
# TRAIN SVM (CLASS WEIGHT)
# =====================
model = SVC(
    kernel="linear",
    probability=True,
    class_weight="balanced"
)

model.fit(X_train, y_train)

# =====================
# EVALUATION
# =====================
y_pred = model.predict(X_test)

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(
    y_test, y_pred, target_names=le.classes_
))

# =====================
# SAVE MODEL
# =====================
os.makedirs("models", exist_ok=True)
joblib.dump(model, "models/audio_svm.pkl")
joblib.dump(le, "models/audio_label_encoder.pkl")

print("\n✅ Audio SVM model saved successfully")


import joblib

joblib.dump(model, "models/audio_mfcc_svm.pkl")
joblib.dump(le, "models/audio_label_encoder.pkl")

print("✅ Audio SVM model and label encoder saved")

