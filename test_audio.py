import joblib
import librosa
import numpy as np

def extract_mfcc(file_path):
    y, sr = librosa.load(file_path, sr=16000, mono=True, duration=3.0)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)
    return np.mean(mfcc.T, axis=0)

model = joblib.load("models/audio_svm.pkl")
le = joblib.load("models/audio_label_encoder.pkl")

test_file = "data/raw/audio/adulterated/322622__royaltyfreesounds__pouring-water (1).wav"

features = extract_mfcc(test_file).reshape(1, -1)
pred = model.predict(features)
prob = model.predict_proba(features)

print("Prediction:", le.inverse_transform(pred)[0])
print("Confidence:", np.max(prob))

