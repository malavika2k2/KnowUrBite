import joblib
import numpy as np
import pandas as pd

# ===============================
# LOAD TRAINED MODEL + ENCODER
# ===============================
model = joblib.load("models/spectral_model.pkl")
encoder = joblib.load("models/spectral_label_encoder.pkl")


# ===============================
# PREDICT FROM CSV FILE
# ===============================
def predict_from_file(filepath):
    df = pd.read_csv(filepath)

    # If label column exists → drop it
    if df.shape[1] == 1025:
        df = df.iloc[:, 1:]

    prediction = model.predict(df)[0]
    label = encoder.inverse_transform([prediction])[0]

    return label


# ===============================
# PREDICT FROM MANUAL FEATURES
# ===============================
def predict_from_features(features):
    features = np.array(features).reshape(1, -1)

    prediction = model.predict(features)[0]
    label = encoder.inverse_transform([prediction])[0]

    return label
