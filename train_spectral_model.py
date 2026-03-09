import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import LabelEncoder

# ==============================
# LOAD DATASET
# ==============================
df = pd.read_excel("dataset/data.xlsx")

print("Dataset loaded successfully")
print("Shape:", df.shape)

# ==============================
# FIRST COLUMN = LABEL
# ==============================
label_column = df.columns[0]

y = df[label_column]

# Encode text labels → numbers
encoder = LabelEncoder()
y_encoded = encoder.fit_transform(y)

# ==============================
# REMAINING COLUMNS = SPECTRUM
# ==============================
X = df.drop(columns=[label_column])

print("Features shape:", X.shape)

# ==============================
# TRAIN TEST SPLIT
# ==============================
X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=0.2, random_state=42
)

# ==============================
# TRAIN MODEL
# ==============================
model = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit(X_train, y_train)

# ==============================
# EVALUATE
# ==============================
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print(f"Model Accuracy: {accuracy:.4f}")

# ==============================
# SAVE MODEL + ENCODER
# ==============================
joblib.dump(model, "models/spectral_model.pkl")
joblib.dump(encoder, "models/spectral_label_encoder.pkl")

print("✅ Spectral ML model saved successfully")
