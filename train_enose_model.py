import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score

# =========================
# LOAD DATASET
# =========================
df = pd.read_csv("dataset/enose_food_spices_dataset_1200_rows.csv")

print("Dataset Loaded")
print("Shape:", df.shape)

# =========================
# ENCODE FOOD COLUMN
# =========================
food_encoder = LabelEncoder()
df["food_encoded"] = food_encoder.fit_transform(df["food"])

# =========================
# LABEL (PURE / ADULTERATED)
# =========================
y = df["label"]

# =========================
# SELECT FEATURES
# =========================
feature_columns = [
    "mq2","mq3","mq4","mq5","mq6",
    "mq8","mq135","mq138",
    "temperature","humidity",
    "food_encoded"
]

X = df[feature_columns]

# =========================
# SCALE SENSOR DATA
# =========================
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# =========================
# TRAIN TEST SPLIT
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

# =========================
# TRAIN RANDOM FOREST
# =========================
model = RandomForestClassifier(
    n_estimators=500,
    max_depth=12,
    random_state=42
)

model.fit(X_train, y_train)

# =========================
# EVALUATE
# =========================
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print(f"E-Nose Model Accuracy: {accuracy:.4f}")

# =========================
# SAVE MODEL + ENCODERS
# =========================
joblib.dump(model, "models/enose_model.pkl")
joblib.dump(food_encoder, "models/enose_food_encoder.pkl")
joblib.dump(scaler, "models/enose_scaler.pkl")

print("✅ E-Nose model saved successfully!")