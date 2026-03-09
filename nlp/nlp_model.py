import pytesseract

pytesseract.pytesseract.tesseract_cmd = "/opt/homebrew/bin/tesseract"
from rag.gemini_explainer import generate_llm_explanation

import os
import re
import torch
import pandas as pd

from transformers import (
    DistilBertTokenizerFast,
    DistilBertForSequenceClassification
)
from torch.utils.data import Dataset, DataLoader

import json

import os



# =====================
# RAG: Load Food Knowledge
# =====================
KNOWLEDGE_PATH = "rag/food_knowledge.json"

def load_food_knowledge():
    try:
        with open(KNOWLEDGE_PATH, "r") as f:
            return json.load(f)
    except Exception as e:
        print("Food knowledge load error:", e)
        return {}

FOOD_KNOWLEDGE = load_food_knowledge()

def retrieve_food_knowledge(extracted_text):
    text_lower = extracted_text.lower()
    matches = []

    for key, info in FOOD_KNOWLEDGE.items():
        if key.lower() in text_lower:
            matches.append({
                "code": key,
                "name": info.get("name", key),
                "type": info.get("type"),
                "risk_level": info.get("risk_level"),
                "description": info.get("description"),
                "regulatory_status": info.get("regulatory_status")
            })

    return matches




# =====================
# CONFIG
# =====================
MODEL_PATH = "models/nlp_model"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# KNOWLEDGE_PATH = "rag/food_knowledge.json"


INGREDIENT_RISK_MAP = {
    # Low risk (common, safe)
    "wheat flour": "Low",
    "oat flour": "Low",
    "salt": "Low",
    "spices": "Low",

    # Moderate risk (processed additives)
    "thickener": "Moderate",
    "emulsifier": "Moderate",
    "stabilizer": "Moderate",
    "flavour enhancer": "Moderate",
    "yeast extract": "Moderate",
    "acidity regulator": "Moderate",
    "nature identical": "Moderate",

    # Higher concern if frequent
    "palm oil": "High",
    "preservative": "High",
    "artificial flavor": "High"
}


# =====================
# KEYWORD FALLBACK
# =====================
ADULTERATED_KEYWORDS = [
    "bitter", "detergent", "soap", "stones", "sand", "spoiled",
    "rotten", "chemical", "fake", "mixed", "adulterated",
    "dirty", "fungus", "mold", "worms", "insects",
    "smells bad", "bad smell", "off taste"
]

SAFE_KEYWORDS = [
    "fresh", "clean", "pure", "normal", "sweet", "good",
    "healthy", "natural", "safe", "fine", "tasty", "okay"
]
PROCESSED_KEYWORDS = [
    "enriched",
    "niacin",
    "riboflavin",
    "folic acid",
    "mononitrate",
    "leavening",
    "baking soda",
    "dough conditioner",
    "natural flavor",
    "emulsifier",
    "stabilizer",
    "fortified",
    "preservative"
]




# =====================
# DATASET CLASS
# =====================
class FoodDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len=128):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        enc = self.tokenizer(
            self.texts[idx],
            truncation=True,
            padding="max_length",
            max_length=self.max_len,
            return_tensors="pt"
        )
        return {
            "input_ids": enc["input_ids"].squeeze(),
            "attention_mask": enc["attention_mask"].squeeze(),
            "labels": torch.tensor(self.labels[idx], dtype=torch.long)
        }

# =====================
# TRAIN NLP MODEL
# =====================
def train_model():
    df = pd.read_csv("nlp/data/dataset.csv")

    texts = df["text"].tolist()
    labels = [1 if x.lower() == "adulterated" else 0 for x in df["label"]]

    tokenizer = DistilBertTokenizerFast.from_pretrained(
        "distilbert-base-uncased"
    )
    model = DistilBertForSequenceClassification.from_pretrained(
        "distilbert-base-uncased",
        num_labels=2
    ).to(DEVICE)

    dataset = FoodDataset(texts, labels, tokenizer)
    loader = DataLoader(dataset, batch_size=4, shuffle=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)

    model.train()
    for epoch in range(5):
        total_loss = 0
        for batch in loader:
            batch = {k: v.to(DEVICE) for k, v in batch.items()}
            optimizer.zero_grad()
            output = model(**batch)
            loss = output.loss
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        print(f"Epoch {epoch+1} | Loss: {total_loss/len(loader):.4f}")

    os.makedirs(MODEL_PATH, exist_ok=True)
    model.save_pretrained(MODEL_PATH)
    tokenizer.save_pretrained(MODEL_PATH)

    print("✅ NLP model trained and saved")

# =====================
# TEXT PREDICTION
# =====================
def predict_text(text, model=None, tokenizer=None):
    text_lower = text.lower()

    ADULTERATED_KEYWORDS = [
        "detergent", "soap", "sand", "stones", "fungus", "mold",
        "worms", "insects", "rotten", "spoiled", "bad smell",
        "chemical smell", "bitter taste"
    ]

    PROCESSED_KEYWORDS = [
        "thickener", "emulsifier", "stabilizer", "flavour enhancer",
        "acidity regulator", "preservative", "fortified", "enriched",
        "nature identical", "yeast extract"
    ]

    SAFE_KEYWORDS = [
        "fresh", "pure", "natural", "organic", "homemade"
    ]

    # 1️⃣ REAL ADULTERATION
    for word in ADULTERATED_KEYWORDS:
        if word in text_lower:
            return "adulterated"

    # 2️⃣ PROCESSED FOOD
    for word in PROCESSED_KEYWORDS:
        if word in text_lower:
            return "processed"

    # 3️⃣ SAFE
    for word in SAFE_KEYWORDS:
        if word in text_lower:
            return "safe"

    # 4️⃣ MODEL FALLBACK (optional)
    if model is not None and tokenizer is not None:
        inputs = tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=128
        ).to(DEVICE)

        model.eval()
        with torch.no_grad():
            outputs = model(**inputs)

        prediction = torch.argmax(outputs.logits).item()
        return "adulterated" if prediction == 1 else "safe"

    return "unknown"



def extract_ingredient_risks(text):
    text_lower = text.lower()
    found = {}

    for ingredient, risk in INGREDIENT_RISK_MAP.items():
        if ingredient in text_lower:
            found[ingredient] = risk

    return found


# =====================
# OCR SAFE IMPORT
# =====================
try:
    import cv2
    import pytesseract
except ImportError:
    cv2 = None
    pytesseract = None

# =====================
# OCR FUNCTION
# =====================
def extract_text_from_image(image_path):
    if cv2 is None or pytesseract is None:
        return ""

    img = cv2.imread(image_path)
    if img is None:
        return ""

    # 1️⃣ Resize (increase text size)
    img = cv2.resize(img, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)

    # 2️⃣ Convert to grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # 3️⃣ Noise removal
    gray = cv2.medianBlur(gray, 3)

    # 4️⃣ Increase contrast (Adaptive threshold)
    thresh = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,
        2
    )

    # 5️⃣ OCR config (VERY IMPORTANT)
    custom_config = r"--oem 3 --psm 6"

    text = pytesseract.image_to_string(thresh, config=custom_config)

    # 6️⃣ Cleanup
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"[^a-zA-Z0-9,().%-]", " ", text)

    return text.strip()


# =====================
# OCR + NLP PIPELINE
# =====================

def analyze_image(image_path, model=None, tokenizer=None):
    extracted_text = extract_text_from_image(image_path)

    if not extracted_text:
        return {
            "label": "unknown",
            "confidence": 0.0,
            "reason": "No readable text detected on the label.",
            "warning": None,
            "ingredients_risk": {},
            "llm_explanation": None,
            "extracted_text": ""
        }

    # 1️⃣ Classification
    label = predict_text(extracted_text, model, tokenizer)

    # 2️⃣ Ingredient risk breakdown
    ingredient_risks = extract_ingredient_risks(extracted_text)

    # 3️⃣ RAG retrieval
    rag_matches = retrieve_food_knowledge(extracted_text)

    # 4️⃣ LLM explanation (ONLY once)
    llm_explanation = None
    if rag_matches:
        llm_explanation = generate_llm_explanation(label, rag_matches)

    # 5️⃣ Confidence & warning
    if label == "adulterated":
        confidence = 0.95
        reason = "Indicators of possible contamination detected."
        warning = "⚠ Avoid consumption. Lab testing recommended."

    elif label == "processed":
        confidence = 0.85
        reason = "Contains processed food additives."
        warning = (
            "⚠ Not recommended for frequent consumption.\n"
            "May not be suitable for children or pregnant women."
        )

    elif label == "safe":
        confidence = 0.75
        reason = "No high-risk ingredients detected."
        warning = None

    else:
        confidence = 0.4
        reason = "Unable to confidently classify."
        warning = "⚠ Manual verification recommended."

    return {
        "label": label,
        "confidence": confidence,
        "reason": reason,
        "warning": warning,
        "ingredients_risk": ingredient_risks,
        "llm_explanation": llm_explanation,
        "extracted_text": extracted_text
    }





# =====================
# MAIN (TRAIN ONLY)
# =====================
if __name__ == "__main__":
    train_model()
