import os
import sqlite3
import joblib
import librosa
import numpy as np
import torch
from spectral.ml_predict import predict_from_file, predict_from_features
from report_generator import generate_lab_report
from lab_network.lab_matcher import find_best_lab
from flask import Flask, render_template, request, redirect, url_for, session, send_from_directory, flash
from functools import wraps
from tensorflow import keras
from PIL import Image
import joblib
from blockchain.blockchain import create_block, verify_chain
from public_report_generator import generate_public_report
# ===== NLP IMPORTS =====
from nlp.nlp_model import predict_text, analyze_image
from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification

from functools import wraps



def login_required(role):

    def decorator(f):

        @wraps(f)
        def wrapper(*args, **kwargs):

            if "role" not in session:
                return redirect(url_for("login"))

            if session["role"] != role:
                return "Unauthorized Access"

            return f(*args, **kwargs)

        return wrapper

    return decorator

def save_lab_result(food, method, result, location="Kochi"):

    conn = sqlite3.connect("database.db")
    cursor = conn.cursor()

    cursor.execute("""
        INSERT INTO lab_results (food, method, result, location)
        VALUES (?, ?, ?, ?)
    """, (food, method, result, location))

    conn.commit()
    conn.close()

    # Add result to blockchain
    block = create_block({
        "food": food,
        "method": method,
        "result": result
    })

    print("Blockchain block created:", block["index"])
# =====================================================
# APP CONFIG
# =====================================================
app = Flask(__name__)
app.secret_key = "your_secret_key_here"

UPLOAD_FOLDER = "uploads"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# =====================================================
# LOAD IMAGE MODEL
# =====================================================
try:
    model = keras.models.load_model("models/final_model_v2.keras")
    print("✅ Image model loaded")
except Exception as e:
    print("❌ Image model not loaded:", e)
    model = None

# =====================================================
# LOAD AUDIO MODEL
# =====================================================
try:
    audio_model = joblib.load("models/audio_mfcc_svm.pkl")
    audio_label_encoder = joblib.load("models/audio_label_encoder.pkl")
    print("✅ Audio model loaded")
except Exception as e:
    print("❌ Audio model not loaded:", e)
    audio_model = None
    audio_label_encoder = None

# =====================================================
# LOAD NLP MODEL
# =====================================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

try:
    tokenizer_nlp = DistilBertTokenizerFast.from_pretrained("models/nlp_model")
    nlp_model = DistilBertForSequenceClassification.from_pretrained(
        "models/nlp_model"
    ).to(device)
    nlp_model.eval()
    print("✅ NLP model loaded")
except Exception as e:
    print("❌ NLP model not loaded:", e)
    nlp_model = None
    tokenizer_nlp = None

# =====================================================
# STATIC FILE SERVING
# =====================================================
@app.route("/uploads/<filename>")
def uploaded_file(filename):
    return send_from_directory(app.config["UPLOAD_FOLDER"], filename)

# =====================================================
# ROUTES
# =====================================================
@app.route("/")
def home():
    return render_template("index.html")

# =====================================================
# LOGIN SYSTEM
# =====================================================

@app.route("/login", methods=["GET","POST"])
def login():

    if request.method == "POST":

        username = request.form.get("username")
        password = request.form.get("password")
        role = request.form.get("role")

        conn = sqlite3.connect("database.db")
        cursor = conn.cursor()

        cursor.execute(
            "SELECT * FROM users WHERE username=? AND password=? AND role=?",
            (username, password, role)
        )

        user = cursor.fetchone()
        conn.close()

        if user:

            session["user_id"] = user[0]
            session["username"] = user[2]
            session["role"] = user[4]

            if role == "public":
                return redirect(url_for("public_dashboard"))

            elif role == "lab":
                return redirect(url_for("lab_dashboard"))

            elif role == "officer":
                return redirect(url_for("officer_dashboard"))

        else:
            return "Invalid Login"

    return render_template("login.html")


@app.route("/public_dashboard")
@login_required("public")
def public_dashboard():
    return render_template("public_dashboard.html")



@app.route("/upload_image")
def upload_image():
    return render_template("upload_image.html")

@app.route("/upload_audio")
def upload_audio():
    return render_template("upload_audio.html")

@app.route("/upload_ingredients")
def upload_ingredients():
    return render_template("upload_ingredients.html")

@app.route("/combined_analysis")
def combined_analysis():
    return render_template("combined_analysis.html")

@app.route("/previous_reports")
def previous_reports():

    conn = sqlite3.connect("database.db")
    cursor = conn.cursor()

    cursor.execute("""
    SELECT id, food, method, result, location, timestamp
    FROM lab_results
    ORDER BY id DESC
    """)

    reports = cursor.fetchall()

    conn.close()

    return render_template("previous_reports.html", reports=reports)

@app.route("/request_lab_check", methods=["POST"])
def request_lab_check():

    if "user_id" not in session:
        return redirect(url_for("login"))

    user_id = session["user_id"]
    food_name = request.form["food_name"]
    prediction = request.form["prediction"]

    conn = sqlite3.connect("database.db")
    cursor = conn.cursor()

    cursor.execute("""
        INSERT INTO lab_requests (user_id, food_name, prediction)
        VALUES (?, ?, ?)
    """, (user_id, food_name, prediction))

    conn.commit()
    conn.close()

    flash("Lab verification request sent successfully!", "success")

    return redirect(url_for("public_dashboard"))

# =====================================================
# CORE PREDICTION ROUTE (NO FUSION)
# =====================================================
@app.route("/check_adulteration", methods=["POST"])
def check_adulteration():
    check_type = request.form.get("check_type")

    # 🔄 Clear previous results to prevent leakage
    for key in [
        "image_result", "image_risk_score",
        "audio_result", "audio_risk_score",
        "nlp_label", "nlp_confidence",
        "ingredients_risk", "llm_explanation"
    ]:
        session.pop(key, None)

    # ================= IMAGE =================
    if check_type == "image":
        file = request.files.get("food_image")
        if not file or file.filename == "":
            return redirect(url_for("show_result"))

        filepath = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
        file.save(filepath)

        if model:
            img = Image.open(filepath).convert("RGB")
            img = img.resize((224, 224))

            img_array = np.array(img)
            img_array = np.expand_dims(img_array, axis=0)

            prediction = model.predict(img_array)
            score = float(prediction[0][0])

            if score <= 0.5:
                label = "adulterated"
                confidence = 1 - score
            elif score >= 0.6:
                label = "pure"
                confidence = score
            else:
                label = "unsure"
                confidence = 0.5

            session["image_result"] = {
                "label": label,
                "confidence": confidence
            }

    # ================= AUDIO =================
    elif check_type == "audio":
        file = request.files.get("audio_sample")
        if not file or file.filename == "":
            return redirect(url_for("show_result"))

        filepath = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
        file.save(filepath)

        if audio_model:
            y, sr = librosa.load(filepath, sr=16000, mono=True, duration=3)
            mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)
            mfcc_mean = np.mean(mfcc.T, axis=0).reshape(1, -1)

            pred = audio_model.predict(mfcc_mean)[0]
            label = audio_label_encoder.inverse_transform([pred])[0]

            confidence = 0.9 if label.lower() == "adulterated" else 0.2

            session["audio_result"] = {
                "label": label,
                "confidence": confidence
            }

    # ================= NLP / OCR =================
    elif check_type == "ingredients":
        text = request.form.get("ingredients_text", "")
        image = request.files.get("ingredients_photo")

        if text and nlp_model:
            label = predict_text(text, nlp_model, tokenizer_nlp)
            session["nlp_label"] = label
            session["nlp_confidence"] = 0.6

        elif image and nlp_model:
            filepath = os.path.join(app.config["UPLOAD_FOLDER"], image.filename)
            image.save(filepath)

            result = analyze_image(filepath, nlp_model, tokenizer_nlp)

            session["nlp_label"] = result["label"]
            session["nlp_confidence"] = result["confidence"]
            session["ingredients_risk"] = result["ingredients_risk"]
            session["llm_explanation"] = result["llm_explanation"]

    return redirect(url_for("show_result"))
@app.route("/check_method")
def check_method():
    return render_template("select_method.html")

# =====================================================
# RESULT PAGE
# =====================================================
@app.route("/result")
def show_result():
    return render_template("prediction_result.html")

# =====================================================
# REVIEW
# =====================================================
@app.route("/review_form")
def review_form():
    return render_template("review_form.html")

@app.route("/submit_review", methods=["POST"])
def submit_review():
    session["review"] = request.form.get("review")
    return redirect(url_for("report_summary"))

@app.route("/report_summary")
def report_summary():

    food = "Food Sample"

    image_result = session.get("image_result", {}).get("label", "Not Tested")
    audio_result = session.get("audio_result", {}).get("label", "Not Tested")
    nlp_result = session.get("nlp_label", "Not Tested")

    report_file = generate_public_report(
        food,
        image_result,
        audio_result,
        nlp_result
    )

    return render_template(
        "report_summary.html",
        image_result=image_result,
        audio_result=audio_result,
        nlp_result=nlp_result,
        report_file=report_file
    )

# =====================================================
# LAB & OFFICER
# =====================================================



@app.route("/lab_dashboard")
def lab_dashboard():

    conn = sqlite3.connect("database.db")
    cursor = conn.cursor()

    cursor.execute("SELECT * FROM lab_requests WHERE status='Pending'")
    pending_requests = cursor.fetchall()

    conn.close()

    # Get matched labs from session if user searched
    matched_labs = session.pop("matched_labs", None)

    # For now active tests can be empty
    active_tests = []

    return render_template(
        "lab_dashboard.html",
        pending_requests=pending_requests,
        active_tests=active_tests,
        matched_labs=matched_labs
    )

@app.route("/accept_lab_request/<int:req_id>")
def accept_lab_request(req_id):

    conn = sqlite3.connect("database.db")
    cursor = conn.cursor()

    cursor.execute("""
        UPDATE lab_requests
        SET status='Accepted'
        WHERE id=?
    """, (req_id,))

    conn.commit()
    conn.close()

    return redirect(url_for("lab_dashboard"))

# =====================================================
# LAB SPECTRAL PAGE
# =====================================================
@app.route("/lab_spectral_page")
def lab_spectral_page():
    return render_template("lab_spectral_page.html")


# =====================================================
# SPECTRAL AI ANALYSIS
# =====================================================

from spectral.llm_ai import llm_rag_predict
import pandas as pd
import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import uuid


@app.route("/analyze_spectral", methods=["POST"])
def analyze_spectral():

    food = request.form.get("food")
    file = request.files.get("spectral_file")

    if file and file.filename != "":
        filepath = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
        file.save(filepath)

        # ===============================
        # AI Prediction
        # ===============================
        label = predict_from_file(filepath)

        # ===============================
        # Save result to database
        # ===============================
        save_lab_result(food, "spectral", label)

        # ===============================
        # Generate PDF Report
        # ===============================
        report_file = generate_lab_report(food, "Spectral Analysis", label)

        # ===============================
        # Read spectrum for graph
        # ===============================
        df = pd.read_csv(filepath)

        if df.shape[1] == 1025:
            df = df.iloc[:, 1:]

        spectrum = df.iloc[0].values
        wavelengths = range(len(spectrum))

        # ===============================
        # Generate graph
        # ===============================
        graph_filename = f"spectrum_{uuid.uuid4().hex}.png"
        graph_path = os.path.join("static", graph_filename)

        plt.figure(figsize=(10,4))
        plt.plot(wavelengths, spectrum)
        plt.title("Spectral Signature")
        plt.xlabel("Wavelength Index")
        plt.ylabel("Intensity")
        plt.tight_layout()
        plt.savefig(graph_path)
        plt.close()

    else:
        label = "No File Uploaded"
        graph_filename = None
        report_file = None

    return render_template(
        "lab_spectral_result.html",
        label=label,
        food=food,
        graph=graph_filename,
        report=report_file
    )
#===========
# LOAD ENOSE MODEL
# =========================
# =========================
# LOAD ENOSE MODEL
# =========================

try:
    enose_model = joblib.load("models/enose_model.pkl")
    enose_scaler = joblib.load("models/enose_scaler.pkl")
    enose_food_encoder = joblib.load("models/enose_food_encoder.pkl")

    print("✅ E-Nose model loaded")

except Exception as e:

    print("❌ E-Nose model not loaded:", e)
    enose_model = None

# =====================================================
# ENOSE ANALYSIS
# =====================================================
@app.route("/analyze_enose", methods=["POST"])
def analyze_enose():

    if not enose_model:
        return "E-Nose model not loaded"

    food = request.form.get("food")

    # Get sensor values
    mq2 = float(request.form.get("mq2", 0))
    mq3 = float(request.form.get("mq3", 0))
    mq4 = float(request.form.get("mq4", 0))
    mq5 = float(request.form.get("mq5", 0))
    mq6 = float(request.form.get("mq6", 0))
    mq8 = float(request.form.get("mq8", 0))
    mq135 = float(request.form.get("mq135", 0))
    mq138 = float(request.form.get("mq138", 0))
    temperature = float(request.form.get("temperature", 25))
    humidity = float(request.form.get("humidity", 50))

    # Encode food
    food_encoded = enose_food_encoder.transform([food])[0]

    features = [[
        mq2, mq3, mq4, mq5, mq6,
        mq8, mq135, mq138,
        temperature, humidity,
        food_encoded
    ]]

    # Scale features
    features_scaled = enose_scaler.transform(features)

    # Predict
    prediction = enose_model.predict(features_scaled)

    # Convert prediction to label
    if prediction[0] == 0:
        label = "Pure"
    else:
        label = "Adulterated"

    # Save result
    save_lab_result(food, "enose", label)

    return render_template(
        "lab_enose_result.html",
        label=label,
        food=food
    )
# =====================================================
# LAB: SUBMIT COMPREHENSIVE RESULTS
# =====================================================
@app.route("/submit_comprehensive_lab_results", methods=["POST"])
def submit_comprehensive_lab_results():

    test_id = request.form.get("test_id")
    test_type = request.form.get("test_type")
    results_summary = request.form.get("results_summary")
    health_impact = request.form.get("health_impact")
    adulteration_status = request.form.get("adulteration_status")

    print("LAB RESULT SUBMITTED")
    print("Test ID:", test_id)
    print("Type:", test_type)
    print("Summary:", results_summary)
    print("Health:", health_impact)
    print("Status:", adulteration_status)

    session["lab_message"] = "Lab analysis submitted successfully."

    return redirect(url_for("lab_dashboard"))

# =====================================================
# LAB RESULTS HISTORY
# =====================================================



@app.route("/lab_results_history")
def lab_results_history():

    conn = sqlite3.connect("database.db")
    cursor = conn.cursor()

    cursor.execute("SELECT * FROM lab_results ORDER BY id DESC")
    results = cursor.fetchall()

    conn.close()

    return render_template("lab_results_history.html", results=results)


#============================================
#.   FIND EXTERNAL LABS
#=============================================

@app.route("/find_external_lab", methods=["POST"])
def find_external_lab():

    device = request.form["device"]
    state = request.form["state"]

    labs = pd.read_excel("fssai_contact_with_devices.xlsx")

    result = labs[
    (labs["State"].str.lower() == state.lower()) &
    (labs[device] == "Yes")
    ]

    matched_labs = []

    for _, row in result.iterrows():
        matched_labs.append({
            "lab_name": row["Lab Name"],
            "state": row["State"],
            "contact_person": row["Contact Person"],
            "phone": row["Phone"],
            "email": row["Email"]
        })

    session["matched_labs"] = matched_labs

    return redirect(url_for("lab_dashboard") + "#lab-network")

# =====================================================
# OFFICER DASHBOARD
# =====================================================
@app.route("/officer_dashboard")
def officer_dashboard():

    conn = sqlite3.connect("database.db")
    cursor = conn.cursor()

    cursor.execute("""
    SELECT id, food, method, result, timestamp, location
    FROM lab_results
    ORDER BY id DESC
    """)

    results = cursor.fetchall()

    # --------- Statistics ----------
    total_tests = len(results)
    adulterated = len([r for r in results if "adulterated" in r[3].lower()])
    pure = total_tests - adulterated

    # --------- City ranking ----------
    city_counts = {}

    for r in results:
        city = r[5]
        city_counts[city] = city_counts.get(city, 0) + 1

    conn.close()

    return render_template(
        "officer_dashboard.html",
        results=results,
        total_tests=total_tests,
        adulterated=adulterated,
        pure=pure,
        city_counts=city_counts
    )
# =====================================================
# FOOD ADULTERATION MAP
# =====================================================
@app.route("/food_map")
def food_map():

    conn = sqlite3.connect("database.db")
    cursor = conn.cursor()

    cursor.execute("SELECT food, result, location FROM lab_results")
    results = cursor.fetchall()

    conn.close()

    return render_template("food_map.html", results=results)



@app.route("/verify_blockchain")
def verify_blockchain():

    valid = verify_chain()

    if valid:
        message = "Blockchain Integrity Verified ✅"
    else:
        message = "⚠ Blockchain Tampering Detected"

    return render_template(
        "blockchain_status.html",
        message=message
    )


@app.route("/verify_block/<int:test_id>")
def verify_block(test_id):

    from blockchain.blockchain import load_chain, calculate_hash

    chain = load_chain()

    for block in chain:

        recalculated_hash = calculate_hash({
            "index": block["index"],
            "timestamp": block["timestamp"],
            "data": block["data"],
            "previous_hash": block["previous_hash"]
        })

        if block["hash"] != recalculated_hash:
            message = "⚠ Blockchain Tampering Detected"
            break
    else:
        message = f"Blockchain Record for Test {test_id} Verified ✅"

    return render_template(
        "blockchain_status.html",
        message=message
    )

# ====================================================
# LOGOUT
# ====================================================


@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))


# =====================================================
# RUN
# =====================================================
if __name__ == "__main__":
    app.run(debug=True)
