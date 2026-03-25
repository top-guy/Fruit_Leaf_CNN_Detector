"""
Flask Web Application – Fruit & Leaf Detection

Usage:
    python webapp/app.py

Then open http://127.0.0.1:5000 in your browser.
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
from flask import Flask, render_template, request, jsonify
from werkzeug.utils import secure_filename
import tensorflow as tf
from config import MODEL_DIR, CLASS_NAMES, IMG_SIZE, UPLOAD_DIR

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16 MB max upload
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp"}

# ── Load model once at startup ──────────────────────────────────────────────
model = None

def load_model():
    global model
    model_path = os.path.join(MODEL_DIR, "best_model.keras")
    if not os.path.exists(model_path):
        model_path = os.path.join(MODEL_DIR, "final_model.keras")
    if os.path.exists(model_path):
        model = tf.keras.models.load_model(model_path)
        print(f"[INFO] Model loaded from {model_path}")
    else:
        print("[WARNING] No trained model found. Train the model first.")


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def predict_image(filepath):
    """Load an image, preprocess, and return prediction."""
    img = tf.keras.utils.load_img(filepath, target_size=IMG_SIZE)
    img_array = tf.keras.utils.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)

    predictions = model.predict(img_array, verbose=0)
    predicted_index = np.argmax(predictions[0])
    confidence = float(predictions[0][predicted_index]) * 100

    # Get top-3 predictions
    top3_indices = np.argsort(predictions[0])[::-1][:3]
    top3 = [
        {"class": CLASS_NAMES[i], "confidence": f"{float(predictions[0][i]) * 100:.1f}%"}
        for i in top3_indices
    ]

    return {
        "predicted_class": CLASS_NAMES[predicted_index],
        "confidence": f"{confidence:.1f}%",
        "top3": top3,
    }


# ── Routes ──────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    if model is None:
        return jsonify({"error": "Model not loaded. Train the model first."}), 500

    if "file" not in request.files:
        return jsonify({"error": "No file uploaded."}), 400

    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "No file selected."}), 400

    if not allowed_file(file.filename):
        return jsonify({"error": "File type not allowed. Use PNG, JPG, or WEBP."}), 400

    os.makedirs(UPLOAD_DIR, exist_ok=True)
    filename = secure_filename(file.filename)
    filepath = os.path.join(UPLOAD_DIR, filename)
    file.save(filepath)

    result = predict_image(filepath)
    result["image_url"] = f"/static/uploads/{filename}"
    return jsonify(result)


if __name__ == "__main__":
    load_model()
    app.run(debug=True, host="0.0.0.0", port=5000)
