"""
Script 5 – Evaluate the trained model and generate reports.

Usage:
    python scripts/evaluate.py

Outputs:
    - Classification report (printed + saved as text file)
    - Confusion matrix heatmap (saved as PNG)
    - Training history plots (accuracy & loss curves, saved as PNG)
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
import tensorflow as tf
from config import MODEL_DIR, CLASS_NAMES, LOG_DIR
from scripts.preprocess import get_datasets


def evaluate():
    # ── 1. Load the best model ──────────────────────────────────────────────
    model_path = os.path.join(MODEL_DIR, "best_model.keras")
    if not os.path.exists(model_path):
        model_path = os.path.join(MODEL_DIR, "final_model.keras")

    print(f"[INFO] Loading model from {model_path}")
    model = tf.keras.models.load_model(model_path)

    # ── 2. Load test data ───────────────────────────────────────────────────
    _, _, test_ds = get_datasets()

    # ── 3. Generate predictions ─────────────────────────────────────────────
    y_true = []
    y_pred = []

    for images, labels in test_ds:
        predictions = model.predict(images, verbose=0)
        y_pred.extend(np.argmax(predictions, axis=1))
        y_true.extend(np.argmax(labels.numpy(), axis=1))

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    # ── 4. Classification Report ────────────────────────────────────────────
    report = classification_report(y_true, y_pred, target_names=CLASS_NAMES)
    print("\n" + "=" * 60)
    print("  CLASSIFICATION REPORT")
    print("=" * 60)
    print(report)

    report_path = os.path.join(LOG_DIR, "classification_report.txt")
    with open(report_path, "w") as f:
        f.write(report)
    print(f"[SAVED] {report_path}")

    # ── 5. Confusion Matrix ─────────────────────────────────────────────────
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(12, 10))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
    )
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Confusion Matrix – Fruit & Leaf Detection")
    plt.tight_layout()

    cm_path = os.path.join(LOG_DIR, "confusion_matrix.png")
    plt.savefig(cm_path, dpi=150)
    plt.close()
    print(f"[SAVED] {cm_path}")

    # ── 6. Overall accuracy ─────────────────────────────────────────────────
    accuracy = np.sum(y_true == y_pred) / len(y_true) * 100
    print(f"\n[RESULT] Test Accuracy: {accuracy:.2f}%")


if __name__ == "__main__":
    evaluate()
