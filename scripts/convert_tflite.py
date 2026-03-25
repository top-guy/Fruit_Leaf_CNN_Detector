"""
Script 6 – Convert saved Keras model to TensorFlow Lite format.

Usage:
    python scripts/convert_tflite.py

Output:
    mobile/fruit_leaf_model.tflite
"""

import sys, os

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import tensorflow as tf
tf.get_logger().setLevel('ERROR')

from config import MODEL_DIR

MOBILE_DIR = os.path.join(os.path.dirname(__file__), "..", "mobile")


def convert():
    os.makedirs(MOBILE_DIR, exist_ok=True)

    # Load the best Keras model
    model_path = os.path.join(MODEL_DIR, "best_model.keras")
    if not os.path.exists(model_path):
        model_path = os.path.join(MODEL_DIR, "final_model.keras")

    print(f"[INFO] Loading model from {model_path}")
    model = tf.keras.models.load_model(model_path)

    # Convert to TFLite
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]  # Quantize for smaller size
    tflite_model = converter.convert()

    # Save
    tflite_path = os.path.join(MOBILE_DIR, "fruit_leaf_model.tflite")
    with open(tflite_path, "wb") as f:
        f.write(tflite_model)

    size_mb = os.path.getsize(tflite_path) / (1024 * 1024)
    print(f"[DONE] TFLite model saved to {tflite_path}  ({size_mb:.2f} MB)")


if __name__ == "__main__":
    convert()
