"""
Script 4 – Train the CNN model.

Usage:
    python scripts/train.py

This will:
  1. Load the preprocessed datasets.
  2. Build the MobileNetV2-based model.
  3. Train (Phase 1 - feature extraction with frozen base).
  4. Fine-tune (Phase 2 - unfreeze top layers and train again).
  5. Save the best model to models/.
"""

import sys, os

# Suppress TF warnings BEFORE importing tensorflow
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import tensorflow as tf
tf.get_logger().setLevel('ERROR')

from config import (
    EPOCHS, FINE_TUNE_EPOCHS, FINE_TUNE_LR,
    FINE_TUNE_AT_LAYER, MODEL_DIR, LOG_DIR,
)
from scripts.preprocess import get_datasets
from scripts.model import build_model


def train():
    # ── 1. Load data ────────────────────────────────────────────────────────
    train_ds, val_ds, _ = get_datasets()

    # ── 2. Build model ──────────────────────────────────────────────────────
    model, base_model = build_model()

    # ── 3. Callbacks ────────────────────────────────────────────────────────
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(LOG_DIR, exist_ok=True)

    best_model_path = os.path.join(MODEL_DIR, "best_model.keras")

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy", patience=7, restore_best_weights=True
        ),
        tf.keras.callbacks.ModelCheckpoint(
            best_model_path, monitor="val_accuracy", save_best_only=True, verbose=1
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=3, min_lr=1e-7, verbose=1
        ),
    ]

    # ── 4. Phase 1 – Feature Extraction ─────────────────────────────────────
    print("\n" + "=" * 60)
    print("  PHASE 1: Feature Extraction (base frozen)")
    print("=" * 60)

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        callbacks=callbacks,
    )

    # ── 5. Phase 2 – Fine-Tuning ────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  PHASE 2: Fine-Tuning (unfreezing top layers)")
    print("=" * 60)

    base_model.trainable = True
    for layer in base_model.layers[:FINE_TUNE_AT_LAYER]:
        layer.trainable = False

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=FINE_TUNE_LR),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    total_epochs = EPOCHS + FINE_TUNE_EPOCHS

    history_fine = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=total_epochs,
        initial_epoch=len(history.epoch),
        callbacks=callbacks,
    )

    # ── 6. Save final model ─────────────────────────────────────────────────
    final_model_path = os.path.join(MODEL_DIR, "final_model.keras")
    model.save(final_model_path)
    print(f"\n[DONE] Final model saved to {final_model_path}")
    print(f"[DONE] Best model saved to {best_model_path}")


if __name__ == "__main__":
    train()
