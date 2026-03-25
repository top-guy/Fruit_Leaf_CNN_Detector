"""
Script 2 – Build tf.data pipelines with augmentation.

This module is imported by train.py; it is not run directly.
"""

import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'  # Suppress TF info/warning logs

import tensorflow as tf
from config import TRAIN_DIR, VAL_DIR, TEST_DIR, IMG_SIZE, BATCH_SIZE


# ─── Data Augmentation Layer (applied only during training) ──────────────────
data_augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal_and_vertical"),
    tf.keras.layers.RandomRotation(0.3),
    tf.keras.layers.RandomZoom(0.2),
    tf.keras.layers.RandomContrast(0.2),
    tf.keras.layers.RandomBrightness(0.2),
], name="data_augmentation")


def load_dataset(directory, augment=False, shuffle=True):
    """Load images from a directory into a tf.data.Dataset."""
    ds = tf.keras.utils.image_dataset_from_directory(
        directory,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="categorical",
        shuffle=shuffle,
    )

    if augment:
        ds = ds.map(
            lambda x, y: (data_augmentation(x, training=True), y),
            num_parallel_calls=tf.data.AUTOTUNE,
        )

    ds = ds.prefetch(tf.data.AUTOTUNE)
    return ds


def get_datasets():
    """Return train, val, test datasets."""
    print("[INFO] Loading training data...")
    train_ds = load_dataset(TRAIN_DIR, augment=True, shuffle=True)

    print("[INFO] Loading validation data...")
    val_ds = load_dataset(VAL_DIR, augment=False, shuffle=False)

    print("[INFO] Loading test data...")
    test_ds = load_dataset(TEST_DIR, augment=False, shuffle=False)

    return train_ds, val_ds, test_ds
