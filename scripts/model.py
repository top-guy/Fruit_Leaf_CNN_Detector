"""
Script 3 – Build the CNN model using Transfer Learning (MobileNetV2).
"""

import tensorflow as tf
from config import IMG_SHAPE, CLASS_NAMES, LEARNING_RATE


def build_model(num_classes=None):
    """Create a MobileNetV2-based classifier."""
    if num_classes is None:
        num_classes = len(CLASS_NAMES)

    # ── Base model (pre-trained on ImageNet) ────────────────────────────────
    base_model = tf.keras.applications.MobileNetV2(
        input_shape=IMG_SHAPE,
        include_top=False,
        weights="imagenet",
    )
    base_model.trainable = False  # Freeze all layers initially

    # ── Build the full model ────────────────────────────────────────────────
    inputs = tf.keras.Input(shape=IMG_SHAPE)

    # MobileNetV2 expects inputs in [-1, 1]
    x = tf.keras.applications.mobilenet_v2.preprocess_input(inputs)
    x = base_model(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Dropout(0.4)(x)
    x = tf.keras.layers.Dense(256, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax")(x)

    model = tf.keras.Model(inputs, outputs, name="FruitLeaf_MobileNetV2")

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    model.summary()
    return model, base_model
