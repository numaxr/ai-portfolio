"""MobileNetV2 model construction, safe local checkpoint loading and scoring."""
from pathlib import Path

import numpy as np

from preprocessing import LABELS, SIZE


def build(weights: str | None = "imagenet"):
    import tensorflow as tf

    backbone = tf.keras.applications.MobileNetV2(
        input_shape=(SIZE, SIZE, 3), include_top=False, weights=weights,
    )
    backbone.trainable = False
    layers = tf.keras.layers
    inputs = layers.Input((SIZE, SIZE, 3), dtype="float32")
    x = layers.RandomFlip("horizontal")(inputs)
    x = layers.RandomRotation(0.035)(x)
    x = layers.RandomContrast(0.10)(x)
    # Equivalent to MobileNetV2 preprocess_input, serialized as a built-in layer.
    x = layers.Rescaling(1 / 127.5, offset=-1)(x)
    x = backbone(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.20)(x)
    outputs = layers.Dense(len(LABELS), activation="softmax")(x)
    model = tf.keras.Model(inputs, outputs, name="retinopathy_mobilenetv2")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def load_checkpoint(path: str | Path):
    import tensorflow as tf

    checkpoint = Path(path)
    if checkpoint.suffix != ".keras" or not checkpoint.is_file():
        raise ValueError("Configure a trusted local .keras checkpoint produced by train.py.")
    model = tf.keras.models.load_model(checkpoint, compile=False, safe_mode=True)
    if model.input_shape != (None, SIZE, SIZE, 3) or model.output_shape != (None, len(LABELS)):
        raise ValueError("Checkpoint does not match the five-class project architecture.")
    return model


def predict(model, pixels: np.ndarray) -> np.ndarray:
    if pixels.shape != (SIZE, SIZE, 3):
        raise ValueError("Image must have the expected preprocessed shape.")
    scores = np.asarray(model(pixels[None, ...], training=False))[0]
    if (scores.shape != (len(LABELS),) or not np.isfinite(scores).all()
        or np.any(scores < 0) or not np.isclose(scores.sum(), 1, atol=1e-4)):
        raise ValueError("Checkpoint did not return valid class scores.")
    return scores
