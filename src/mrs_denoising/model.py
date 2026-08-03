"""Compact TensorFlow/Keras 1D U-Net."""

from __future__ import annotations

from typing import Any


def detect_tensorflow_devices() -> dict[str, list[str]]:
    """Return visible TensorFlow device names with a clear import error."""

    try:
        import tensorflow as tf
    except ImportError as exc:
        raise RuntimeError(
            "TensorFlow is not installed. On Apple Silicon, use a TensorFlow-supported "
            "Python version and follow the current TensorFlow macOS installation guide."
        ) from exc
    return {
        "CPU": [device.name for device in tf.config.list_physical_devices("CPU")],
        "GPU": [device.name for device in tf.config.list_physical_devices("GPU")],
    }


def build_unet_1d(
    input_length: int = 2048,
    input_channels: int = 2,
    base_filters: int = 16,
    depth: int = 3,
    kernel_size: int = 5,
    learning_rate: float = 1e-3,
) -> Any:
    """Build a compact U-Net mapping ``(2048, 2)`` to ``(2048, 2)``."""

    try:
        import tensorflow as tf
        from tensorflow.keras import layers, models
    except ImportError as exc:
        raise RuntimeError(
            "TensorFlow is required to build the model. It is environment-sensitive "
            "on Apple Silicon; use a supported Python/TensorFlow combination."
        ) from exc

    if input_length <= 0 or input_length % (2**depth) != 0:
        raise ValueError(f"input_length must be positive and divisible by 2**depth ({2**depth}).")
    if input_channels != 2:
        raise ValueError("This project contract requires two channels: real and imaginary.")
    if base_filters <= 0 or depth <= 0 or kernel_size <= 0:
        raise ValueError("base_filters, depth, and kernel_size must be positive.")

    inputs = layers.Input(shape=(input_length, input_channels), name="complex_fid_channels")
    x = inputs
    skips = []
    for level in range(depth):
        filters = base_filters * (2**level)
        x = layers.Conv1D(filters, kernel_size, padding="same", activation="relu")(x)
        x = layers.Conv1D(filters, kernel_size, padding="same", activation="relu")(x)
        skips.append(x)
        x = layers.MaxPool1D(2)(x)

    bottleneck_filters = base_filters * (2**depth)
    x = layers.Conv1D(
        bottleneck_filters, kernel_size, padding="same", activation="relu"
    )(x)
    x = layers.Conv1D(
        bottleneck_filters, kernel_size, padding="same", activation="relu"
    )(x)

    for level in reversed(range(depth)):
        filters = base_filters * (2**level)
        x = layers.UpSampling1D(2)(x)
        x = layers.Concatenate()([x, skips[level]])
        x = layers.Conv1D(filters, kernel_size, padding="same", activation="relu")(x)
        x = layers.Conv1D(filters, kernel_size, padding="same", activation="relu")(x)

    outputs = layers.Conv1D(
        input_channels, 1, padding="same", activation="linear", name="denoised_complex_channels"
    )(x)
    model = models.Model(inputs, outputs, name="compact_complex_unet_1d")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="mse",
    )
    return model


def build_model_from_config(model_config: dict[str, Any]) -> Any:
    return build_unet_1d(
        input_length=int(model_config["input_length"]),
        input_channels=int(model_config["input_channels"]),
        base_filters=int(model_config["base_filters"]),
        depth=int(model_config["depth"]),
        kernel_size=int(model_config["kernel_size"]),
        learning_rate=float(model_config["learning_rate"]),
    )
