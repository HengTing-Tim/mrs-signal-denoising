"""Reproducibility, scaling, metadata, and complex conversion helpers."""

from __future__ import annotations

import importlib.metadata
import json
import platform
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np


def compute_training_scale(training_inputs: np.ndarray) -> float:
    """Return ``max(abs(X_train_complex))`` with finite/positive validation."""

    array = np.asarray(training_inputs)
    if not np.iscomplexobj(array):
        raise TypeError("Training inputs must be complex-valued.")
    scale = float(np.max(np.abs(array)))
    if not np.isfinite(scale) or scale <= 0.0:
        raise ValueError(f"Training-derived normalization scale must be finite and positive: {scale}")
    return scale


def apply_scale(array: np.ndarray, scale: float) -> np.ndarray:
    if not np.isfinite(scale) or scale <= 0.0:
        raise ValueError("Scale must be finite and positive.")
    return np.asarray(array) / scale


def inverse_scale(array: np.ndarray, scale: float) -> np.ndarray:
    if not np.isfinite(scale) or scale <= 0.0:
        raise ValueError("Scale must be finite and positive.")
    return np.asarray(array) * scale


def complex_to_channels(array: np.ndarray, dtype: np.dtype = np.float32) -> np.ndarray:
    """Map complex ``(..., time_point)`` arrays to ``(..., time_point, 2)``."""

    values = np.asarray(array)
    if not np.iscomplexobj(values):
        raise TypeError("complex_to_channels expects a complex-valued array.")
    return np.stack((values.real, values.imag), axis=-1).astype(dtype, copy=False)


def channels_to_complex(array: np.ndarray) -> np.ndarray:
    """Map ``(..., time_point, 2)`` real/imag channels back to complex values."""

    values = np.asarray(array)
    if values.ndim < 2 or values.shape[-1] != 2:
        raise ValueError(f"Final axis must contain [real, imag] channels; received {values.shape}.")
    if np.iscomplexobj(values):
        raise TypeError("channels_to_complex expects a real-valued channel array.")
    return values[..., 0] + 1j * values[..., 1]


def set_reproducible_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import tensorflow as tf
    except ImportError:
        return
    tf.keras.utils.set_random_seed(seed)
    try:
        tf.config.experimental.enable_op_determinism()
    except (AttributeError, RuntimeError):
        pass


def load_json(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as stream:
        return json.load(stream)


def installed_versions(packages: Iterable[str]) -> dict[str, str]:
    versions: dict[str, str] = {}
    for package in packages:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = "not installed"
    return versions


def build_run_metadata(
    config: dict[str, Any],
    normalization_scale: float,
    checkpoint: str | None = None,
) -> dict[str, Any]:
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "packages": installed_versions(
            ["numpy", "matplotlib", "scikit-learn", "tensorflow", "jupyterlab", "ipykernel"]
        ),
        "random_seed": config["random_seed"],
        "subject_splits": config["subject_splits"],
        "normalization_scale": normalization_scale,
        "preprocessing_mode": config["preprocessing"]["mode"],
        "model": config["model"],
        "checkpoint": checkpoint,
    }


def save_json(payload: dict[str, Any], path: str | Path) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True)
        stream.write("\n")
