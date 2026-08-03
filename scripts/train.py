#!/usr/bin/env python3
"""Train the corrected OFF single-transient denoising model."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT / "src"))

from mrs_denoising.data import load_fid_pair, prepare_subject_splits  # noqa: E402
from mrs_denoising.model import build_model_from_config, detect_tensorflow_devices  # noqa: E402
from mrs_denoising.preprocessing import preprocess_by_subject  # noqa: E402
from mrs_denoising.targets import leave_one_out_pseudo_references  # noqa: E402
from mrs_denoising.utils import (  # noqa: E402
    apply_scale,
    build_run_metadata,
    complex_to_channels,
    compute_training_scale,
    load_json,
    save_json,
    set_reproducible_seeds,
)
from mrs_denoising.visualization import plot_training_history  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--off-path", help="Path to OFF .npy array.")
    parser.add_argument("--on-path", help="Path to ON .npy array.")
    parser.add_argument("--config", default="configs/default.json")
    parser.add_argument("--epochs", type=int, help="Override configured epoch count.")
    return parser.parse_args()


def _resolve_data_path(cli_value: str | None, config_value: str | None, label: str) -> str:
    path = cli_value or config_value
    if not path:
        raise ValueError(f"{label} path is required through the CLI or configuration file.")
    return path


def main() -> None:
    args = parse_args()
    config = load_json(args.config)
    set_reproducible_seeds(int(config["random_seed"]))
    off_path = _resolve_data_path(args.off_path, config["data"].get("off_path"), "OFF")
    on_path = _resolve_data_path(args.on_path, config["data"].get("on_path"), "ON")
    off, _on = load_fid_pair(off_path, on_path)

    processed_off = preprocess_by_subject(off, mode=config["preprocessing"]["mode"])
    pseudo_references = leave_one_out_pseudo_references(processed_off)
    splits = prepare_subject_splits(
        processed_off, pseudo_references, config["subject_splits"]
    )
    scale = compute_training_scale(splits.train.inputs)
    x_train = complex_to_channels(apply_scale(splits.train.inputs, scale))
    y_train = complex_to_channels(apply_scale(splits.train.targets, scale))
    x_validation = complex_to_channels(apply_scale(splits.validation.inputs, scale))
    y_validation = complex_to_channels(apply_scale(splits.validation.targets, scale))

    devices = detect_tensorflow_devices()
    print(f"TensorFlow devices: {devices}")
    model = build_model_from_config(config["model"])
    output_root = Path(config["outputs"]["root"])
    checkpoint_path = output_root / "checkpoints" / "best.keras"
    metadata_path = output_root / "checkpoints" / "best.metadata.json"
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    import tensorflow as tf

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            checkpoint_path, monitor="val_loss", save_best_only=True
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=int(config["training"]["early_stopping_patience"]),
            restore_best_weights=True,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            patience=int(config["training"]["reduce_lr_patience"]),
            factor=0.5,
            min_lr=1e-6,
        ),
    ]
    history = model.fit(
        x_train,
        y_train,
        validation_data=(x_validation, y_validation),
        epochs=int(args.epochs or config["training"]["epochs"]),
        batch_size=int(config["training"]["batch_size"]),
        shuffle=True,
        callbacks=callbacks,
        verbose=2,
    )
    metadata = build_run_metadata(config, scale, checkpoint=str(checkpoint_path))
    metadata["tensor_shapes"] = {
        "x_train": list(x_train.shape),
        "y_train": list(y_train.shape),
        "x_validation": list(x_validation.shape),
        "y_validation": list(y_validation.shape),
    }
    metadata["history"] = {key: [float(value) for value in values] for key, values in history.history.items()}
    save_json(metadata, metadata_path)
    plot_training_history(
        metadata["history"],
        output_root / "figures" / "training_history.png",
    )
    print(f"Best checkpoint: {checkpoint_path}")
    print(f"Run metadata: {metadata_path}")


if __name__ == "__main__":
    main()
