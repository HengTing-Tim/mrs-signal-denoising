#!/usr/bin/env python3
"""Evaluate a trained model on all transients from unseen test subjects."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT / "src"))

from mrs_denoising.data import load_fid_pair, prepare_subject_splits  # noqa: E402
from mrs_denoising.metrics import aggregate_by_subject, per_sample_metrics  # noqa: E402
from mrs_denoising.preprocessing import preprocess_by_subject  # noqa: E402
from mrs_denoising.targets import leave_one_out_pseudo_references  # noqa: E402
from mrs_denoising.utils import (  # noqa: E402
    apply_scale,
    channels_to_complex,
    complex_to_channels,
    inverse_scale,
    load_json,
    save_json,
    set_reproducible_seeds,
)
from mrs_denoising.visualization import plot_fid_example, plot_subject_metric  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--off-path", help="Path to OFF .npy array.")
    parser.add_argument("--on-path", help="Path to ON .npy array.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--metadata", help="Defaults to CHECKPOINT stem + .metadata.json.")
    parser.add_argument("--config", default="configs/default.json")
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
    checkpoint_path = Path(args.checkpoint)
    metadata_path = Path(args.metadata) if args.metadata else checkpoint_path.with_suffix(
        ".metadata.json"
    )
    run_metadata = load_json(metadata_path)
    scale = float(run_metadata["normalization_scale"])

    off_path = _resolve_data_path(args.off_path, config["data"].get("off_path"), "OFF")
    on_path = _resolve_data_path(args.on_path, config["data"].get("on_path"), "ON")
    off, _on = load_fid_pair(off_path, on_path)
    processed_off = preprocess_by_subject(off, mode=config["preprocessing"]["mode"])
    pseudo_references = leave_one_out_pseudo_references(processed_off)
    splits = prepare_subject_splits(
        processed_off, pseudo_references, config["subject_splits"]
    )
    x_test = complex_to_channels(apply_scale(splits.test.inputs, scale))

    try:
        import tensorflow as tf
    except ImportError as exc:
        raise RuntimeError("TensorFlow is required for checkpoint evaluation.") from exc
    model = tf.keras.models.load_model(checkpoint_path)
    prediction_channels = model.predict(
        x_test, batch_size=int(config["evaluation"]["batch_size"]), verbose=1
    )
    predictions = inverse_scale(channels_to_complex(prediction_channels), scale)
    references = splits.test.targets
    metrics = per_sample_metrics(predictions, references)
    subject_rows, summary = aggregate_by_subject(metrics, splits.test.subject_ids)

    output_root = Path(config["outputs"]["root"])
    metrics_dir = output_root / "metrics"
    figures_dir = output_root / "figures"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    with (metrics_dir / "test_per_subject.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(subject_rows[0]))
        writer.writeheader()
        writer.writerows(subject_rows)
    save_json(
        {
            "checkpoint": str(checkpoint_path),
            "normalization_scale": scale,
            "preprocessing_mode": config["preprocessing"]["mode"],
            "test_subject_ids": config["subject_splits"]["test"],
            "n_test_samples": int(predictions.shape[0]),
            "subject_summary": summary,
        },
        metrics_dir / "test_summary.json",
    )

    example_subject = int(config["visualization"]["example_subject_id"])
    example_transient = int(config["visualization"]["example_transient_id"])
    match = (splits.test.subject_ids == example_subject) & (
        splits.test.transient_ids == example_transient
    )
    indices = match.nonzero()[0]
    if indices.size != 1:
        raise ValueError("Configured example must identify exactly one test sample.")
    index = int(indices[0])
    plot_fid_example(
        splits.test.inputs[index],
        predictions[index],
        references[index],
        {
            "subject_id": example_subject,
            "transient_id": example_transient,
            "preprocessing_mode": config["preprocessing"]["mode"],
            "checkpoint": str(checkpoint_path),
            "normalization_scale": scale,
        },
        figures_dir / "test_example.png",
        sampling_frequency_hz=float(config["data"]["sampling_frequency_hz"]),
    )
    plot_subject_metric(
        subject_rows,
        "normalized_rmse",
        figures_dir / "per_subject_normalized_rmse.png",
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
