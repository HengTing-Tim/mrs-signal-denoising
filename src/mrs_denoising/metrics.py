"""Complex-valued time- and frequency-domain evaluation metrics."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np


def _validate_metric_inputs(
    prediction: np.ndarray,
    reference: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    prediction = np.asarray(prediction)
    reference = np.asarray(reference)
    if prediction.shape != reference.shape or prediction.ndim != 2:
        raise ValueError(
            "Prediction and reference must share shape (sample, time_point); "
            f"received {prediction.shape} and {reference.shape}."
        )
    if not np.iscomplexobj(prediction) or not np.iscomplexobj(reference):
        raise TypeError("Metrics require reconstructed complex FIDs.")
    return prediction, reference


def per_sample_metrics(
    prediction: np.ndarray,
    reference: np.ndarray,
    epsilon: float = 1e-12,
) -> dict[str, np.ndarray]:
    """Compute metrics for every transient without an arbitrary noise window."""

    prediction, reference = _validate_metric_inputs(prediction, reference)
    squared_error = np.abs(prediction - reference) ** 2
    reference_power = np.mean(np.abs(reference) ** 2, axis=-1)
    mse = np.mean(squared_error, axis=-1)
    rmse = np.sqrt(mse)
    reference_rms = np.sqrt(reference_power)
    normalized_rmse = rmse / np.maximum(reference_rms, epsilon)
    residual_variance = np.var(prediction - reference, axis=-1)
    relative_residual_variance = residual_variance / np.maximum(
        np.var(reference, axis=-1), epsilon
    )

    prediction_spectrum = np.fft.fft(prediction, axis=-1)
    reference_spectrum = np.fft.fft(reference, axis=-1)
    spectral_numerator = np.linalg.norm(prediction_spectrum - reference_spectrum, axis=-1)
    spectral_denominator = np.maximum(np.linalg.norm(reference_spectrum, axis=-1), epsilon)
    spectral_normalized_error = spectral_numerator / spectral_denominator
    return {
        "complex_mse": mse,
        "complex_rmse": rmse,
        "normalized_rmse": normalized_rmse,
        "relative_residual_variance": np.real(relative_residual_variance),
        "spectral_normalized_error": spectral_normalized_error,
    }


def aggregate_by_subject(
    metrics: Mapping[str, np.ndarray],
    subject_ids: np.ndarray,
) -> tuple[list[dict[str, float | int]], dict[str, dict[str, float]]]:
    """Average transients within subject, then summarize across subjects."""

    ids = np.asarray(subject_ids)
    if ids.ndim != 1:
        raise ValueError("subject_ids must be one-dimensional.")
    unique_subjects = np.unique(ids)
    rows: list[dict[str, float | int]] = []
    for subject_id in unique_subjects:
        mask = ids == subject_id
        row: dict[str, float | int] = {
            "subject_id": int(subject_id),
            "n_transients": int(np.count_nonzero(mask)),
        }
        for name, values in metrics.items():
            values = np.asarray(values)
            if values.shape != ids.shape:
                raise ValueError(f"Metric {name} shape {values.shape} does not match IDs {ids.shape}.")
            row[name] = float(np.mean(values[mask]))
        rows.append(row)

    summary: dict[str, dict[str, float]] = {}
    for name in metrics:
        subject_values = np.asarray([float(row[name]) for row in rows])
        summary[name] = {
            "mean_across_subjects": float(np.mean(subject_values)),
            "std_across_subjects": float(np.std(subject_values, ddof=1))
            if subject_values.size > 1
            else 0.0,
        }
    return rows, summary


def exploratory_tail_snr(
    signal: np.ndarray,
    noise_region_ratio: float = 0.25,
) -> np.ndarray:
    """Optional, disabled-by-default heuristic; not a validated MRS SNR."""

    values = np.asarray(signal)
    if values.ndim != 2 or not np.iscomplexobj(values):
        raise ValueError("Expected complex shape (sample, time_point).")
    if not 0.0 < noise_region_ratio < 1.0:
        raise ValueError("noise_region_ratio must be between 0 and 1.")
    start = int(values.shape[-1] * (1.0 - noise_region_ratio))
    signal_rms = np.sqrt(np.mean(np.abs(values) ** 2, axis=-1))
    noise_rms = np.sqrt(np.mean(np.abs(values[:, start:]) ** 2, axis=-1))
    return 20.0 * np.log10(signal_rms / np.maximum(noise_rms, 1e-12))
