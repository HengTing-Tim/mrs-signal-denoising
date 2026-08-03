"""Reproducible visualization helpers using time points and frequency in Hz."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping

import numpy as np


def _metadata_footer(metadata: Mapping[str, object]) -> str:
    return (
        f"subject={metadata['subject_id']}, transient={metadata['transient_id']}, "
        f"preprocessing={metadata['preprocessing_mode']}, "
        f"checkpoint={metadata['checkpoint']}, scale={metadata['normalization_scale']}"
    )


def plot_fid_example(
    input_fid: np.ndarray,
    prediction: np.ndarray,
    pseudo_reference: np.ndarray,
    metadata: Mapping[str, object],
    output_path: str | Path,
    sampling_frequency_hz: float = 2000.0,
) -> None:
    """Plot real/imag time series and magnitude spectra for one fixed example."""

    import matplotlib.pyplot as plt

    arrays = [np.asarray(value) for value in (input_fid, prediction, pseudo_reference)]
    if any(value.ndim != 1 or not np.iscomplexobj(value) for value in arrays):
        raise ValueError("All plotted FIDs must be one-dimensional complex arrays.")
    if len({value.shape for value in arrays}) != 1:
        raise ValueError("Input, prediction, and pseudo-reference shapes must match.")

    n_time_points = arrays[0].shape[0]
    time_seconds = np.arange(n_time_points) / sampling_frequency_hz
    frequency_hz = np.fft.fftshift(np.fft.fftfreq(n_time_points, d=1.0 / sampling_frequency_hz))
    labels = ("Input", "Prediction", "LOO pseudo-reference")
    colors = ("tab:gray", "tab:blue", "tab:orange")

    figure, axes = plt.subplots(4, 1, figsize=(11, 13))
    axes[0].plot(time_seconds, input_fid.real, label="Input real", alpha=0.8)
    axes[0].plot(time_seconds, input_fid.imag, label="Input imaginary", alpha=0.8)
    axes[0].set(xlabel="Time (s)", ylabel="Amplitude", title="Single-transient input")
    axes[0].legend()

    for value, label, color in zip(arrays, labels, colors):
        axes[1].plot(time_seconds, value.real, label=f"{label} real", color=color, alpha=0.8)
    axes[1].set(xlabel="Time (s)", ylabel="Amplitude", title="Real time-domain comparison")
    axes[1].legend()

    for value, label, color in zip(arrays, labels, colors):
        axes[2].plot(time_seconds, value.imag, label=f"{label} imaginary", color=color, alpha=0.8)
    axes[2].set(xlabel="Time (s)", ylabel="Amplitude", title="Imaginary time-domain comparison")
    axes[2].legend()

    for value, label, color in zip(arrays, labels, colors):
        spectrum = np.abs(np.fft.fftshift(np.fft.fft(value)))
        axes[3].plot(frequency_hz, spectrum, label=label, color=color, alpha=0.8)
    axes[3].set(xlabel="Frequency (Hz)", ylabel="Magnitude", title="Magnitude spectra")
    axes[3].legend()
    figure.suptitle(_metadata_footer(metadata), fontsize=9)
    figure.tight_layout()
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=160)
    plt.close(figure)


def plot_training_history(history: Mapping[str, list[float]], output_path: str | Path) -> None:
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(7, 4))
    axis.plot(history["loss"], label="Training")
    axis.plot(history["val_loss"], label="Validation")
    axis.set(xlabel="Epoch", ylabel="MSE", title="Training and validation loss")
    axis.legend()
    axis.grid(True, alpha=0.3)
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(destination, dpi=160)
    plt.close(figure)


def plot_subject_metric(
    subject_rows: list[dict[str, float | int]],
    metric_name: str,
    output_path: str | Path,
) -> None:
    import matplotlib.pyplot as plt

    subject_ids = [int(row["subject_id"]) for row in subject_rows]
    values = [float(row[metric_name]) for row in subject_rows]
    figure, axis = plt.subplots(figsize=(7, 4))
    axis.bar([str(value) for value in subject_ids], values)
    axis.set(xlabel="Test subject ID", ylabel=metric_name, title=f"Per-subject {metric_name}")
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(destination, dpi=160)
    plt.close(figure)
