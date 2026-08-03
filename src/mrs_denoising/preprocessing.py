"""Within-subject preprocessing modes."""

from __future__ import annotations

import warnings

import numpy as np


def identity_preprocessing(subject_fids: np.ndarray) -> np.ndarray:
    """Return one subject's FIDs unchanged.

    Parameters
    ----------
    subject_fids
        Complex array shaped ``(transient, time_point)``.

    Notes
    -----
    No scientifically validated spectral-registration implementation was found
    in the available course artifacts. This explicit mode preserves ON/OFF
    semantics and keeps the pipeline runnable while making that limitation
    visible.
    """

    array = np.asarray(subject_fids)
    if array.ndim != 2:
        raise ValueError(
            "identity_preprocessing expects shape (transient, time_point); "
            f"received {array.shape}."
        )
    if not np.iscomplexobj(array):
        raise TypeError("identity_preprocessing expects complex-valued FIDs.")
    warnings.warn(
        "Identity preprocessing selected: frequency/phase correction and "
        "spectral registration are not implemented.",
        RuntimeWarning,
        stacklevel=2,
    )
    return array.copy()


def preprocess_by_subject(
    fids: np.ndarray,
    mode: str = "identity",
) -> np.ndarray:
    """Apply the selected preprocessing independently to each subject."""

    array = np.asarray(fids)
    if array.ndim != 3:
        raise ValueError(
            "Expected canonical shape (subject, transient, time_point); "
            f"received {array.shape}."
        )
    if mode != "identity":
        raise ValueError(
            f"Unknown preprocessing mode {mode!r}. Only 'identity' is currently validated."
        )
    processed = np.empty_like(array)
    for subject_index in range(array.shape[0]):
        if subject_index == 0:
            processed[subject_index] = identity_preprocessing(array[subject_index])
        else:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                processed[subject_index] = identity_preprocessing(array[subject_index])
    return processed
