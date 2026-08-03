"""Pseudo-reference construction."""

from __future__ import annotations

import numpy as np


def leave_one_out_pseudo_references(fids: np.ndarray) -> np.ndarray:
    """Create per-subject leave-one-out transient averages.

    For subject ``s`` and transient ``i``:

    ``target[s, i] = (sum_j fids[s, j] - fids[s, i]) / (n_transients - 1)``.
    """

    array = np.asarray(fids)
    if array.ndim != 3:
        raise ValueError(
            "Expected shape (subject, transient, time_point); "
            f"received {array.shape}."
        )
    if not np.iscomplexobj(array):
        raise TypeError("Leave-one-out pseudo-references require complex-valued FIDs.")
    n_transients = array.shape[1]
    if n_transients <= 1:
        raise ValueError("At least two transients are required for leave-one-out averaging.")

    subject_sums = np.sum(array, axis=1, keepdims=True, dtype=array.dtype)
    targets = (subject_sums - array) / (n_transients - 1)
    return targets.astype(array.dtype, copy=False)
