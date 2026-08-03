"""Data loading, validation, subject splitting, and sample flattening."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

EXPECTED_DISK_SHAPE = (33, 2048, 160)
EXPECTED_CANONICAL_SHAPE = (33, 160, 2048)

DEFAULT_SUBJECT_SPLITS = {
    "train": (4, 16, 5, 13, 11, 24, 1, 2, 29, 3, 27, 23, 30, 22, 18, 25, 6, 20, 32, 7, 10, 14, 28),
    "validation": (26, 0, 8, 17, 19),
    "test": (12, 15, 9, 31, 21),
}


@dataclass(frozen=True)
class SampleSplit:
    """Flattened samples and their provenance."""

    inputs: np.ndarray
    targets: np.ndarray
    subject_ids: np.ndarray
    transient_ids: np.ndarray


@dataclass(frozen=True)
class DatasetSplits:
    train: SampleSplit
    validation: SampleSplit
    test: SampleSplit


def _validate_disk_array(name: str, array: np.ndarray) -> None:
    if array.shape != EXPECTED_DISK_SHAPE:
        raise ValueError(
            f"{name} must have on-disk shape {EXPECTED_DISK_SHAPE} "
            f"(subject, time_point, transient); received {array.shape}."
        )
    if not np.iscomplexobj(array):
        raise TypeError(f"{name} must be complex-valued; received dtype {array.dtype}.")
    if not np.all(np.isfinite(array)):
        bad_count = int(np.size(array) - np.count_nonzero(np.isfinite(array)))
        raise ValueError(f"{name} contains {bad_count} non-finite values.")


def load_fid_pair(
    off_path: str | Path,
    on_path: str | Path,
) -> tuple[np.ndarray, np.ndarray]:
    """Load OFF/ON arrays and transpose once into canonical axis order.

    On disk: ``(subject, time_point, transient)``.
    Returned: ``(subject, transient, time_point)``.
    """

    off_path = Path(off_path).expanduser()
    on_path = Path(on_path).expanduser()
    if not off_path.is_file():
        raise FileNotFoundError(f"OFF array not found: {off_path}")
    if not on_path.is_file():
        raise FileNotFoundError(f"ON array not found: {on_path}")

    off_disk = np.load(off_path, allow_pickle=False)
    on_disk = np.load(on_path, allow_pickle=False)
    _validate_disk_array("OFF array", off_disk)
    _validate_disk_array("ON array", on_disk)
    if off_disk.shape != on_disk.shape:
        raise ValueError(
            f"OFF and ON shapes must match; received {off_disk.shape} and {on_disk.shape}."
        )

    off = off_disk.transpose(0, 2, 1)
    on = on_disk.transpose(0, 2, 1)
    if off.shape != EXPECTED_CANONICAL_SHAPE or on.shape != EXPECTED_CANONICAL_SHAPE:
        raise RuntimeError("Internal axis conversion did not produce the canonical shape.")
    return off, on


def validate_subject_splits(
    split_subjects: Mapping[str, Sequence[int]],
    n_subjects: int = EXPECTED_CANONICAL_SHAPE[0],
) -> None:
    expected_names = {"train", "validation", "test"}
    if set(split_subjects) != expected_names:
        raise ValueError(f"Split names must be exactly {sorted(expected_names)}.")

    sets = {name: set(map(int, ids)) for name, ids in split_subjects.items()}
    expected_counts = {"train": 23, "validation": 5, "test": 5}
    for name, expected_count in expected_counts.items():
        if len(split_subjects[name]) != expected_count or len(sets[name]) != expected_count:
            raise ValueError(f"{name} must contain {expected_count} unique subject IDs.")
    for left, right in (("train", "validation"), ("train", "test"), ("validation", "test")):
        overlap = sets[left] & sets[right]
        if overlap:
            raise ValueError(f"{left} and {right} overlap at subjects {sorted(overlap)}.")

    combined = sets["train"] | sets["validation"] | sets["test"]
    expected = set(range(n_subjects))
    if combined != expected:
        raise ValueError(
            f"Splits must cover subjects 0..{n_subjects - 1} exactly once; "
            f"missing={sorted(expected - combined)}, extra={sorted(combined - expected)}."
        )


def _flatten_subject_split(
    inputs: np.ndarray,
    targets: np.ndarray,
    subject_ids: Sequence[int],
) -> SampleSplit:
    if inputs.shape != targets.shape or inputs.ndim != 3:
        raise ValueError("Inputs and targets must share shape (subject, transient, time_point).")
    ids = np.asarray(subject_ids, dtype=np.int64)
    selected_inputs = inputs[ids]
    selected_targets = targets[ids]
    n_selected, n_transients, n_time_points = selected_inputs.shape
    return SampleSplit(
        inputs=selected_inputs.reshape(n_selected * n_transients, n_time_points),
        targets=selected_targets.reshape(n_selected * n_transients, n_time_points),
        subject_ids=np.repeat(ids, n_transients),
        transient_ids=np.tile(np.arange(n_transients, dtype=np.int64), n_selected),
    )


def prepare_subject_splits(
    inputs: np.ndarray,
    targets: np.ndarray,
    split_subjects: Mapping[str, Sequence[int]] = DEFAULT_SUBJECT_SPLITS,
) -> DatasetSplits:
    """Split at subject-array level and only then flatten subjects/transients."""

    if inputs.shape != EXPECTED_CANONICAL_SHAPE:
        raise ValueError(
            f"Inputs must have canonical shape {EXPECTED_CANONICAL_SHAPE}; "
            f"received {inputs.shape}."
        )
    if targets.shape != inputs.shape:
        raise ValueError(f"Target shape {targets.shape} does not match input shape {inputs.shape}.")
    validate_subject_splits(split_subjects, n_subjects=inputs.shape[0])
    return DatasetSplits(
        train=_flatten_subject_split(inputs, targets, split_subjects["train"]),
        validation=_flatten_subject_split(inputs, targets, split_subjects["validation"]),
        test=_flatten_subject_split(inputs, targets, split_subjects["test"]),
    )
