import numpy as np
import pytest

from mrs_denoising.targets import leave_one_out_pseudo_references


def test_leave_one_out_shape_dtype_and_manual_values():
    fids = np.asarray(
        [
            [[1 + 1j, 10 + 1j], [3 + 3j, 30 + 3j], [5 + 5j, 50 + 5j]],
            [[100 + 1j, 2 + 2j], [200 + 3j, 4 + 4j], [300 + 5j, 6 + 6j]],
        ],
        dtype=np.complex64,
    )
    targets = leave_one_out_pseudo_references(fids)
    assert targets.shape == fids.shape
    assert targets.dtype == fids.dtype
    np.testing.assert_allclose(targets[0, 0], (fids[0, 1] + fids[0, 2]) / 2)
    np.testing.assert_allclose(targets[0, 1], (fids[0, 0] + fids[0, 2]) / 2)
    np.testing.assert_allclose(targets[1, 2], (fids[1, 0] + fids[1, 1]) / 2)


def test_corresponding_input_is_excluded():
    fids = np.zeros((1, 3, 1), dtype=np.complex64)
    fids[0, 0, 0] = 99 + 99j
    targets = leave_one_out_pseudo_references(fids)
    assert targets[0, 0, 0] == 0


def test_subjects_are_processed_independently():
    fids = np.zeros((2, 3, 2), dtype=np.complex64)
    fids[0] = 1 + 1j
    fids[1] = 100 + 100j
    targets = leave_one_out_pseudo_references(fids)
    np.testing.assert_allclose(targets[0], 1 + 1j)
    np.testing.assert_allclose(targets[1], 100 + 100j)


def test_single_transient_is_rejected():
    with pytest.raises(ValueError, match="At least two"):
        leave_one_out_pseudo_references(np.ones((2, 1, 4), dtype=np.complex64))
