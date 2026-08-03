import os

import numpy as np
import pytest

from mrs_denoising.data import (
    EXPECTED_CANONICAL_SHAPE,
    EXPECTED_DISK_SHAPE,
    load_fid_pair,
)
from mrs_denoising.preprocessing import identity_preprocessing


def test_axis_contract_constants():
    assert EXPECTED_DISK_SHAPE == (33, 2048, 160)
    assert EXPECTED_CANONICAL_SHAPE == (33, 160, 2048)


def test_identity_preprocessing_preserves_shape_dtype_and_values():
    fids = (
        np.arange(24, dtype=np.float32).reshape(3, 8)
        + 1j * np.ones((3, 8), dtype=np.float32)
    ).astype(np.complex64)
    with pytest.warns(RuntimeWarning, match="not implemented"):
        result = identity_preprocessing(fids)
    assert result.shape == fids.shape
    assert result.dtype == fids.dtype
    np.testing.assert_array_equal(result, fids)
    assert result is not fids


@pytest.mark.skipif(
    not (os.getenv("BIGGABA_OFF_PATH") and os.getenv("BIGGABA_ON_PATH")),
    reason="Set BIGGABA_OFF_PATH and BIGGABA_ON_PATH for the real-data loader test.",
)
def test_real_data_loader_contract():
    off, on = load_fid_pair(
        os.environ["BIGGABA_OFF_PATH"],
        os.environ["BIGGABA_ON_PATH"],
    )
    assert off.shape == EXPECTED_CANONICAL_SHAPE
    assert on.shape == EXPECTED_CANONICAL_SHAPE
    assert np.iscomplexobj(off)
    assert np.iscomplexobj(on)
    assert np.all(np.isfinite(off))
    assert np.all(np.isfinite(on))
