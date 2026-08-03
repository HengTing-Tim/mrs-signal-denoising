import numpy as np
import pytest

from mrs_denoising.utils import (
    channels_to_complex,
    complex_to_channels,
    compute_training_scale,
)


def test_complex_channel_round_trip():
    rng = np.random.default_rng(42)
    original = (
        rng.normal(size=(4, 16)) + 1j * rng.normal(size=(4, 16))
    ).astype(np.complex64)
    channels = complex_to_channels(original)
    recovered = channels_to_complex(channels)
    assert channels.shape == (4, 16, 2)
    np.testing.assert_allclose(recovered, original, rtol=1e-6, atol=1e-6)


def test_scale_uses_complex_magnitude():
    training = np.asarray([[3 + 4j, 1 + 0j]], dtype=np.complex64)
    assert compute_training_scale(training) == pytest.approx(5.0)


@pytest.mark.parametrize(
    "training",
    [
        np.zeros((2, 3), dtype=np.complex64),
        np.asarray([[np.nan + 1j]], dtype=np.complex64),
    ],
)
def test_invalid_scale_is_rejected(training):
    with pytest.raises(ValueError, match="finite and positive"):
        compute_training_scale(training)
