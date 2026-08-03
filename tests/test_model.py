import importlib.util

import pytest

from mrs_denoising.model import build_unet_1d


@pytest.mark.skipif(
    importlib.util.find_spec("tensorflow") is None,
    reason="TensorFlow is not installed in this environment.",
)
def test_model_forward_pass_shape():
    import tensorflow as tf

    model = build_unet_1d(
        input_length=2048,
        input_channels=2,
        base_filters=4,
        depth=3,
        kernel_size=3,
    )
    output = model(tf.zeros((1, 2048, 2), dtype=tf.float32), training=False)
    assert tuple(model.input_shape[1:]) == (2048, 2)
    assert tuple(model.output_shape[1:]) == (2048, 2)
    assert tuple(output.shape) == (1, 2048, 2)
