# This file is part of the OpenEye project.
# © Fachhochschule Dortmund – University of Applied Sciences and Arts (until 2025), Universität Duisburg-Essen (since 2025).
# SPDX-License-Identifier: SHL-2.1
# For more details, see the LICENSE file in the root directory of this project.
"""model_rewrite.py: folded batch normalization and widened small kernels give the same outputs in Keras."""
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")  # on the CPU, the GPU of this machine has no matching CUDA

import numpy as np
import pytest
import tensorflow as tf

from open_eye.model_rewrite import rewrite_model

L = tf.keras.layers


def _randomize_batch_norms(model, rng):
    for layer in model.layers:
        if isinstance(layer, L.BatchNormalization):
            n = layer.gamma.shape[0]
            layer.set_weights([rng.uniform(0.5, 2, n), rng.normal(0, 0.5, n), rng.normal(0, 0.5, n), rng.uniform(0.2, 3, n)])


def _same_outputs(model, size=9, channels=4):
    rng = np.random.default_rng(1)
    _randomize_batch_norms(model, rng)
    x = rng.normal(size=(2, size, size, channels)).astype("float32")
    rewritten = rewrite_model(model)
    np.testing.assert_allclose(rewritten(x).numpy(), model(x, training=False).numpy(), rtol=1e-4, atol=1e-4)
    return rewritten


@pytest.mark.parametrize("size", [8, 9])
def test_resnet_block_with_batch_norm(size):
    inputs = tf.keras.Input((size, size, 4), name="input_layer")
    x = L.ReLU(name="stem_relu")(L.BatchNormalization(name="stem_bn")(L.Conv2D(8, 3, padding="same", use_bias=False, name="stem_conv2d")(inputs)))
    path = L.BatchNormalization(name="a_bn")(L.Conv2D(16, 3, strides=2, padding="same", use_bias=False, name="a_conv2d")(x))
    path = L.BatchNormalization(name="b_bn")(L.Conv2D(16, 3, padding="same", name="b_conv2d")(L.ReLU(name="a_relu")(path)))
    skip = L.BatchNormalization(name="sc_bn")(L.Conv2D(16, 1, strides=2, padding="same", name="sc_conv2d")(x))
    out = L.ReLU(name="relu")(L.Add(name="add")([path, skip]))
    out = L.Dense(10, name="fc_dense")(L.GlobalAveragePooling2D(name="gap")(out))
    rewritten = _same_outputs(tf.keras.Model(inputs, out), size)
    assert not any(isinstance(layer, L.BatchNormalization) for layer in rewritten.layers)
    shortcut = rewritten.get_layer("sc_conv2d")
    assert tuple(shortcut.kernel_size) == (2, 2) and shortcut.tap_mask.tolist() == [[True, False], [False, False]]
    assert [layer.name for layer in rewritten.layers][0] == "input_layer"


def test_mobilenet_block_and_dense_with_batch_norm():
    model = tf.keras.Sequential([
        tf.keras.Input((9, 9, 4)),
        L.DepthwiseConv2D(3, strides=2, padding="same", use_bias=False, name="dw_depthwise_conv2d"),
        L.BatchNormalization(name="dw_bn"),
        L.ReLU(6.0, name="dw_relu"),
        L.Conv2D(8, 1, padding="same", use_bias=False, name="pw_conv2d"),
        L.BatchNormalization(name="pw_bn"),
        L.GlobalAveragePooling2D(name="gap"),
        L.Dense(6, name="fc_dense"),
        L.BatchNormalization(name="fc_bn"),
    ])
    _same_outputs(model)


def test_unchanged_model_is_returned():
    model = tf.keras.Sequential([tf.keras.Input((8, 8, 4)), L.Conv2D(8, 3, padding="same", name="conv2d")])
    assert rewrite_model(model) is model


@pytest.mark.parametrize(
    "layers, message",
    [
        ([L.Conv2D(8, 3, padding="same", activation="relu", name="conv2d"), L.BatchNormalization(name="bn")], "activation"),
        ([L.Conv2D(8, 1, strides=2, padding="valid", name="conv2d")], "padding 'same'"),
        ([L.BatchNormalization(name="bn")], "only supported directly behind"),
    ],
)
def test_errors(layers, message):
    model = tf.keras.Sequential([tf.keras.Input((8, 8, 4)), *layers])
    with pytest.raises(ValueError, match=message):
        rewrite_model(model)
