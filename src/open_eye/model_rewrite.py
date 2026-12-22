# This file is part of the OpenEye project.
# © Fachhochschule Dortmund – University of Applied Sciences and Arts (until 2025), Universität Duisburg-Essen (since 2025).
# SPDX-License-Identifier: SHL-2.1
# For more details, see the LICENSE file in the root directory of this project.
"""Rewrite a Keras model into layers that the hardware maps, before the topology is built.

- BatchNormalization behind a Conv2D, DepthwiseConv2D or Dense layer is folded into its weights and
  bias, as TFLite does it: w' = w * gamma / sqrt(var + eps), b' = (b - mean) * gamma / sqrt(var + eps) + beta.
- A conv whose kernel is smaller than its stride (the 1x1 shortcut with stride 2 of a ResNet) becomes a
  conv with a kernel as large as the stride, the new taps are 0 (attribute tap_mask, see DRAM.py). Both
  give the same results with padding "same", but the hardware needs kernel >= stride: the sweep would
  otherwise skip columns between the parts of a row and leave the last column of an even size unused.

The model is only rebuilt if it has such layers; others are returned unchanged.
"""
import logging

import numpy as np
import tensorflow as tf

logger = logging.getLogger("cocotb")
L = tf.keras.layers


def _successors(model):
    """Layer name -> names of the layers that read its output."""
    nexts = {layer.name: [] for layer in model.layers}
    for layer in model.layers:
        inputs = layer.input if isinstance(layer.input, list) else [layer.input]
        for tensor in inputs:
            history = getattr(tensor, "_keras_history", None)
            if history is not None:
                nexts.setdefault(history[0].name, []).append(layer.name)
    return nexts


def _inbound(layer):
    inputs = layer.input if isinstance(layer.input, list) else [layer.input]
    return [t._keras_history[0] for t in inputs if getattr(t, "_keras_history", None) is not None]


def _foldable_batch_norms(model):
    """BatchNormalization layer name -> the conv/dense layer it is folded into."""
    nexts, folds = _successors(model), {}
    for layer in model.layers:
        if not isinstance(layer, L.BatchNormalization):
            continue
        prevs = _inbound(layer)
        prev = prevs[0] if len(prevs) == 1 else None
        if not isinstance(prev, (L.Conv2D, L.DepthwiseConv2D, L.Dense)):
            raise ValueError(f"BatchNormalization '{layer.name}' follows {prev.name if prev else 'several layers'}; "
                             "it is only supported directly behind a Conv2D, DepthwiseConv2D or Dense layer.")
        if nexts[prev.name] != [layer.name]:
            raise ValueError(f"BatchNormalization '{layer.name}': '{prev.name}' must not have other successors.")
        if getattr(getattr(prev, "activation", None), "__name__", "linear") != "linear":
            raise ValueError(f"BatchNormalization '{layer.name}': '{prev.name}' has an activation in front of it, "
                             "which cannot be folded.")
        axis = layer.axis if isinstance(layer.axis, int) else layer.axis[0]
        if axis not in (-1, len(layer.input.shape) - 1):
            raise ValueError(f"BatchNormalization '{layer.name}': only the channel axis (-1) is supported.")
        folds[layer.name] = prev.name
    return folds


def _small_kernel(layer):
    """Kernel size as large as the stride for a conv whose kernel is smaller, else None."""
    if not isinstance(layer, L.Conv2D) or isinstance(layer, L.DepthwiseConv2D):
        return None
    kernel, strides = tuple(layer.kernel_size), tuple(layer.strides)
    if all(k >= s for k, s in zip(kernel, strides)):
        return None
    if layer.padding != "same" or tuple(layer.dilation_rate) != (1, 1):
        raise ValueError(f"Layer '{layer.name}': a kernel smaller than the stride needs padding 'same' and no dilation.")
    return tuple(max(k, s) for k, s in zip(kernel, strides))


def _batch_norm_factors(bn):
    gamma = np.asarray(bn.gamma) if bn.scale else 1.0
    beta = np.asarray(bn.beta) if bn.center else 0.0
    scale = gamma / np.sqrt(np.asarray(bn.moving_variance) + bn.epsilon)
    return scale, beta - np.asarray(bn.moving_mean) * scale


def rewrite_model(model):
    """The model with folded batch normalizations and widened small kernels (see the module docstring)."""
    folds = _foldable_batch_norms(model)
    widened = {layer.name: size for layer in model.layers if (size := _small_kernel(layer))}
    if not folds and not widened:
        return model
    folded_into = {prev: bn for bn, prev in folds.items()}
    by_name = {layer.name: layer for layer in model.layers}

    source = model.inputs[0]
    inputs = tf.keras.Input(shape=source.shape[1:], name=source._keras_history[0].name)
    tensors = {id(source): inputs}
    sequential, current = isinstance(model, tf.keras.Sequential), inputs
    new_weights = {}
    for layer in model.layers:
        if isinstance(layer, L.InputLayer):
            continue
        if sequential:  # its layers' input and output tensors are not those of its graph
            new_inputs = current
        else:
            old_inputs = layer.input if isinstance(layer.input, list) else [layer.input]
            new_inputs = [tensors[id(t)] for t in old_inputs]
            new_inputs = new_inputs if isinstance(layer.input, list) else new_inputs[0]
        if layer.name in folds:
            tensors[id(layer.output)] = current = new_inputs  # the layer before it does the normalization
            continue
        config = layer.get_config()
        weights = [np.asarray(w) for w in layer.get_weights()]
        if layer.name in folded_into:
            scale, shift = _batch_norm_factors(by_name[folded_into[layer.name]])
            kernel = weights[0]
            # Output channel axis: last for Conv2D and Dense, the input channels of a depthwise kernel
            kernel = kernel * (scale[:, None] if isinstance(layer, L.DepthwiseConv2D) else scale)
            bias = weights[1] if config.get("use_bias", True) else np.zeros(scale.shape)
            weights = [kernel, bias * scale + shift]
            config["use_bias"] = True
            logger.info("BatchNormalization '%s' folded into '%s'.", folded_into[layer.name], layer.name)
        if layer.name in widened:
            size = widened[layer.name]
            kernel = np.zeros(size + weights[0].shape[2:], dtype=weights[0].dtype)
            kernel[: weights[0].shape[0], : weights[0].shape[1]] = weights[0]
            weights[0] = kernel
            config["kernel_size"] = size
            logger.info("Layer '%s': kernel %s with stride %s computed as %s kernel with zeros.",
                        layer.name, tuple(layer.kernel_size), tuple(layer.strides), size)
        new_layer = layer.__class__.from_config(config)
        tensors[id(layer.output)] = current = new_layer(new_inputs)
        new_weights[new_layer] = weights
        if layer.name in widened:
            mask = np.zeros(widened[layer.name], dtype=bool)
            mask[: layer.kernel_size[0], : layer.kernel_size[1]] = True
            new_layer.tap_mask = mask  # taps that must stay 0
    outputs = [current] if sequential else [tensors[id(t)] for t in model.outputs]
    rewritten = tf.keras.Model(inputs, outputs if len(outputs) > 1 else outputs[0], name=model.name)
    for new_layer, weights in new_weights.items():
        new_layer.set_weights(weights)
    return rewritten
