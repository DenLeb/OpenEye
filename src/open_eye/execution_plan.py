# This file is part of the OpenEye project.
# © Fachhochschule Dortmund – University of Applied Sciences and Arts (until 2025), Universität Duisburg-Essen (since 2025).
# SPDX-License-Identifier: SHL-2.1
# For more details, see the LICENSE file in the root directory of this project.

import argparse
import copy
import logging
import math
import os
import pickle
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import tensorflow as tf

import open_eye.DRAM as DRAM
import open_eye.data_create as data_create
import open_eye.generic_test_utils as gtu
import open_eye.layer_parameters as lp
import open_eye.model_rewrite as model_rewrite
import open_eye.onnx2model as o2m
import open_eye.open_eye_parameters as oep
import open_eye.rtl_test_utils as rtl_test_utils
import open_eye.simple_layer_operations as slo
import open_eye.test_utils_main as tum
import open_eye.time_stamper as time_stamper

logger = logging.getLogger("cocotb")


@dataclass
class LayerArtifact:
    """Precomputed reference data, streams, and preload state for a single layer."""

    layer_number: int
    layer_name: str
    lpar: Any
    is_output_layer: bool
    next_layers: list[str]
    target_slots: list[tuple[str, int]] = field(default_factory=list)
    ref_results: Any = None
    quantized_results: Any = None
    output_order: Any = None
    streams: list[Any] = field(default_factory=list)
    preloaded_iact_words: dict[int, list[int]] | list[int] | None = None
    iact_input_branch: int = 0
    residual_iact_words: dict[int, list[int]] | None = None  # skip activations of a residual add on the chip


@dataclass
class ModelExecutionPlan:
    """Complete precomputed execution bundle for an entire DNN model."""

    openeye_parameter: Any
    layer_parameters: dict[str, Any]
    rel_layers: dict[str, dict[str, list[str]]]
    dram: DRAM.DRAMContents
    artifacts: list[LayerArtifact]
    demo_dir: str = "demo"


def envvars_to_vars():
    """Load test configuration variables from environment variables."""
    only_files = gtu.load_env_to_variable("ONLY_FILES", 0)
    layer_mode = gtu.load_env_to_variable("LAYER", "Convolution")
    filters = gtu.load_env_to_variable("NUM_FILTERS", 4)
    kernelsize_x = gtu.load_env_to_variable("KERNEL_SIZE_X", 3)
    kernelsize_y = gtu.load_env_to_variable("KERNEL_SIZE_Y", 3)
    inputsize_x = gtu.load_env_to_variable("INPUT_SIZE_X", 64)
    inputsize_y = gtu.load_env_to_variable("INPUT_SIZE_Y", 1)
    outputsize = gtu.load_env_to_variable("OUTPUT_SIZE", 1)
    stride_val = gtu.load_env_to_variable("STRIDE", 1)
    strides = (stride_val, stride_val)
    channels = gtu.load_env_to_variable("INPUT_CHANNELS", 4)
    sparse_iacts = gtu.load_env_to_variable("USE_SPARSE_IACTS", 0)
    sparse_wghts = gtu.load_env_to_variable(
        "USE_SPARSE_WGHTS", gtu.load_env_to_variable("USE_SPARSE_WEIGHTS", 0)
    )
    return (
        only_files,
        layer_mode,
        filters,
        kernelsize_x,
        kernelsize_y,
        inputsize_x,
        inputsize_y,
        outputsize,
        strides,
        channels,
        sparse_iacts,
        sparse_wghts,
    )


def _is_relu_layer(layer):
    """A ReLU or ReLU6 as a layer of its own (not the activation argument of a layer)."""
    return isinstance(layer, tf.keras.layers.ReLU) or (
        isinstance(layer, tf.keras.layers.Activation) and getattr(layer.activation, "__name__", "") in ("relu", "relu6")
    )


def _is_relu6_layer(layer):
    """A ReLU layer with the upper limit 6 (MobileNet)."""
    if isinstance(layer, tf.keras.layers.Activation):
        return getattr(layer.activation, "__name__", "") == "relu6"
    max_value = getattr(layer, "max_value", None)
    return max_value is not None and float(max_value) == 6.0


def _is_global_pooling_layer(layer):
    return isinstance(layer, tf.keras.layers.GlobalAveragePooling2D)


def truncate_model(model):
    """Strip host-only reshape/recurrent wrapper layers not mapped to OpenEye hardware."""
    layers = model.layers if hasattr(model, "layers") else model
    return [
        layer
        for layer in layers
        if not isinstance(layer, (tf.keras.layers.Bidirectional, tf.keras.layers.Flatten, tf.keras.layers.Add))
        and not _is_relu_layer(layer)
        and not _is_global_pooling_layer(layer)
        and "pooling" not in layer.name
    ]


def _merge_pooling_layer(layer, previous_layers, next_layers, pooling, concat_axes):
    """Remove a pooling layer from the graph and let the previous conv layer do it.

    The hardware pools the results of a layer right after the quantization, so pooling is an
    option of that layer (pooling[name] = "max") and not a layer of its own. Behind a
    concatenation of channels every branch pools its own results, which gives the same values.
    """
    name = layer.name
    prevs, nexts = previous_layers[name], next_layers[name]
    if "average" in name or "avg" in name:
        raise ValueError(f"Pooling layer '{name}': average pooling is not implemented yet.")
    prev = prevs[0] if prevs else None
    sources = {prev: name}  # layers that do the pooling and their successor
    if prev in concat_axes:
        if concat_axes[prev] not in (-1, 3):
            raise ValueError(f"Pooling layer '{name}': '{prev}' must join channels (axis -1 or 3, not {concat_axes[prev]}).")
        if next_layers[prev] != [name]:
            raise ValueError(f"Pooling layer '{name}': '{prev}' must not have other successors: {next_layers[prev]}.")
        sources = {branch: prev for branch in previous_layers[prev]}
    for source, successor in sources.items():
        if source is None or "conv" not in source or "depthwise" in source or source in pooling:
            raise ValueError(
                f"Pooling layer '{name}' follows {source or 'the model input'}; pooling is only supported directly after "
                "a Conv2D layer or a concatenation of Conv2D layers."
            )
        if next_layers[source] != [successor]:
            raise ValueError(f"Pooling layer '{name}': '{source}' must not have other successors: {next_layers[source]}.")
    size, strides = (tuple(getattr(layer, key, (2, 2))) for key in ("pool_size", "strides"))
    in_shape, out_shape = (tuple(tensor.shape)[1:3] for tensor in (layer.input, layer.output))
    if size != (2, 2) or strides != (2, 2) or out_shape != tuple(s // 2 for s in in_shape) or min(out_shape) < 1:
        raise ValueError(
            f"Pooling layer '{name}': only 2x2 windows with stride 2 and padding 'valid' are supported "
            f"(window {size}, stride {strides}, {in_shape} -> {out_shape})."
        )
    del previous_layers[name], next_layers[name]
    next_layers[prev] = nexts
    for nxt in nexts:
        previous_layers[nxt] = [prev if q == name else q for q in previous_layers[nxt]]
    pooling.update(dict.fromkeys([prev, *sources], "max"))


def _merge_add_layer(layer, previous_layers, next_layers, residual, pooling, position):
    """Remove an add layer (residual connection) from the graph and let the later of its two conv inputs do it.

    That conv ("main") adds the activations of the other input ("skip") to its results while it writes
    them back (residual[main] = skip). Main reads the skip activations, so it is a successor of skip;
    it is not one of its previous layers, because it does not compute with them.
    """
    name = layer.name
    prevs = previous_layers[name]
    if len(prevs) != 2:
        raise ValueError(f"Add layer '{name}': exactly two inputs are supported, not {prevs}.")
    for prev in prevs:
        if "conv" not in prev or "depthwise" in prev:
            raise ValueError(f"Add layer '{name}': both inputs must be Conv2D layers, not '{prev}'.")
    main, skip = sorted(prevs, key=position.get, reverse=True)
    if next_layers[main] != [name]:
        raise ValueError(f"Add layer '{name}': '{main}' must not have other successors: {next_layers[main]}.")
    if main in pooling:
        raise ValueError(f"Add layer '{name}': '{main}' must not be followed by pooling.")
    if main in residual:
        raise ValueError(f"Add layer '{name}': '{main}' already adds the results of '{residual[main]}'.")
    shapes = [tuple(tensor.shape)[1:] for tensor in layer.input]
    if shapes[0] != shapes[1]:
        raise ValueError(f"Add layer '{name}': the inputs have different shapes {shapes}.")
    nexts = next_layers[name]
    if not nexts:
        raise ValueError(f"Add layer '{name}': a residual add as the last layer of the net is not supported.")
    del previous_layers[name], next_layers[name]
    next_layers[main] = nexts
    for nxt in nexts:
        previous_layers[nxt] = [main if q == name else q for q in previous_layers[nxt]]
    next_layers[skip] = [main if q == name else q for q in next_layers[skip]]
    residual[main] = skip


def layer_relus(model):
    """Names of the layers with a ReLU and of those with a ReLU6 as activation argument.

    Other functions are left to the host. The layers with ReLU6 are also in the first set.
    """
    relus, relu6s = set(), set()
    for layer in model.layers:
        if _is_relu_layer(layer) or not any(kind in layer.name for kind in ("conv", "dense")):
            continue
        function = getattr(getattr(layer, "activation", None), "__name__", "linear")
        if function in ("relu", "relu6"):
            relus.add(layer.name)
            if function == "relu6":
                relu6s.add(layer.name)
        elif function != "linear":
            logger.warning("Activation '%s' of layer '%s' is not supported by the hardware and ignored.", function, layer.name)
    return relus, relu6s


def _merge_relu_layer(layer, previous_layers, next_layers, residual, residual_relu, relu, relu6):
    """Remove a ReLU layer from the graph; the layer before it does the ReLU with its results.

    Behind an add it is done after the add (residual_relu), else by the quantizers (relu; ReLU6 also
    in relu6). Max pooling in between does not matter, the order gives the same values.
    """
    name = layer.name
    prevs, nexts = previous_layers[name], next_layers[name]
    prev = prevs[0] if prevs else None
    if prev not in residual and not any(kind in str(prev) for kind in ("conv", "dense")):
        raise ValueError(
            f"ReLU layer '{name}' follows {prev or 'the model input'}; it is only supported behind a conv or dense layer or an add."
        )
    if next_layers[prev] != [name]:
        raise ValueError(f"ReLU layer '{name}': '{prev}' must not have other successors: {next_layers[prev]}.")
    if prev in residual and not nexts:
        raise ValueError(f"ReLU layer '{name}': a residual add as the last layer of the net is not supported.")
    is_relu6 = _is_relu6_layer(layer)
    if any(getattr(layer, key, None) for key in ("negative_slope", "threshold")) or (
        getattr(layer, "max_value", None) is not None and not is_relu6
    ):
        raise ValueError(f"ReLU layer '{name}': negative_slope, threshold and a max_value other than 6 are not supported.")
    if is_relu6 and prev in residual:
        raise ValueError(f"ReLU layer '{name}': a ReLU6 behind a residual add is not supported.")
    del previous_layers[name], next_layers[name]
    next_layers[prev] = nexts
    for nxt in nexts:
        previous_layers[nxt] = [prev if q == name else q for q in previous_layers[nxt]]
    (residual_relu if prev in residual else relu).add(prev)
    if is_relu6:
        relu6.add(prev)


def _merge_global_pooling_layer(layer, previous_layers, next_layers, residual, pooling, global_pooling):
    """Remove a GlobalAveragePooling2D layer from the graph; the conv layer before it does the pooling.

    The hardware averages the results of a layer behind the residual add (global_pooling_unit), so it is
    an option of that layer, like max pooling. Behind an add the layer before it is main (see _merge_add_layer).
    """
    name = layer.name
    prevs, nexts = previous_layers[name], next_layers[name]
    prev = prevs[0] if prevs else None
    if prev is None or "conv" not in prev or "depthwise" in prev:
        raise ValueError(
            f"Global pooling layer '{name}' follows {prev or 'the model input'}; it is only supported directly after a "
            "Conv2D layer or a residual add."
        )
    if next_layers[prev] != [name]:
        raise ValueError(f"Global pooling layer '{name}': '{prev}' must not have other successors: {next_layers[prev]}.")
    if prev in pooling:
        raise ValueError(f"Global pooling layer '{name}': '{prev}' is already followed by max pooling.")
    if prev in residual and not nexts:
        raise ValueError(f"Global pooling layer '{name}': a residual add in the last layer of the net is not supported.")
    if getattr(layer, "data_format", "channels_last") != "channels_last":
        raise ValueError(f"Global pooling layer '{name}': only channels_last is supported.")
    del previous_layers[name], next_layers[name]
    next_layers[prev] = nexts
    for nxt in nexts:
        previous_layers[nxt] = [prev if q == name else q for q in previous_layers[nxt]]
    global_pooling.add(prev)


def data_successors(rel_layers, name):
    """Successors of a layer that compute with its results, i.e. without the layers that only add them."""
    residual = rel_layers.get("Residual", {})
    return [n for n in rel_layers["Next_Layer"].get(name, ()) if residual.get(n) != name]


def build_layer_topology(model):
    """Build directed graph maps ('Previous_Layer', 'Next_Layer') across hardware-mapped layers.

    'Pooling' holds the layers whose results are pooled, with the kind of pooling. For a
    concatenation it only means that its inputs are pooled. 'Residual' maps a conv layer that does
    a residual add to the layer whose results it adds (see _merge_add_layer); 'Residual_Relu' holds
    those with a ReLU behind the add, 'Relu' the layers with a ReLU of their own results ('Relu6' those
    of them with the upper limit 6), 'Global_Pooling' the layers whose results are averaged.
    """
    previous_layers = {layer.name: [] for layer in model.layers}
    next_layers = {layer.name: [] for layer in model.layers}

    for layer in model.layers:
        inputs = layer.input if isinstance(layer.input, list) else [layer.input]
        for tensor in inputs:
            if hasattr(tensor, "_keras_history"):
                prev_layer = tensor._keras_history[0]
                next_layers.setdefault(prev_layer.name, [])
                previous_layers.setdefault(prev_layer.name, [])
                previous_layers[layer.name].append(prev_layer.name)
                next_layers[prev_layer.name].append(layer.name)

    for layer in model.layers:
        if not isinstance(layer, tf.keras.layers.Flatten):
            continue
        name = layer.name
        prevs = previous_layers.pop(name, [])
        nexts = next_layers.pop(name, [])
        for prev in prevs:
            next_layers[prev] = [n for n in next_layers[prev] if n != name] + nexts
        for nxt in nexts:
            previous_layers[nxt] = [q for q in previous_layers[nxt] if q != name] + prevs

    # A ReLU directly behind a conv or dense layer first, so that a pooling layer behind it finds that layer.
    residual, residual_relu = {}, set()
    relu, relu6 = layer_relus(model)
    for layer in model.layers:
        if _is_relu_layer(layer) and any(kind in "".join(previous_layers[layer.name]) for kind in ("conv", "dense")):
            _merge_relu_layer(layer, previous_layers, next_layers, residual, residual_relu, relu, relu6)

    pooling = {}
    concat_axes = {layer.name: layer.axis for layer in model.layers if isinstance(layer, tf.keras.layers.Concatenate)}
    for layer in model.layers:
        if "pooling" in layer.name and not _is_global_pooling_layer(layer):
            _merge_pooling_layer(layer, previous_layers, next_layers, pooling, concat_axes)

    position = {layer.name: index for index, layer in enumerate(model.layers)}
    for layer in model.layers:
        if isinstance(layer, tf.keras.layers.Add):
            _merge_add_layer(layer, previous_layers, next_layers, residual, pooling, position)
        elif _is_relu_layer(layer) and layer.name in previous_layers:
            _merge_relu_layer(layer, previous_layers, next_layers, residual, residual_relu, relu, relu6)

    # Global pooling last: behind an add it follows main only after the add is merged.
    global_pooling = set()
    for layer in model.layers:
        if _is_global_pooling_layer(layer):
            _merge_global_pooling_layer(layer, previous_layers, next_layers, residual, pooling, global_pooling)

    return {
        "Previous_Layer": previous_layers, "Next_Layer": next_layers, "Pooling": pooling,
        "Residual": residual, "Residual_Relu": residual_relu, "Relu": relu, "Relu6": relu6,
        "Global_Pooling": global_pooling,
    }


def _log_relu(calculated_results, lpar):
    """Log how many results the ReLU changes; 0 means that a test does not cover it."""
    psums = calculated_results.values() if isinstance(calculated_results, dict) else calculated_results
    values = np.concatenate([np.asarray(p).ravel() for p in psums])
    logger.info("ReLU of %s: %d of %d results clipped.", lpar.layer_name, int((values < 0).sum()), values.size)
    if lpar.relu_max < 127:  # ReLU6: the largest INT8 value is plain ReLU
        plain = copy.copy(lpar)
        plain.relu = 0
        quantized = slo.quantize_dict(calculated_results, plain)
        quantized = np.concatenate([np.asarray(q).ravel() for q in (quantized.values() if isinstance(quantized, dict) else quantized)])
        logger.info("ReLU6 of %s: %d of %d results limited to %d.", lpar.layer_name, int((quantized > lpar.relu_max).sum()),
                    quantized.size, lpar.relu_max)


def build_edge_to_slot_map(rel_layers):
    edge_to_slot = {}
    for target_layer, prev_layers in rel_layers["Previous_Layer"].items():
        for slot_idx, src_layer in enumerate(prev_layers):
            edge_to_slot[(src_layer, target_layer)] = slot_idx
    return edge_to_slot


def find_shared_iacts(order, rel_layers):
    """Layers whose activations share the iact buffer with those of another branch.

    Activations lie in the buffer from the layer that writes them to the last layer that reads
    them. Activations from the host are only there while their layer reads them. Where two of
    them are stored at the same time, each gets its own part of the buffer (BRANCHES). All
    others may use the whole buffer.

    Returns (layers with shared input, layers with shared output).
    """
    def on_hardware(name):
        return any(kind in name for kind in ("conv", "dense", "gemm", "matmul"))

    def readers(name):
        found = []
        for layer in rel_layers["Next_Layer"].get(name, ()):
            found += [layer] if on_hardware(layer) else readers(layer)
        return found

    # (first time, last time, writing layer, reading layers); layer n reads at 2n and writes at 2n + 1.
    # A layer with a residual add reads the skip activations until it has written its results.
    residual = rel_layers.get("Residual", {})
    host_skip = rel_layers.get("Host_Skip", set())
    step = {name: 2 * n for n, name in enumerate(order)}
    stored = []
    for name in order:
        targets = readers(name)
        if on_hardware(name) and name not in rel_layers["Host_Output"]:
            if targets:
                last = max(step[t] + int(residual.get(t) == name) for t in targets)
                stored.append((step[name] + 1, last, name, targets))
        elif on_hardware(name) or "input" in name:
            # Activations from the host are stored while their layer reads them. If they are also the
            # skip activations of a residual add on the chip (Host_Skip), until that layer has written
            # its results. Skip activations that the host adds never come back to the chip.
            mains = [t for t in targets if residual.get(t) == name]
            for t in targets:
                if residual.get(t) != name:
                    last = max([step[t]] + [step[m] + 1 for m in mains if name in host_skip])
                    stored.append((step[t], last, None, [t]))

    shared_inputs, shared_outputs = set(), set()
    for i, (first, last, writer, targets) in enumerate(stored):
        if any(i != j and first <= other[1] and other[0] <= last for j, other in enumerate(stored)):
            shared_inputs.update(targets)
            shared_outputs.add(writer)
    return shared_inputs, shared_outputs


def build_layer_parameters(model, params, rel_layers):
    """Compute the LayerParameters of all layers, last layer first.

    Normally a layer gets its activations from the previous one on the chip. If the results or
    the activations do not fit there, the previous layer sends its results to the host
    (rel_layers["Host_Output"]), which returns them with the stream of the next layer.

    A residual add (rel_layers["Residual"]) runs on the chip if both its layers keep their results
    there and the skip activations lie in another part of the iact buffer than the activations of
    the adding layer. Otherwise both layers send their results to the host, which adds them.
    """
    host_output = rel_layers["Host_Output"] = set()
    residual = rel_layers.get("Residual", {})
    if residual and not (params.SERIAL and params.RESIDUAL_ENABLED and params.BRANCHES > 1):
        for main, skip in residual.items():
            logger.info("Residual add of '%s' and '%s' on the host (RESIDUAL_ENABLED=%d, BRANCHES=%d).",
                        main, skip, params.RESIDUAL_ENABLED, params.BRANCHES)
            host_output |= {main, skip}
    host_skip = rel_layers["Host_Skip"] = set()
    while True:
        rel_layers["Shared_Iacts"] = find_shared_iacts([layer.name for layer in model], rel_layers)
        if params.BRANCHES == 1 and rel_layers["Shared_Iacts"][1]:
            raise ValueError("The net has parallel branches, their activations need BRANCHES=2 or more.")
        layer_parameters = {}
        for layer_number, layer in reversed(list(enumerate(model))):
            lpar = lp.LayerParameters(layer_parameters, layer, params, rel_layers, layer_number)
            layer_parameters[lpar.layer_name] = lpar

        new = {name for name, lpar in layer_parameters.items() if lpar.needs_host_output}
        for name, lpar in layer_parameters.items():
            if lpar.needs_host_input:
                new.update(rel_layers["Previous_Layer"][name])
        old_host_skip = set(host_skip)
        for main, skip in residual.items():
            pair = {main, skip}
            if pair <= host_output:
                continue
            if main not in new | host_output and skip in new | host_output and _host_skip_usable(
                layer_parameters, rel_layers, main, skip, new | host_output
            ):
                if skip not in host_skip:
                    logger.info("Residual add of '%s' and '%s' on the chip: the activations that the host sends for '%s' "
                                "stay in the iact buffer as skip activations.", main, skip, data_successors(rel_layers, skip)[0])
                host_skip.add(skip)
                continue
            host_skip.discard(skip)
            if pair & (new | host_output):
                logger.info("Residual add of '%s' and '%s' on the host: one of them sends its results there.", main, skip)
                new |= pair
            elif layer_parameters[skip].choose_iact_storage_output == layer_parameters[main].choose_iact_storage_input:
                logger.info("Residual add of '%s' and '%s' on the host: both use part %d of the iact buffer.",
                            main, skip, layer_parameters[main].choose_iact_storage_input)
                new |= pair
        new -= host_output
        if not new and host_skip == old_host_skip:
            _set_residual_registers(layer_parameters, residual, host_output, rel_layers)
            return layer_parameters
        for name in sorted(new):
            consumers = data_successors(rel_layers, name)
            residual_only = not consumers and name in residual.values()
            if not residual_only and (not any(kind in name for kind in ("conv", "dense")) or len(consumers) != 1 or (
                rel_layers["Previous_Layer"][consumers[0]] != [name]
                or not any(kind in consumers[0] for kind in ("conv", "dense"))
            )):
                raise ValueError(
                    f"The results of layer '{name}' do not fit into the on-chip buffers for {consumers}. Sending them "
                    "through the host is only supported for conv and dense layers with one conv or dense successor."
                )
            logger.info("Results of layer '%s' for '%s' go through the host.", name, consumers[0] if consumers else "the residual add")
        host_output |= new


def _host_skip_usable(layer_parameters, rel_layers, main, skip, to_host):
    """Whether the skip activations of a residual add can be the activations that the host sends to the chip.

    If the skip layer sends its results to the host, the host sends them back as the input of the one
    layer that computes with them (reader). If that input lies in the iact buffer as a whole (no tiles
    along the rows), it can stay there until main has added it, so the add stays on the chip.
    """
    readers = data_successors(rel_layers, skip)
    if len(readers) != 1 or readers[0] == main or readers[0] in to_host:
        return False
    reader = layer_parameters[readers[0]]
    if "conv" not in reader.layer_name or "depthwise" in reader.layer_name or rel_layers["Previous_Layer"][reader.layer_name] != [skip]:
        return False
    if reader.needs_host_input or reader.fully_connected:
        return False
    return not any(getattr(tile, "tile", None) and tile.tile[1] < reader.psum_size_y for tile in reader.tiles)


def residual_skip_part(layer_parameters, rel_layers, main):
    """Part of the iact buffer that holds the skip activations of main's residual add."""
    skip = rel_layers["Residual"][main]
    if skip in rel_layers.get("Host_Skip", ()):  # the input of the layer that reads skip's results, sent by the host
        return int(layer_parameters[data_successors(rel_layers, skip)[0]].choose_iact_storage_input)
    return int(layer_parameters[skip].choose_iact_storage_output)


def _set_residual_registers(layer_parameters, residual, host_output, rel_layers):
    """Registers of the layers that do a residual add on the chip, also in all their tiles."""
    for main, skip in residual.items():
        if main in host_output:
            continue
        for lpar in [layer_parameters[main], *layer_parameters[main].tiles]:
            lpar.residual_add = 1
            lpar.residual_buffer = residual_skip_part(layer_parameters, rel_layers, main)


def load_benchmark_model(
    layer_mode,
    filters,
    kernelsize_x,
    kernelsize_y,
    inputsize_x,
    inputsize_y,
    strides,
    channels,
    outputsize,
    models_dir: Path | None = None,
):
    """Build or load the Keras model according to environment settings."""
    try:
        use_random = int(os.environ["USE_RANDOM_VALUES"])
    except Exception:
        use_random = 1
        logger.debug("USE_RANDOM_VALUES set to 1")

    gtu.select_gpu(0)

    if use_random:
        model = data_create.create_net(
            layer_mode,
            filters,
            kernelsize_x,
            kernelsize_y,
            inputsize_x,
            inputsize_y,
            strides,
            channels,
            outputsize,
        )
    else:
        if models_dir is None:
            models_dir = Path(__file__).resolve().parents[2] / "models"
        if str(models_dir) not in sys.path:
            sys.path.append(str(models_dir))
        from mnist_conv_net import SimpleMNISTConvNet

        model = SimpleMNISTConvNet()
        model = o2m.get_model(model)

    model = model_rewrite.rewrite_model(model)
    rel_layers = build_layer_topology(model)
    trunc_model = truncate_model(model)

    if os.environ.get("OPENEYE_EXPECT_LAYERS"):
        expected_layers = int(os.environ["OPENEYE_EXPECT_LAYERS"])
        assert len(trunc_model) == expected_layers, (
            f"{layer_mode}: expected {expected_layers} layers, got {len(trunc_model)}"
        )

    return trunc_model, rel_layers


def _is_standard_conv(name):
    return "conv" in str(name) and "depthwise" not in str(name)


def _log_layer_summaries(layer_parameters):
    """Log compact per-layer parameter summaries and optional full PAGU parameter dumps."""
    if os.environ.get("DUMP_LAYER_PARAMS"):
        extra_keys = {
            "iact_x_line_repetitions",
            "iact_rotation",
            "iact_group_rows",
            "psum_rotation",
            "iact_words_per_compute",
            "needed_Iact_writes",
            "channel_div_trans",
            "used_channels",
            "diff_iact_layer",
            "needed_wght_cycles",
            "iact_repetitions_per_write",
            "used_Y_cluster",
            "y_lines_per_calculation",
            "different_kernels_per_calculation",
            "padding_y",
            "padding_x",
            "strideY",
            "used_X_cluster",
            "iact_x_add_up",
            "psum_size_y",
            "psum_size_x",
            "filters",
            "fsm_psum_limit",
            "used_psum_per_PE",
            "iact_size_x",
            "iact_size_y",
            "diff_iact_layer_next_layer",
            "psum_storage_cycles",
        }
        for n, lpar in enumerate(layer_parameters.values()):
            fields = sorted(
                k
                for k in vars(lpar)
                if k.startswith(("iact_read_", "iact_write_", "psum_pagu_")) or k in extra_keys
            )
            logger.info("layerparams %d: %s", n, " ".join(f"{k}={getattr(lpar, k)}" for k in fields))

    for lpar in layer_parameters.values():
        logger.info(
            "layer %s: in=%sx%s ch=%s filters=%s send_values_out=%s "
            "store_in_psum=%s transmissions=%s output_cycles=%s psum_output_words=%s "
            "used_Y_cluster=%s used_X_cluster=%s",
            lpar.layer_name,
            getattr(lpar, "iact_size_x", "?"),
            getattr(lpar, "iact_size_y", "?"),
            getattr(lpar, "channels", "?"),
            getattr(lpar, "filters", "?"),
            lpar.send_values_out,
            getattr(lpar, "store_in_psum", "?"),
            getattr(lpar, "needed_total_transmissions", "?"),
            getattr(lpar, "output_cycles", "?"),
            getattr(lpar, "psum_output_words", "?"),
            getattr(lpar, "used_Y_cluster", "?"),
            getattr(lpar, "used_X_cluster", "?"),
        )


def _apply_debug_dram_overrides(dram: DRAM.DRAMContents, model, layer_parameters):
    """Apply vectorized debug overrides to NumPy-backed DRAM buffers when requested via env vars."""
    env = os.environ
    first_layer = model[0].name

    if env.get("OPENEYE_ZERO_IACTS"):
        dram.fmap[first_layer][0].fill(0)
        logger.info("OPENEYE_ZERO_IACTS: layer-0 input zeroed")

    if env.get("OPENEYE_CONST_IACTS"):
        const_iact = int(env["OPENEYE_CONST_IACTS"])
        dram.fmap[first_layer][0].fill(const_iact)
        logger.info("OPENEYE_CONST_IACTS: layer-0 input set to %d", const_iact)

    if env.get("OPENEYE_CONST_WGHTS"):
        const_wght = int(env["OPENEYE_CONST_WGHTS"])
        for w in dram.weights.values():
            w.fill(const_wght)
        logger.info("OPENEYE_CONST_WGHTS: all weights set to %d", const_wght)

    if env.get("OPENEYE_ASYMMETRIC_KERNEL"):
        for params in layer_parameters.values():
            if not _is_standard_conv(params.layer_name):
                continue
            w = dram.weights[params.layer_name]
            ky, kx = w.shape[2], w.shape[3]
            pattern = (1 + np.arange(kx)[None, :] + kx * np.arange(ky)[:, None]).astype(DRAM.DRAM_DTYPE)
            w[:] = pattern[None, None, :, :]
        logger.info("OPENEYE_ASYMMETRIC_KERNEL: weight[y][x] = 1 + x + kernel_width*y")

    if env.get("OPENEYE_MIX_WEIGHTS"):
        for params in layer_parameters.values():
            if not _is_standard_conv(params.layer_name):
                continue
            w = dram.weights[params.layer_name]
            c_dim, f_dim = w.shape[0], w.shape[1]
            pattern = (1 + np.arange(c_dim)[:, None] + 5 * np.arange(f_dim)[None, :]).astype(DRAM.DRAM_DTYPE)
            w[:] = pattern[:, :, None, None]
        logger.info("OPENEYE_MIX_WEIGHTS: weight[c][f] = 1 + c + 5*f")

    if env.get("OPENEYE_RAMP_IACTS"):
        arr = dram.fmap[first_layer][0]
        idx = np.arange(arr.size, dtype=DRAM.DRAM_DTYPE)
        if env.get("OPENEYE_RAMP_MULT"):
            mult = int(env["OPENEYE_RAMP_MULT"])
            vals = ((idx * mult) % 61) + 1
        else:
            vals = (idx % 100) + 1
        arr[:] = vals.reshape(arr.shape)
        logger.info("OPENEYE_RAMP_IACTS: layer-0 input set to 1..N in flat order")

    if env.get("OPENEYE_BIAS_STEP"):
        step = int(env["OPENEYE_BIAS_STEP"])
        for name, bias in dram.bias.items():
            if bias.size > 0:
                dram.bias[name] = 1 + step * np.arange(bias.size, dtype=DRAM.DRAM_DTYPE)
        logger.info("OPENEYE_BIAS_STEP: bias[f] = 1 + %d*f", step)

    if env.get("DUMP_INPUT_IACTS"):
        try:
            flat = np.asarray(dram.fmap[first_layer][0]).ravel()
            logger.info("layer-0 input activations (first 34): %s", flat[:34].tolist())
        except Exception as exc:
            logger.info("could not flatten layer-0 input (%s)", type(exc).__name__)


def _calibrate_quantization(lpar, layer, calculated_results, target=64, percentile=99.9):
    """OPENEYE_CALIBRATE_QUANT=1: choose the shift of a layer without own factors from its psums.

    The default shift assumes activations over the whole INT8 range; with random weights deep nets
    then shrink to all zeros after a few layers and test nothing. Like a calibration, this maps the
    given percentile of the psums (positive ones behind a ReLU) to about `target`. All filters keep
    factor 1 and get the same shift, also in every tile (unused entries stay [0, 0]).
    """
    if not int(os.environ.get("OPENEYE_CALIBRATE_QUANT", 0) or 0) or os.environ.get("OPENEYE_VARY_QUANT"):
        return
    if getattr(layer, "quantization_factor", None) is not None or not getattr(lpar, "quantize", None):
        return
    if isinstance(calculated_results, dict):
        calculated_results = [calculated_results[f] for f in sorted(calculated_results)]
    values = np.asarray(calculated_results, dtype=np.int64).ravel()
    values = values[values > 0] if lpar.relu else np.abs(values)
    if values.size == 0:
        return
    level = float(np.percentile(values, percentile))
    shift = max(0, math.ceil(math.log2(level / target))) if level > target else 0
    for params in [lpar] + list(getattr(lpar, "tiles", None) or []):
        params.quantize = [[1, shift] if int(q[0]) != 0 else list(q) for q in params.quantize]
    logger.info("Quantization of '%s' calibrated: shift %d (%.1f percentile of the psums: %d).",
                lpar.layer_name, shift, percentile, int(level))


def precompute_model_artifacts(
    model,
    rel_layers,
    sparse_iacts: int,
    sparse_wghts: int,
    serial: int = 1,
    output_dir: str = "demo/",
    write_files: bool = True,
) -> ModelExecutionPlan:
    """
    Generate all layer parameters, NumPy DRAM contents, golden reference outputs,
    packed IACT preload images, and DMA bitstreams upfront before starting RTL simulation.
    """
    t_stamp = time_stamper.time_stamper()
    openeye_parameter = oep.get_oep(serial)
    t_stamp.timestamp("OpenEye parameters set.", logger)

    abs_demo_dir = os.path.abspath(output_dir)
    if write_files:
        os.makedirs(abs_demo_dir, exist_ok=True)
        gtu.delete_files_in_directory(abs_demo_dir)

    # 1. Reverse topological pass: propagate downstream channel requirements upstream
    layer_parameters = build_layer_parameters(model, openeye_parameter, rel_layers)

    _log_layer_summaries(layer_parameters)

    # 2. Initialize NumPy-backed DRAM and populate initial activations/weights/biases
    seed = int(os.environ["OPENEYE_SEED"]) if os.environ.get("OPENEYE_SEED") else None
    dram = DRAM.DRAMContents(model, layer_parameters, rel_layers, seed=seed)
    t_stamp.timestamp("Initialized DRAM.", logger)
    dram.write_initial_data_to_dram(
        model, layer_parameters, sparse_iacts, sparse_wghts, rel_layers, seed=seed
    )
    _apply_debug_dram_overrides(dram, model, layer_parameters)

    edge_to_slot = build_edge_to_slot_map(rel_layers)

    # Fan-out initial input activations into branch slots if needed
    if model and "input" in model[0].name:
        input_name = model[0].name
        for output_layer in rel_layers["Next_Layer"][input_name]:
            target_slot = edge_to_slot[(input_name, output_layer)]
            if 0 < target_slot < len(dram.fmap[output_layer]):
                dram.fmap[output_layer][target_slot] = tum.fill_dram_with_ref(
                    dram.fmap[input_name][0],
                    dram.fmap[output_layer][target_slot],
                    layer_parameters[input_name],
                    layer_parameters[output_layer],
                )

    # Map: target_layer_name -> {branch_idx: packed_ram_words}
    pending_iact_preload: dict[str, dict[int, list[int]]] = {}
    # Residual add: adding layer -> {branch_idx: packed words} of the skip activations, and their values
    pending_residual_preload: dict[str, dict[int, list[int]]] = {}
    residual_skip_results: dict[str, Any] = {}
    residual = rel_layers.get("Residual", {})

    # 3. Forward topological pass: compute golden references & DMA streams for ALL layers
    artifacts: list[LayerArtifact] = []
    for layer_number, layer in enumerate(model):
        layer_name = layer.name
        lpar = layer_parameters[layer_name]
        next_layers = rel_layers["Next_Layer"][layer_name]
        is_output_layer = len(next_layers) == 0

        calculated_results = tum.collect_results(lpar, dram, openeye_parameter.SERIAL)
        if lpar.use_layer_on_hw:
            _calibrate_quantization(lpar, layer, calculated_results)

        output_order = None
        streams = []
        if lpar.use_layer_on_hw:
            dram_layer_content = [
                dram.fmap[layer_name],
                dram.weights[layer_name],
                dram.bias[layer_name],
            ]
            output_order = tum.make_ref(
                openeye_parameter, lpar, layer_name, dram, calculated_results
            )
            streams = tum.write_stream(
                openeye_parameter, lpar, dram_layer_content, 0, 0
            )
            if write_files:
                for layer_repetition in range(lpar.needed_total_transmissions):
                    gtu.create_stream_file(streams[layer_repetition], lpar, layer_repetition)

        preload_map = pending_iact_preload.get(layer_name)
        preload_branch = next(iter(preload_map), 0) if preload_map else 0
        ref_snapshot = copy.deepcopy(calculated_results)

        quantized_results = calculated_results
        target_slots: list[tuple[str, int]] = []
        if lpar.quantize_output:
            quantized_results = slo.global_average_pool(slo.quantize_results(calculated_results, lpar), lpar)
        if lpar.relu:
            _log_relu(calculated_results, lpar)
        forward_results = quantized_results  # activations of the next layers
        if ("input" not in layer_name) and not is_output_layer:
            if "add" not in layer_name and "concat" not in layer_name:
                quantized_results = slo.quantize_results(calculated_results, lpar)
                forward_results = quantized_results
            if getattr(lpar, "residual_skip", None):
                # The results plus the skip activations; on the chip already in the iact buffer.
                forward_results = slo.residual_add(quantized_results, residual_skip_results[lpar.residual_skip], lpar)
                if lpar.residual_add:
                    quantized_results = forward_results
            if lpar.global_pooling:
                # Behind the residual add (global_pooling_unit); the host never adds before it
                forward_results = slo.global_average_pool(forward_results, lpar)
                quantized_results = slo.global_average_pool(quantized_results, lpar)

            if "concat" in layer_name:
                # Concat does not run on hardware; forward each incoming branch's preloaded
                # IACT RAM words into its respective storage half on the downstream layer.
                incoming_branches = pending_iact_preload.get(layer_name, {})
                for output_layer in next_layers:
                    target_slot = edge_to_slot[(layer_name, output_layer)]
                    target_slots.append((output_layer, target_slot))
                    dram.fmap[output_layer][target_slot] = tum.fill_dram_with_ref(
                        quantized_results,
                        dram.fmap[output_layer][target_slot],
                        lpar,
                        layer_parameters[output_layer],
                    )
                    if incoming_branches:
                        dest = pending_iact_preload.setdefault(output_layer, {})
                        for b_idx, words in incoming_branches.items():
                            dest[b_idx] = words
            else:
                packed_words = rtl_test_utils._to_ram_format(
                    rtl_test_utils._iact_buffer_words(openeye_parameter, lpar, forward_results),
                    openeye_parameter,
                    lpar,
                )
                out_branch = int(getattr(lpar, "choose_iact_storage_output", 0))

                for output_layer in next_layers:
                    if residual.get(output_layer) == layer_name:
                        # Skip activations of a residual add: not an input of output_layer.
                        residual_skip_results[layer_name] = forward_results
                        size_x, size_y = lpar.result_size()
                        dram.fmap[f"residual:{layer_name}"] = [tum.fill_dram_with_ref(
                            forward_results, np.zeros((int(lpar.filters), size_x, size_y), dtype=DRAM.DRAM_DTYPE),
                            lpar, layer_parameters[output_layer],
                        )]
                        if not lpar.output_to_host:
                            target_slots.append((output_layer, -1))
                        if layer_parameters[output_layer].residual_add and packed_words is not None:
                            # With Host_Skip the host sent them as the input of another layer (residual_buffer).
                            part = int(layer_parameters[output_layer].residual_buffer)
                            pending_residual_preload.setdefault(output_layer, {})[part] = packed_words
                        continue
                    target_slot = edge_to_slot[(layer_name, output_layer)]
                    target_slots.append((output_layer, target_slot))
                    dram.fmap[output_layer][target_slot] = tum.fill_dram_with_ref(
                        forward_results,
                        dram.fmap[output_layer][target_slot],
                        lpar,
                        layer_parameters[output_layer],
                    )
                    if packed_words is not None:
                        branch_key = target_slot if "concat" in output_layer else out_branch
                        pending_iact_preload.setdefault(output_layer, {})[branch_key] = packed_words

        artifacts.append(
            LayerArtifact(
                layer_number=layer_number,
                layer_name=layer_name,
                lpar=lpar,
                is_output_layer=is_output_layer,
                next_layers=list(next_layers),
                target_slots=target_slots,
                ref_results=ref_snapshot,
                quantized_results=quantized_results,
                output_order=output_order,
                streams=streams,
                preloaded_iact_words=preload_map,
                iact_input_branch=preload_branch,
                residual_iact_words=pending_residual_preload.get(layer_name) if lpar.residual_add else None,
            )
        )

    t_stamp.timestamp(
        f"Precomputed all {len(artifacts)} layer references and streams.", logger
    )
    return ModelExecutionPlan(
        openeye_parameter=openeye_parameter,
        layer_parameters=layer_parameters,
        rel_layers=rel_layers,
        dram=dram,
        artifacts=artifacts,
        demo_dir=abs_demo_dir,
    )


def _sanitize_dir_name(name: str) -> str:
    """Sanitize a Keras/ONNX layer name for safe filesystem directory usage."""
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(name)).strip("_") or "layer"


def save_execution_plan(plan: ModelExecutionPlan, output_dir: str = "demo/") -> Path:
    """Persist precomputed ModelExecutionPlan and list of hardware layer indices/names to disk."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    plan_file = out_path / "plan.pkl"
    with open(plan_file, "wb") as f:
        pickle.dump(plan, f, protocol=pickle.HIGHEST_PROTOCOL)

    hw_arts = [art for art in plan.artifacts if art.lpar.use_layer_on_hw]
    hw_indices = [str(art.layer_number) for art in hw_arts]
    hw_entries = [
        f"{art.layer_number}:{art.layer_number}_{_sanitize_dir_name(art.layer_name)}"
        for art in hw_arts
    ]

    (out_path / "hw_layers.txt").write_text(" ".join(hw_indices) + "\n", encoding="utf-8")
    (out_path / "hw_layer_entries.txt").write_text(" ".join(hw_entries) + "\n", encoding="utf-8")
    logger.info("Saved execution plan to %s (HW layers: %s)", plan_file, hw_entries)
    return plan_file


class _PlanUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module == "__main__" and name in globals():
            return globals()[name]
        return super().find_class(module, name)


def load_execution_plan(plan_path):
    with open(plan_path, "rb") as f:
        return _PlanUnpickler(f).load()


def run_precompute_only(output_dir: str = "demo/") -> ModelExecutionPlan:
    """Standalone entry point to generate all references, stream files, and plan.pkl without RTL sim."""
    raw_level = os.getenv("LOGGER_LEVEL")
    level = int(raw_level) if raw_level else logging.INFO
    logging.basicConfig(level=level, format="%(levelname)-8s %(name)-20s %(message)s")
    (
        _,
        layer_mode,
        filters,
        kernelsize_x,
        kernelsize_y,
        inputsize_x,
        inputsize_y,
        outputsize,
        strides,
        channels,
        sparse_iacts,
        sparse_wghts,
    ) = envvars_to_vars()

    trunc_model, rel_layers = load_benchmark_model(
        layer_mode,
        filters,
        kernelsize_x,
        kernelsize_y,
        inputsize_x,
        inputsize_y,
        strides,
        channels,
        outputsize,
    )
    plan = precompute_model_artifacts(
        model=trunc_model,
        rel_layers=rel_layers,
        sparse_iacts=sparse_iacts,
        sparse_wghts=sparse_wghts,
        serial=1,
        output_dir=output_dir,
        write_files=True,
    )
    save_execution_plan(plan, output_dir=output_dir)
    return plan


def main():
    parser = argparse.ArgumentParser(description="Precompute OpenEye model execution plan.")
    parser.add_argument("--out", default="demo/", help="Output directory for plan and stream files")
    args = parser.parse_args()
    run_precompute_only(output_dir=args.out)


if __name__ == "__main__":
    main()