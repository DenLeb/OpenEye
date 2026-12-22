# This file is part of the OpenEye project.
# © Fachhochschule Dortmund – University of Applied Sciences and Arts (until 2025), Universität Duisburg-Essen (since 2025).
# SPDX-License-Identifier: SHL-2.1
# For more details, see the LICENSE file in the root directory of this project.
"""Global average pooling (global_pooling_unit.v, GLOBAL_POOLING) and ReLU6 (register relu_max).

GlobalAveragePooling2D is an option of the conv layer before it, also behind a residual add (ResNet).
LAYER=GAP_Net: two convs, GAP, Dense (GAP_LAST=1 without the Dense layer, GAP_RELU6=1 with ReLU6);
LAYER=ResNet and LAYER=MobileNet are the small versions of these nets. "isolated" runs every layer on
its own with all PE checks, "chained" the whole net. Run in parallel with `pytest -n 16`.
"""

import re

import pytest
import tensorflow as tf

from make_runner import check_isolated, run_make
from open_eye import execution_plan

L = tf.keras.layers
GAP = dict(LAYER="GAP_Net", INPUT_CHANNELS=4, INPUT_SIZE_X=8, INPUT_SIZE_Y=8, NUM_FILTERS=8, OUTPUT_SIZE=16)
SMALL = dict(CLUSTER_ROWS=1, CLUSTER_COLUMNS=1)
LARGE = dict(CLUSTER_ROWS=2, CLUSTER_COLUMNS=2)
RESNET = dict(LAYER="ResNet", INPUT_CHANNELS=4, OUTPUT_SIZE=10, BRANCHES=2, RESIDUAL_ENABLED=1, STRIDE_ENABLED=1,
              RESNET_INPUT_SIZE=17, RESNET_STAGES=2, RESNET_ALPHA=0.5)
MOBILENET = dict(LAYER="MobileNet", INPUT_CHANNELS=4, OUTPUT_SIZE=10, STRIDE_ENABLED=1, DEPTHWISE_ENABLED=1,
                 MOBILENET_INPUT_SIZE=32, MOBILENET_BLOCKS=4)

# id, settings, chained too
CASES = [
    ("gap_1x1", GAP | SMALL, True),
    ("gap_2x2", GAP | LARGE, True),
    # 7x5 pixels: a filter pair ends in the middle of a word; 6 filters: a single average is flushed
    ("gap_odd_last", GAP | LARGE | dict(INPUT_SIZE_X=7, INPUT_SIZE_Y=5, GAP_FILTERS=6, GAP_LAST=1), True),
    ("gap_relu6_saturated", GAP | LARGE | dict(GAP_RELU6=1, GAP_LAST=1, OPENEYE_GAP_SCALE=6, OPENEYE_VARY_QUANT=1), True),
    ("gap_filter_tiles", GAP | LARGE | dict(NUM_FILTERS=64, BUFFER_WIDTH_WGHT=12, OPENEYE_BIAS_STEP=1000), True),
    ("gap_stall", GAP | LARGE | dict(GAP_LAST=1, INPUT_SIZE_X=16, OPENEYE_READY_PERCENT=50), True),
    ("resnet_2x2", RESNET | LARGE, True),
    # The 1x1 shortcut with stride 2 runs as a 2x2 kernel with zeros (model_rewrite.py): the 1x1 kernel failed
    # on 1x1 clusters, and even sizes left the last column out
    ("resnet_1x1", RESNET | SMALL, True),
    ("resnet_even_1x1", RESNET | SMALL | dict(RESNET_INPUT_SIZE=16), True),
    ("resnet_even_2x2", RESNET | LARGE | dict(RESNET_INPUT_SIZE=16), True),
    ("resnet_no_bn", RESNET | LARGE | dict(RESNET_BN=0), False),
    ("mobilenet_1x1", MOBILENET | SMALL, True),
    ("mobilenet_no_bn", MOBILENET | SMALL | dict(MOBILENET_BN=0), False),
]


def _check_log(log, settings):
    if settings.get("LAYER") in ("ResNet", "MobileNet"):
        bn = int(settings.get(settings["LAYER"].upper() + "_BN", 1))
        assert bool(re.search(r"BatchNormalization \S+ folded into", log)) == bool(bn), "batch normalization folding"
    if settings.get("LAYER") == "ResNet":
        assert re.search(r"kernel \(1, 1\) with stride \(2, 2\) computed as \(2, 2\) kernel", log), "1x1 shortcut not widened"
    if settings.get("LAYER") == "ResNet":
        # One add per block (a tiled layer logs every tile), all on the chip
        adds = set(re.findall(r"Residual add of (\S+) and \S+ on the chip \(part", log))
        blocks = settings["RESNET_STAGES"] * settings.get("RESNET_BLOCKS", 1)
        assert len(adds) == blocks and not re.search(r"Residual add of \S+ and \S+ on the host", log), f"adds: {adds}"
    if settings.get("GAP_RELU6") or settings.get("LAYER") == "MobileNet":
        limited = [int(n) for n in re.findall(r"ReLU6 of \S+: (\d+) of \d+ results limited", log)]
        assert limited and any(limited), "no result above the ReLU6 limit, the ReLU6 is not tested"


def _id(case):
    return (case.values[0] if hasattr(case, "values") else case)[0]


def _chained(case):
    return not hasattr(case, "values") and case[2]


@pytest.mark.parametrize("case", CASES, ids=[_id(c) for c in CASES])
def test_global_pooling_isolated(tmp_path, case):
    _, settings, _ = case
    _check_log(check_isolated(tmp_path, **settings), settings)


@pytest.mark.parametrize("case", [c for c in CASES if _chained(c)], ids=[_id(c) for c in CASES if _chained(c)])
def test_global_pooling_chained(tmp_path, case):
    _, settings, _ = case
    code, log = run_make(tmp_path, "run", ISOLATED_LAYER_TRIALS=0, **settings)
    assert code == 0 and "FAIL=0" in log, f"Files: {tmp_path / 'workspace'}\n{log[-5000:]}"
    _check_log(log, settings)


def test_global_pooling_disabled_raises(tmp_path):
    """Without the hardware the pooling must not be left out silently."""
    code, log = run_make(tmp_path, "run", GLOBAL_POOLING=0, **(GAP | SMALL))
    assert code != 0 and "GLOBAL_POOLING=0" in log


def test_global_pooling_behind_host_add_raises(tmp_path):
    """The host adds after the hardware has averaged, so this order must raise an error."""
    code, log = run_make(tmp_path, "run", **(RESNET | LARGE | dict(RESIDUAL_ENABLED=0)))
    assert code != 0 and "global pooling behind a residual add that the host does" in log


# --- Topology (no simulation) ---------------------------------------------------------------------

def _topology(build):
    inputs = tf.keras.Input((8, 8, 4), name="input_layer")
    return execution_plan.build_layer_topology(tf.keras.Model(inputs, build(inputs)))


def conv(name="a_conv2d", activation=None, **kw):
    return L.Conv2D(8, (3, 3), padding="same", name=name, activation=activation, **kw)


def test_topology_gap_after_conv_and_add():
    rel = _topology(lambda x: L.Dense(4, name="dense")(L.GlobalAveragePooling2D(name="gap")(conv()(x))))
    assert rel["Global_Pooling"] == {"a_conv2d"} and rel["Next_Layer"]["a_conv2d"] == ["dense"]

    def block(x):
        a = conv("a_conv2d")(x)
        b = conv("b_conv2d")(conv("p_conv2d")(a))
        added = L.ReLU(name="relu")(L.Add(name="add")([b, a]))
        return L.Dense(4, name="dense")(L.GlobalAveragePooling2D(name="avg")(added))

    rel = _topology(block)
    assert rel["Residual"] == {"b_conv2d": "a_conv2d"} and rel["Global_Pooling"] == {"b_conv2d"}
    assert rel["Residual_Relu"] == {"b_conv2d"}


def test_topology_relu6():
    rel = _topology(lambda x: conv("b_conv2d")(L.ReLU(6.0, name="r")(conv(activation="relu6")(x))))
    assert rel["Relu6"] == {"a_conv2d"} and rel["Relu"] == {"a_conv2d"}
    rel = _topology(lambda x: L.ReLU(6.0, name="r")(conv("b_conv2d")(conv(activation="relu6")(x))))
    assert rel["Relu6"] == {"a_conv2d", "b_conv2d"}


@pytest.mark.parametrize(
    "build, message",
    [
        (lambda x: L.GlobalAveragePooling2D(name="gap")(x), "follows input_layer"),
        (lambda x: L.GlobalAveragePooling2D(name="gap")(L.DepthwiseConv2D(3, padding="same", name="depthwise_conv2d")(x)),
         "only supported directly after a Conv2D"),
        (lambda x: L.GlobalAveragePooling2D(name="gap")(L.MaxPooling2D(2, name="max_pooling2d")(conv()(x))),
         "already followed by max pooling"),
        (lambda x: conv("c_conv2d")(L.ReLU(6.0, name="r")(L.Add(name="add")([conv("b_conv2d")(conv("p_conv2d")(a := conv()(x))), a]))),
         "ReLU6 behind a residual add"),
        (lambda x: L.ReLU(5.0, name="r")(conv()(x)), "max_value other than 6"),
    ],
)
def test_topology_errors(build, message):
    with pytest.raises(ValueError, match=message):
        _topology(build)
