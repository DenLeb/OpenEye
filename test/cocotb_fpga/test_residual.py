# This file is part of the OpenEye project.
# © Fachhochschule Dortmund – University of Applied Sciences and Arts (until 2025), Universität Duisburg-Essen (since 2025).
# SPDX-License-Identifier: SHL-2.1
# For more details, see the LICENSE file in the root directory of this project.
"""Residual add. LAYER=Residual_Block: conv, two convs + skip, add, conv. LAYER=Residual_Stack: RESIDUAL_BLOCKS
of these blocks in a row, the sum of a block is the skip of the next one. RESIDUAL_RELU=1: ReLU behind each add.

The later of the two inputs of the add ("main") adds the skip activations to its quantized results
while it writes them back: sat((own * OPENEYE_RES_MULT_A + skip * OPENEYE_RES_MULT_B) >> OPENEYE_RES_SHIFT).
On the chip (RESIDUAL_ENABLED=1, BRANCHES=2) the skip activations lie in another part of the iact
buffer. If they or the results of main do not fit on the chip, or RESIDUAL_ENABLED=0, both layers send
their results to the host, which adds them and builds the stream of the next layer from the sum.

Every case checks where the add ran. "isolated" runs every layer on its own (`make run_isolated`, all PE
checks); "chained" runs the whole net in one simulation, so the skip activations must survive the
layers in between and the host adds the received results. Run in parallel with `pytest -n 16`.
"""

import re

import pytest

from make_runner import check_isolated, run_make

BLOCK = dict(LAYER="Residual_Block", BRANCHES=2, INPUT_CHANNELS=4, STRIDE_ENABLED=1)
STACK = dict(LAYER="Residual_Stack", RESIDUAL_BLOCKS=2)

# id, settings, add on the chip
CASES = [
    ("2x2", dict(CLUSTER_ROWS=2, CLUSTER_COLUMNS=2, INPUT_SIZE_X=8, INPUT_SIZE_Y=8, NUM_FILTERS=8), True),
    ("1x1", dict(CLUSTER_ROWS=1, CLUSTER_COLUMNS=1, INPUT_SIZE_X=8, INPUT_SIZE_Y=8, NUM_FILTERS=8), True),
    ("2x2_16_filters", dict(CLUSTER_ROWS=2, CLUSTER_COLUMNS=2, INPUT_SIZE_X=8, INPUT_SIZE_Y=8, NUM_FILTERS=16), True),
    # Stride 2: the 1x1 shortcut conv runs after A2 and adds its results
    ("stride2_shortcut", dict(CLUSTER_ROWS=2, CLUSTER_COLUMNS=2, INPUT_SIZE_X=9, INPUT_SIZE_Y=9, NUM_FILTERS=8, STRIDE=2), True),
    ("stride2_shortcut_1x1", dict(CLUSTER_ROWS=1, CLUSTER_COLUMNS=1, INPUT_SIZE_X=7, INPUT_SIZE_Y=7, NUM_FILTERS=8, STRIDE=2), True),
    # Weight buffer too small: filter-set tiles, the results stay in the psum buffer, one add after the last tile
    ("filter_tiles_2x2", dict(CLUSTER_ROWS=2, CLUSTER_COLUMNS=2, INPUT_SIZE_X=8, INPUT_SIZE_Y=8, NUM_FILTERS=64, BUFFER_WIDTH_WGHT=12), True),
    ("filter_tiles_1x1", dict(CLUSTER_ROWS=1, CLUSTER_COLUMNS=1, INPUT_SIZE_X=8, INPUT_SIZE_Y=8, NUM_FILTERS=64, BUFFER_WIDTH_WGHT=12), True),
    # The host adds
    ("host_disabled", dict(CLUSTER_ROWS=2, CLUSTER_COLUMNS=2, INPUT_SIZE_X=8, INPUT_SIZE_Y=8, NUM_FILTERS=8, RESIDUAL_ENABLED=0), False),
    ("host_small_psum", dict(CLUSTER_ROWS=2, CLUSTER_COLUMNS=2, INPUT_SIZE_X=8, INPUT_SIZE_Y=8, NUM_FILTERS=8, BUFFER_WIDTH_PSUM=4), False),
    ("host_row_tiles", dict(CLUSTER_ROWS=2, CLUSTER_COLUMNS=2, INPUT_SIZE_X=16, INPUT_SIZE_Y=16, NUM_FILTERS=16, BUFFER_WIDTH_IACT=7), False),
    # ReLU behind the add
    ("relu_2x2", dict(CLUSTER_ROWS=2, CLUSTER_COLUMNS=2, INPUT_SIZE_X=8, INPUT_SIZE_Y=8, NUM_FILTERS=8, RESIDUAL_RELU=1), True),
    ("relu_filter_tiles_2x2", dict(CLUSTER_ROWS=2, CLUSTER_COLUMNS=2, INPUT_SIZE_X=8, INPUT_SIZE_Y=8, NUM_FILTERS=64, BUFFER_WIDTH_WGHT=12, RESIDUAL_RELU=1), True),
    # Several blocks
    ("stack2_2x2", STACK | dict(CLUSTER_ROWS=2, CLUSTER_COLUMNS=2, INPUT_SIZE_X=8, INPUT_SIZE_Y=8, NUM_FILTERS=8), True),
    ("stack3_relu_2x2", STACK | dict(CLUSTER_ROWS=2, CLUSTER_COLUMNS=2, INPUT_SIZE_X=8, INPUT_SIZE_Y=8, NUM_FILTERS=16, RESIDUAL_BLOCKS=3, RESIDUAL_RELU=1), True),
    ("stack3_relu_1x1", STACK | dict(CLUSTER_ROWS=1, CLUSTER_COLUMNS=1, INPUT_SIZE_X=8, INPUT_SIZE_Y=8, NUM_FILTERS=8, RESIDUAL_BLOCKS=3, RESIDUAL_RELU=1), True),
    ("stack3_relu_stride2", STACK | dict(CLUSTER_ROWS=2, CLUSTER_COLUMNS=2, INPUT_SIZE_X=9, INPUT_SIZE_Y=9, NUM_FILTERS=8, RESIDUAL_BLOCKS=3, RESIDUAL_RELU=1, STRIDE=2), True),
    # 1x1 shortcut with stride 2 on the chip, computed as a 2x2 kernel with zeros (model_rewrite.py): failed on
    # 1x1 clusters, and with even sizes the last column was left out
    ("stack2_stride2_1x1", STACK | dict(CLUSTER_ROWS=1, CLUSTER_COLUMNS=1, INPUT_SIZE_X=9, INPUT_SIZE_Y=9, NUM_FILTERS=8, STRIDE=2), True),
    ("stack2_stride2_even_1x1", STACK | dict(CLUSTER_ROWS=1, CLUSTER_COLUMNS=1, INPUT_SIZE_X=8, INPUT_SIZE_Y=8, NUM_FILTERS=8, STRIDE=2), True),
    ("stack2_stride2_even_2x2", STACK | dict(CLUSTER_ROWS=2, CLUSTER_COLUMNS=2, INPUT_SIZE_X=8, INPUT_SIZE_Y=8, NUM_FILTERS=8, STRIDE=2), True),
    ("stack3_relu_host", STACK | dict(CLUSTER_ROWS=2, CLUSTER_COLUMNS=2, INPUT_SIZE_X=8, INPUT_SIZE_Y=8, NUM_FILTERS=8, RESIDUAL_BLOCKS=3, RESIDUAL_RELU=1, RESIDUAL_ENABLED=0), False),
    # The host sends the same activations twice, for the first conv of the block and for the shortcut
    ("stride2_host", dict(CLUSTER_ROWS=2, CLUSTER_COLUMNS=2, INPUT_SIZE_X=9, INPUT_SIZE_Y=9, NUM_FILTERS=8, STRIDE=2, RESIDUAL_ENABLED=0), False),
    ("stack3_relu_stride2_host", STACK | dict(CLUSTER_ROWS=2, CLUSTER_COLUMNS=2, INPUT_SIZE_X=9, INPUT_SIZE_Y=9, NUM_FILTERS=8, RESIDUAL_BLOCKS=3, RESIDUAL_RELU=1, STRIDE=2, RESIDUAL_ENABLED=0), False),
]
CHAINED = ["2x2", "stride2_shortcut", "stack2_stride2_1x1", "stack2_stride2_even_2x2", "filter_tiles_2x2", "host_disabled", "host_row_tiles",
           "relu_2x2", "stack2_2x2", "stack3_relu_2x2", "stack3_relu_1x1", "stack3_relu_stride2", "stack3_relu_host",
           "stride2_host", "stack3_relu_stride2_host"]


def _settings(case):
    _, settings, on_chip = next(c for c in CASES if c[0] == case)
    return BLOCK | {"RESIDUAL_ENABLED": 1} | settings, on_chip


def _check_location(log, on_chip):
    assert ("on the chip (part" in log) == on_chip, f"the residual add should run on the {'chip' if on_chip else 'host'}"


@pytest.mark.parametrize("case", [c[0] for c in CASES])
def test_residual_isolated(tmp_path, case):
    settings, on_chip = _settings(case)
    _check_location(check_isolated(tmp_path, **settings), on_chip)


@pytest.mark.parametrize("case", CHAINED)
def test_residual_chained(tmp_path, case):
    settings, on_chip = _settings(case)
    code, log = run_make(tmp_path, "run", ISOLATED_LAYER_TRIALS=0, **settings)
    assert code == 0 and "FAIL=0" in log, f"Files: {tmp_path / 'workspace'}\n{log[-5000:]}"
    _check_location(log, on_chip)
    # Every block adds once, at the right place and with or without ReLU (a tiled layer logs every tile)
    place, relu = "chip \\(part \\d+, " if on_chip else "host \\(", settings.get("RESIDUAL_RELU", 0)
    adds = set(re.findall(rf"Residual add of (\S+) and \S+ on the {place}ReLU {relu}\)", log))
    assert len(adds) == settings.get("RESIDUAL_BLOCKS", 1), f"adds on the {'chip' if on_chip else 'host'}: {adds}"
