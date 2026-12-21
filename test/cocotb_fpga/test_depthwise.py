# This file is part of the OpenEye project.
# © Fachhochschule Dortmund – University of Applied Sciences and Arts (until 2025), Universität Duisburg-Essen (since 2025).
# SPDX-License-Identifier: SHL-2.1
# For more details, see the LICENSE file in the root directory of this project.
"""Depthwise conv layers (3x3, padding "same", SPARSITY_EN=0).

A PE gets one activation and one weight per cycle and computes one value per cycle: only MAC 0
works, each weight SPad word holds one weight in lane 0. The channels are computed in groups of
used_channels (an incomplete last group is padded with zero channels), one group per pass. Several
clusters spread the output columns; clusters that are not needed stay unused (no kernel blocks).
The tests check the operands and partial sums of all PEs and the result. Run them in parallel
with `pytest -n 24`. test_depthwise_stack has the depthwise layers between other convs, so their results
go to the next layer on the chip. Not supported yet: one single channel, PARALLEL_MACS > 2 (fails for convs, too).
"""

import pytest

from make_runner import check_isolated, run_make

# cluster rows, cluster columns, input x, input y, channels, PARALLEL_MACS, stride
CASES = [
    pytest.param(1, 1, 4, 4, 16, 1, 1, id="4x4x16"),
    pytest.param(1, 1, 4, 4, 16, 2, 1, id="4x4x16_two_macs"),
    pytest.param(1, 1, 6, 4, 16, 1, 1, id="partial_x_block"),
    pytest.param(1, 1, 6, 6, 16, 2, 1, id="6x6_two_macs"),
    pytest.param(1, 1, 4, 4, 3, 1, 1, id="odd_channels"),
    pytest.param(1, 1, 4, 4, 6, 1, 1, id="incomplete_group"),
    pytest.param(1, 1, 4, 4, 7, 2, 1, id="incomplete_group_two_macs"),
    pytest.param(1, 1, 8, 8, 64, 1, 1, id="64_channels"),
    pytest.param(1, 2, 4, 4, 16, 1, 1, id="1x2_narrow"),
    pytest.param(2, 1, 4, 4, 16, 1, 1, id="2x1_narrow"),
    pytest.param(2, 2, 4, 4, 16, 1, 1, id="2x2_narrow"),
    pytest.param(1, 2, 12, 4, 16, 1, 1, id="1x2_12_wide"),
    pytest.param(2, 2, 12, 4, 16, 1, 1, id="2x2_12_wide"),
    pytest.param(2, 2, 8, 8, 16, 1, 1, id="2x2_8x8"),
    pytest.param(1, 1, 7, 7, 16, 1, 2, id="stride2_odd"),
    pytest.param(1, 1, 6, 6, 6, 1, 2, id="stride2_incomplete_group"),
    pytest.param(1, 1, 16, 8, 16, 2, 2, id="stride2_two_macs"),
    pytest.param(2, 2, 16, 16, 16, 1, 2, id="stride2_2x2"),
    pytest.param(1, 2, 12, 6, 16, 1, 2, id="stride2_1x2"),
    pytest.param(2, 1, 8, 8, 16, 1, 2, id="stride2_2x1"),
]


@pytest.mark.parametrize("rows,columns,size_x,size_y,channels,macs,stride", CASES)
def test_depthwise(tmp_path, rows, columns, size_x, size_y, channels, macs, stride):
    check_isolated(
        tmp_path,
        LAYER="Depthwise_Convolution",
        DEPTHWISE_ENABLED=1,
        CLUSTER_ROWS=rows,
        CLUSTER_COLUMNS=columns,
        INPUT_SIZE_X=size_x,
        INPUT_SIZE_Y=size_y,
        INPUT_CHANNELS=channels,
        NUM_FILTERS=channels,
        PARALLEL_MACS=macs,
        STRIDE=stride,
    )


# conv, DEPTHWISE_BLOCKS * (depthwise, 1x1 conv); the quantization factors differ per filter
STACK = dict(LAYER="Depthwise_Stack", DEPTHWISE_ENABLED=1, STRIDE_ENABLED=1, OPENEYE_VARY_QUANT=1, INPUT_CHANNELS=4)
STACK_CASES = [
    # cluster rows, cluster columns, input x, input y, filters, other settings
    pytest.param(1, 1, 8, 8, 16, {}, id="1x1"),
    pytest.param(1, 1, 8, 8, 16, dict(PARALLEL_MACS=2), id="1x1_two_macs"),
    pytest.param(1, 1, 9, 9, 16, dict(STRIDE=2), id="1x1_stride2"),
    pytest.param(1, 1, 6, 6, 16, dict(DEPTHWISE_BLOCKS=2, DEPTHWISE_RELU=1), id="1x1_partial_x_block_relu"),
    pytest.param(1, 2, 8, 8, 16, {}, id="1x2"),
    pytest.param(2, 1, 8, 8, 16, {}, id="2x1"),
    pytest.param(2, 2, 4, 4, 16, {}, id="2x2_narrow"),
    pytest.param(2, 2, 16, 8, 16, {}, id="2x2_wide"),
    pytest.param(2, 2, 8, 8, 64, {}, id="2x2_64_channels"),
    pytest.param(2, 2, 9, 9, 16, dict(STRIDE=2), id="2x2_stride2"),
    pytest.param(2, 2, 8, 8, 16, dict(DEPTHWISE_BLOCKS=3, DEPTHWISE_RELU=1), id="2x2_three_blocks_relu"),
]


@pytest.mark.parametrize("chained", [False, True], ids=["isolated", "chained"])
@pytest.mark.parametrize("rows,columns,size_x,size_y,filters,settings", STACK_CASES)
def test_depthwise_stack(tmp_path, rows, columns, size_x, size_y, filters, settings, chained):
    settings = STACK | settings | dict(
        CLUSTER_ROWS=rows, CLUSTER_COLUMNS=columns, INPUT_SIZE_X=size_x, INPUT_SIZE_Y=size_y, NUM_FILTERS=filters)
    if not chained:
        check_isolated(tmp_path, **settings)
        return
    code, log = run_make(tmp_path, "run", ISOLATED_LAYER_TRIALS=0, **settings)
    assert code == 0 and "FAIL=0" in log, f"Files: {tmp_path / 'workspace'}\n{log[-5000:]}"
