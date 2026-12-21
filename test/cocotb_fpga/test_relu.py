# This file is part of the OpenEye project.
# © Fachhochschule Dortmund – University of Applied Sciences and Arts (until 2025), Universität Duisburg-Essen (since 2025).
# SPDX-License-Identifier: SHL-2.1
# For more details, see the LICENSE file in the root directory of this project.
"""ReLU of the quantized results (register relu, RELU_ENABLED), as activation argument or as a layer.

LAYER=ReLU_Net has it behind conv, conv + max pooling and dense layers. Depthwise layers are not covered:
their results do not reach the next layer correctly, also without a ReLU (2026-12-21).
"clipped" in the log counts the results that the ReLU sets to 0, so a test cannot pass without them.
"isolated" runs every layer on its own with all PE checks, "chained" the whole net. Run in parallel
with `pytest -n 12`.
"""

import re

import pytest

from make_runner import check_isolated, run_make

NET = dict(LAYER="ReLU_Net", INPUT_CHANNELS=4, INPUT_SIZE_X=8, INPUT_SIZE_Y=8, NUM_FILTERS=16, OUTPUT_SIZE=16)
SMALL = dict(CLUSTER_ROWS=1, CLUSTER_COLUMNS=1)
LARGE = dict(CLUSTER_ROWS=2, CLUSTER_COLUMNS=2)

# id, settings, layers with ReLU
CASES = [
    ("1x1", SMALL, 4),
    ("2x2", LARGE, 4),
    ("2x2_int8_output", LARGE | dict(QUANTIZE_OUTPUT=1), 4),
]


def _check_relu(log, layers):
    clipped = dict(re.findall(r"ReLU of (\S+): (\d+) of \d+ results clipped", log))
    assert len(clipped) == layers, f"layers with ReLU: {clipped}"
    assert any(int(count) for count in clipped.values()), "no negative results, the ReLU is not tested"


@pytest.mark.parametrize("case", CASES, ids=[c[0] for c in CASES])
def test_relu_isolated(tmp_path, case):
    _, settings, layers = case
    _check_relu(check_isolated(tmp_path, **(NET | settings)), layers)


@pytest.mark.parametrize("case", CASES, ids=[c[0] for c in CASES])
def test_relu_chained(tmp_path, case):
    _, settings, layers = case
    code, log = run_make(tmp_path, "run", ISOLATED_LAYER_TRIALS=0, **(NET | settings))
    assert code == 0 and "FAIL=0" in log, f"Files: {tmp_path / 'workspace'}\n{log[-5000:]}"
    _check_relu(log, layers)


def test_relu_disabled_raises(tmp_path):
    """Without the hardware the ReLU must not be left out silently."""
    code, log = run_make(tmp_path, "run", RELU_ENABLED=0, **(NET | SMALL))
    assert code != 0 and "RELU_ENABLED=0" in log
