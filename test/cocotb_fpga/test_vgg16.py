# This file is part of the OpenEye project.
# © Fachhochschule Dortmund – University of Applied Sciences and Arts (until 2025), Universität Duisburg-Essen (since 2025).
# SPDX-License-Identifier: SHL-2.1
# For more details, see the LICENSE file in the root directory of this project.
"""VGG-16 (LAYER=VGG-16): 13 3x3 convs in blocks of 2, 2, 3, 3, 3, each block ends with 2x2 max pooling,
then three dense layers. VGG_INPUT_SIZE and VGG_ALPHA scale the net. "isolated" runs every layer on its
own with all PE checks, "chained" the whole net. Run in parallel with `pytest -n 16`.
"""

import pytest

from make_runner import check_isolated, run_make

VGG = dict(LAYER="VGG-16", OUTPUT_SIZE=10, BRANCHES=1, RESIDUAL_ENABLED=0, DEPTHWISE_ENABLED=0)
SMALL = dict(CLUSTER_ROWS=1, CLUSTER_COLUMNS=1)
LARGE = dict(CLUSTER_ROWS=2, CLUSTER_COLUMNS=2)
PRUNED = dict(VGG_INPUT_SIZE=32, VGG_ALPHA=0.125, OPENEYE_WGHT_ZERO_FRACTION=0.7, OPENEYE_ZERO_INPUT_CHANNELS=1,
              OPENEYE_SEED=1, OPENEYE_LAYER_SEED=1)

# id, settings, chained too
CASES = [
    ("32_a0.0625_1x1", VGG | SMALL | dict(VGG_INPUT_SIZE=32, VGG_ALPHA=0.0625), True),
    ("32_a0.0625_2x2", VGG | LARGE | dict(VGG_INPUT_SIZE=32, VGG_ALPHA=0.0625), True),
    ("32_a0.125_1x1", VGG | SMALL | dict(VGG_INPUT_SIZE=32, VGG_ALPHA=0.125), True),
    ("32_a0.125_2x2", VGG | LARGE | dict(VGG_INPUT_SIZE=32, VGG_ALPHA=0.125), True),
    # Milestone 1: 70 % zero weights and a zero 4th input channel, dense and sparse
    ("pruned_dense_2x2", VGG | LARGE | PRUNED | dict(SPARSITY_EN=0), False),
    ("pruned_sparse_1x1", VGG | SMALL | PRUNED | dict(SPARSITY_EN=1), False),
    ("pruned_sparse_2x2", VGG | LARGE | PRUNED | dict(SPARSITY_EN=1), True),
]


@pytest.mark.parametrize("case", CASES, ids=[c[0] for c in CASES])
def test_vgg16_isolated(tmp_path, case):
    check_isolated(tmp_path, **case[1])


@pytest.mark.parametrize("case", [c for c in CASES if c[2]], ids=[c[0] for c in CASES if c[2]])
def test_vgg16_chained(tmp_path, case):
    code, log = run_make(tmp_path, "run", ISOLATED_LAYER_TRIALS=0, **case[1])
    assert code == 0 and "FAIL=0" in log, f"Files: {tmp_path / 'workspace'}\n{log[-5000:]}"
