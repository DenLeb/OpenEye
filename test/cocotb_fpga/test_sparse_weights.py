# This file is part of the OpenEye project.
# © Fachhochschule Dortmund – University of Applied Sciences and Arts (until 2025), Universität Duisburg-Essen (since 2025).
# SPDX-License-Identifier: SHL-2.1
# For more details, see the LICENSE file in the root directory of this project.
"""Sparse mode (SPARSITY_EN=1) with random zero weights (OPENEYE_WGHT_ZERO_FRACTION), like pruned nets.

The checkerboard pattern of USE_SPARSE_WGHTS=1 gives every PE the same number of weights and never more
than one zero in a row, so it missed two faults of the weight stream: streams of different length were
cut to the length of the first PE, and zeros at the end of a region (one iact, all its filters) could
make data_pipeline_wght.v store a word of 0, which the next word overwrites. Fixed seeds
(OPENEYE_SEED, OPENEYE_LAYER_SEED) make the zero patterns reproducible. Run with `pytest -n 16`.
"""

import pytest

from make_runner import check_isolated

CONV = dict(LAYER="Convolution_Single", BRANCHES=1, DEPTHWISE_ENABLED=0, SPARSITY_EN=1, USE_SPARSE_WGHTS=0,
            USE_SPARSE_WEIGHTS=0, OPENEYE_BIAS_STEP=1000)
SMALL = dict(CLUSTER_ROWS=1, CLUSTER_COLUMNS=1, INPUT_SIZE_X=4, INPUT_SIZE_Y=4, INPUT_CHANNELS=4, NUM_FILTERS=16)


def _seeded(seed):
    return dict(OPENEYE_SEED=seed, OPENEYE_LAYER_SEED=seed)


CASES = [
    *[(f"zeros{int(f * 100)}_seed{s}", CONV | SMALL | _seeded(s) | dict(OPENEYE_WGHT_ZERO_FRACTION=f))
      for f in (0.05, 0.3, 0.7, 0.95) for s in (1, 2)],
    ("checkerboard", CONV | SMALL | _seeded(1) | dict(USE_SPARSE_WGHTS=1, USE_SPARSE_WEIGHTS=1)),
    # A zero input channel gives regions without any nonzero weight
    ("zero_channel", CONV | SMALL | _seeded(1) | dict(OPENEYE_WGHT_ZERO_FRACTION=0.7, OPENEYE_ZERO_INPUT_CHANNELS=1)),
    ("2x2_32_filters", CONV | _seeded(1) | dict(CLUSTER_ROWS=2, CLUSTER_COLUMNS=2, INPUT_SIZE_X=8, INPUT_SIZE_Y=8,
                                                 INPUT_CHANNELS=8, NUM_FILTERS=32, OPENEYE_WGHT_ZERO_FRACTION=0.7)),
    ("1x1_64_filters", CONV | _seeded(1) | dict(CLUSTER_ROWS=1, CLUSTER_COLUMNS=1, INPUT_SIZE_X=8, INPUT_SIZE_Y=8,
                                                 INPUT_CHANNELS=8, NUM_FILTERS=64, OPENEYE_WGHT_ZERO_FRACTION=0.7)),
    ("2x4", CONV | _seeded(1) | dict(CLUSTER_ROWS=4, CLUSTER_COLUMNS=2, INPUT_SIZE_X=8, INPUT_SIZE_Y=8,
                                      INPUT_CHANNELS=8, NUM_FILTERS=16, OPENEYE_WGHT_ZERO_FRACTION=0.7)),
    # Two weights per word: every region is sent as a whole number of words (explicit zeros, 2026-12-24)
    ("parallel_macs2", CONV | SMALL | _seeded(1) | dict(PARALLEL_MACS=2, INPUT_CHANNELS=8,
                                                       OPENEYE_WGHT_ZERO_FRACTION=0.7)),
    ("parallel_macs2_2x2", CONV | _seeded(2) | dict(PARALLEL_MACS=2, CLUSTER_ROWS=2, CLUSTER_COLUMNS=2,
                                                     INPUT_SIZE_X=8, INPUT_SIZE_Y=8, INPUT_CHANNELS=8,
                                                     NUM_FILTERS=32, OPENEYE_WGHT_ZERO_FRACTION=0.7)),
]


def _id(case):
    return (case.values[0] if hasattr(case, "values") else case)[0]


@pytest.mark.parametrize("case", CASES, ids=[_id(c) for c in CASES])
def test_sparse_weights(tmp_path, case):
    check_isolated(tmp_path, **case[1])
