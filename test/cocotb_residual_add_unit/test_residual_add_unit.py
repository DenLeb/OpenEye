# This file is part of the OpenEye project.
# © Fachhochschule Dortmund – University of Applied Sciences and Arts (until 2025), Universität Duisburg-Essen (since 2025).
# SPDX-License-Identifier: SHL-2.1
# For more details, see the LICENSE file in the root directory of this project.
"""Unit test of residual_add_unit.v.

Two pipeline stages per lane: (a * mult_a + b * mult_b) >>> shift, saturated to DATA bits;
relu = 1 turns negative sums into 0.
en_i = 0 holds all stages. BREAK_REF=1 makes the reference wrong on purpose; the test must
fail then (checker sanity).
"""
import os
import random
from pathlib import Path

import cocotb
import pytest
from cocotb.clock import Clock
from cocotb.triggers import FallingEdge

HDL = Path(__file__).resolve().parents[2] / "hdl"
LATENCY = 2
NAMES = ("LANES", "DATA", "MULT", "SHIFT")


def config():
    return {name: int(os.environ[name]) for name in NAMES}


def rand_signed(width):
    return random.randint(-(1 << (width - 1)), (1 << (width - 1)) - 1)


def reference(c, a, b, mult_a, mult_b, shift, relu=0):
    low, high = 0 if relu else -(1 << (c["DATA"] - 1)), (1 << (c["DATA"] - 1)) - 1
    return [min(max((x * mult_a + y * mult_b) >> shift, low), high) for x, y in zip(a, b)]  # >> is arithmetic


def pack(values, width):
    return sum((v & ((1 << width) - 1)) << (i * width) for i, v in enumerate(values))


def unpack(value, lanes, width):
    raw = [(value >> (i * width)) & ((1 << width) - 1) for i in range(lanes)]
    return [v - (1 << width) if v >> (width - 1) else v for v in raw]


async def start(dut):
    cocotb.start_soon(Clock(dut.clk_i, 10, unit="ns").start())
    for name in ("rst_n", "en_i", "a_i", "b_i", "mult_a", "mult_b", "shift", "relu"):
        getattr(dut, name).value = 0
    await FallingEdge(dut.clk_i)
    dut.rst_n.value = 1


def random_inputs(c):
    a = [rand_signed(c["DATA"]) for _ in range(c["LANES"])]
    b = [rand_signed(c["DATA"]) for _ in range(c["LANES"])]
    top = (1 << (c["MULT"] - 1)) - 1
    mult_a = random.choice([rand_signed(c["MULT"]), 1, min(181, top), -(1 << (c["MULT"] - 1))])
    mult_b = random.choice([rand_signed(c["MULT"]), 1, min(75, top), 0])
    shift = random.randrange(1 << c["SHIFT"])
    return a, b, mult_a, mult_b, shift, random.getrandbits(1)


def apply(dut, c, a, b, mult_a, mult_b, shift, relu=0):
    dut.a_i.value, dut.b_i.value = pack(a, c["DATA"]), pack(b, c["DATA"])
    dut.mult_a.value, dut.mult_b.value, dut.shift.value = mult_a, mult_b, shift
    dut.relu.value = relu


def output(dut, c):
    return unpack(dut.sum_o.value.to_unsigned(), c["LANES"], c["DATA"])


@cocotb.test()
async def random_values_with_stalls(dut):
    """A new value whenever en_i is high; the pipeline must keep every value while en_i is low."""
    c = config()
    broken = os.environ.get("BREAK_REF") == "1"
    await start(dut)
    pending, results = [], []
    for _ in range(1500):
        enable = random.random() < 0.7
        inputs = random_inputs(c)
        apply(dut, c, *inputs)  # inputs while en_i is low are random and must be ignored
        dut.en_i.value = int(enable)
        if enable:
            expected = reference(c, *inputs)
            pending.append([expected[0] + broken] + expected[1:])
        await FallingEdge(dut.clk_i)
        if enable:
            results.append(output(dut, c))
    for k, expected in enumerate(pending[: len(results) - LATENCY + 1]):
        assert results[k + LATENCY - 1] == expected, f"value {k}"


@cocotb.test()
async def saturation_and_lanes(dut):
    """Negative cases: sums beyond DATA bits stop at the limits, lanes do not mix, operands are not swapped."""
    c = config()
    await start(dut)
    dut.en_i.value = 1
    high, low = (1 << (c["DATA"] - 1)) - 1, -(1 << (c["DATA"] - 1))
    lanes = c["LANES"]
    cases = [
        ([high] * lanes, [high] * lanes, 1, 1, 0),   # overflow -> high
        ([low] * lanes, [low] * lanes, 1, 1, 0),     # underflow -> low
        ([low] * lanes, [0] * lanes, -1, 0, 0),      # -low does not fit -> high
        ([1] * lanes, [0] * lanes, 0, 1, 0),         # only b counts: 0
        ([0] * lanes, [1] * lanes, 0, 1, 0),         # only b counts: 1
        ([-1] * lanes, [0] * lanes, 1, 0, 1),        # floor: -1 >> 1 = -1
        (list(range(lanes)), [0] * lanes, 1, 0, 0),  # lane order
    ]
    for case in cases:
        for relu in (0, 1):
            apply(dut, c, *case, relu)
            for _ in range(LATENCY):
                await FallingEdge(dut.clk_i)
            assert output(dut, c) == reference(c, *case, relu), (case, relu)


@cocotb.test()
async def disabled_holds(dut):
    """Negative case: with en_i low the output keeps its value, new inputs do not pass."""
    c = config()
    await start(dut)
    dut.en_i.value = 1
    apply(dut, c, [3] * c["LANES"], [4] * c["LANES"], 1, 1, 0)
    for _ in range(LATENCY):
        await FallingEdge(dut.clk_i)
    assert output(dut, c) == [7] * c["LANES"]
    dut.en_i.value = 0
    for _ in range(5):
        apply(dut, c, *random_inputs(c))
        await FallingEdge(dut.clk_i)
        assert output(dut, c) == [7] * c["LANES"], "en_i = 0 must hold the output"
    dut.rst_n.value = 0
    await FallingEdge(dut.clk_i)
    assert output(dut, c) == [0] * c["LANES"], "reset"


def run_unit(tmp_path, widths, broken=False, testcase=None):
    from cocotb_test.simulator import run

    lanes, data, mult, shift = widths
    run(
        verilog_sources=[str(HDL / "residual_add_unit.v")],
        toplevel="residual_add_unit",
        module="test_residual_add_unit",
        python_search=[os.path.dirname(os.path.abspath(__file__))],
        parameters={"LANES": lanes, "DATA_WIDTH": data, "MULT_WIDTH": mult, "SHIFT_WIDTH": shift},
        extra_env={
            **{name: str(value) for name, value in zip(NAMES, widths)}, "BREAK_REF": str(int(broken)),
            **({"COCOTB_TEST_FILTER": rf"(^|\.)({testcase})$"} if testcase else {}),
        },
        sim_build=str(tmp_path / "sim_build"),
    )


# (LANES, DATA, MULT, SHIFT); 2/8/16/5 and 4/8/16/5 are the system configurations.
@pytest.mark.parametrize("widths", [(2, 8, 16, 5), (4, 8, 16, 5), (1, 8, 8, 4), (8, 8, 12, 5), (2, 4, 6, 3)])
def test_residual_add_unit(tmp_path, widths):
    run_unit(tmp_path, widths)


def test_residual_add_unit_wrong_reference_fails(tmp_path):
    with pytest.raises(SystemExit):
        run_unit(tmp_path, (2, 8, 16, 5), broken=True, testcase="random_values_with_stalls")
