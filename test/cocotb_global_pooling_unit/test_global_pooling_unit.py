# This file is part of the OpenEye project.
# © Fachhochschule Dortmund – University of Applied Sciences and Arts (until 2025), Universität Duisburg-Essen (since 2025).
# SPDX-License-Identifier: SHL-2.1
# For more details, see the LICENSE file in the root directory of this project.
"""Unit test of global_pooling_unit: random sizes, factors, gaps and stalls against a NumPy reference."""
import os
import random
from pathlib import Path

import cocotb
import numpy as np
import pytest
from cocotb.clock import Clock
from cocotb.triggers import FallingEdge

HDL = Path(__file__).resolve().parents[2] / "hdl"
PIXELS_WIDTH, MULT_WIDTH, SHIFT_WIDTH = 12, 16, 6
# The host never shifts by more than the product is wide (layer_parameters checks it).
MAX_SHIFT = 8 + PIXELS_WIDTH + 1 + MULT_WIDTH


def to_words(values):
    """Bytes in the given order to 32-bit words; a half last word is filled with zeros."""
    data = np.asarray(values, dtype=np.int8).tobytes()
    data += b"\0" * (-len(data) % 4)
    return [int.from_bytes(data[i : i + 4], "little") for i in range(0, len(data), 4)]


def reference(values, mult, shift):
    """values [pair][pixel][filter] -> results [pair][filter], like slo.global_average_pool."""
    sums = values.astype(np.int64).sum(axis=1)
    rounded = (sums * mult + ((1 << shift) >> 1)) >> shift
    return np.clip(rounded, -128, 127)


def average_factor(pixels):
    """mult / 2^shift close to 1 / pixels, as layer_parameters does it."""
    shift = MULT_WIDTH - 1 + (pixels - 1).bit_length()
    return round((1 << shift) / pixels), shift


async def reset(dut):
    cocotb.start_soon(Clock(dut.clk_i, 10, unit="ns").start())
    dut.rst_n.value = 0
    for name in ("clear_i", "en_i", "pixels_last_i", "mult_i", "shift_i", "valid_i", "data_i", "flush_i"):
        getattr(dut, name).value = 0
    await FallingEdge(dut.clk_i)
    dut.rst_n.value = 1


async def run_layer(dut, values, mult, shift, valid_percent=100, enable_percent=100):
    """Send values [pair][pixel][filter] and return (received words, expected words)."""
    pairs, pixels, _ = values.shape
    expected = to_words(reference(values, mult, shift))
    dut.pixels_last_i.value, dut.mult_i.value, dut.shift_i.value = pixels - 1, mult, shift
    dut.clear_i.value, dut.flush_i.value, dut.en_i.value, dut.valid_i.value = 1, 0, 1, 0
    await FallingEdge(dut.clk_i)
    dut.clear_i.value = 0
    words, received = to_words(values), []
    while words or dut.busy_o.value == 1:
        enable, valid = random.randrange(100) < enable_percent, bool(words) and random.randrange(100) < valid_percent
        if enable and dut.valid_o.value == 1:
            received.append(int(dut.data_o.value))
        dut.en_i.value, dut.valid_i.value, dut.flush_i.value = int(enable), int(valid), int(not words)
        dut.data_i.value = words[0] if valid else random.getrandbits(32)
        if valid and enable:
            words.pop(0)
        await FallingEdge(dut.clk_i)
    return received, expected


@cocotb.test()
async def random_layers(dut):
    """Averages of all sizes (odd ones end a pair in the middle of a word), other factors, saturation."""
    await reset(dut)
    cases = [(pixels, random.randint(1, 5)) for pixels in range(2, 12)]
    cases += [(random.randint(2, 300), random.randint(1, 6)) for _ in range(40)] + [(1 << PIXELS_WIDTH, 2), (49, 3)]
    for valid_percent, enable_percent in ((100, 100), (50, 100), (100, 50), (70, 70)):
        for pixels, pairs in cases:
            values = np.random.randint(-128, 128, (pairs, pixels, 2))
            if random.random() < 0.3:
                values = np.full_like(values, random.choice((-128, 127)))  # extremes: no overflow of the sums
            if random.random() < 0.7:
                mult, shift = average_factor(pixels)
            else:  # any factor, also with saturation and shift 0
                mult, shift = random.randrange(1 << MULT_WIDTH), random.randrange(MAX_SHIFT)
            received, expected = await run_layer(dut, values, mult, shift, valid_percent, enable_percent)
            assert received == expected, f"{pixels} pixels, {pairs} pairs, mult {mult}, shift {shift}, valid {valid_percent} %, enable {enable_percent} %"


@cocotb.test()
async def ignored_inputs(dut):
    """Negative cases: data without valid_i or en_i is not taken, and a layer stopped by clear_i
    leaves nothing in the next one."""
    await reset(dut)
    dut.pixels_last_i.value, dut.mult_i.value, dut.shift_i.value = 3, 1, 0
    dut.clear_i.value, dut.en_i.value = 1, 1
    await FallingEdge(dut.clk_i)
    dut.clear_i.value = 0
    for valid, enable in ((0, 1), (1, 0), (0, 0)):
        for _ in range(40):
            dut.valid_i.value, dut.en_i.value, dut.data_i.value = valid, enable, random.getrandbits(32)
            await FallingEdge(dut.clk_i)
            assert not (dut.en_i.value == 1 and dut.valid_o.value == 1), f"output without input (valid {valid}, en {enable})"
    for word in to_words(np.full((1, 5, 2), 127))[:2]:  # part of a filter pair
        dut.valid_i.value, dut.en_i.value, dut.data_i.value = 1, 1, word
        await FallingEdge(dut.clk_i)
    dut.valid_i.value = 0
    mult, shift = average_factor(6)
    received, expected = await run_layer(dut, np.full((3, 6, 2), -3), mult, shift)
    assert received == expected, "values from before clear_i must not reach the next layer"


@cocotb.test()
async def wrong_reference(dut):
    """Checker sanity (run only with BREAK_REF=1): a changed reference must fail."""
    await reset(dut)
    mult, shift = average_factor(9)
    received, expected = await run_layer(dut, np.random.randint(-128, 127, (3, 9, 2)), mult, shift)
    expected[0] ^= 1
    assert received == expected


def run_unit(tmp_path, testcase):
    from cocotb_test.simulator import run

    run(
        verilog_sources=[str(HDL / "global_pooling_unit.v")],
        toplevel="global_pooling_unit",
        module="test_global_pooling_unit",
        python_search=[os.path.dirname(os.path.abspath(__file__))],
        parameters={"PIXELS_WIDTH": PIXELS_WIDTH + 1, "MULT_WIDTH": MULT_WIDTH, "SHIFT_WIDTH": SHIFT_WIDTH},
        compile_args=["-g2012"],
        extra_env={"COCOTB_TEST_FILTER": rf"(^|\.)({testcase})$"},
        sim_build=str(tmp_path / "sim_build"),
    )


def test_global_pooling_unit(tmp_path):
    run_unit(tmp_path, "random_layers|ignored_inputs")


def test_global_pooling_unit_wrong_reference_fails(tmp_path):
    with pytest.raises(SystemExit):
        run_unit(tmp_path, "wrong_reference")
