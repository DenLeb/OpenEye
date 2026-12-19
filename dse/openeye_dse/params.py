# This file is part of the OpenEye project.
# SPDX-License-Identifier: SHL-2.1
"""Parameters of the OpenEye IP: read the list from the IP top level, complete a configuration, check it.

The IP defaults (from OpenEye_FPGA.v) differ from the Python defaults in open_eye_parameters.py
(e.g. QUANT_AMOUNT 32 vs 1024, SPARSITY_EN 1 vs 0). A configuration therefore always holds every
parameter of the IP; the same dict goes to the build (create_project.tcl -ip K=V) and as
environment to the stream generation and the simulation.
"""
import re
from pathlib import Path

_PARAM_RE = re.compile(r"parameter\s+integer\s+([A-Z][A-Z0-9_]*)\s*=\s*(-?\d+)")


def ip_parameters(ip_dir):
    """Ordered dict NAME -> default of the IP top level hdl/open_eye_mt_v1_0.v in ip_dir."""
    top = Path(ip_dir) / "hdl" / "open_eye_mt_v1_0.v"
    params = {}
    for name, value in _PARAM_RE.findall(top.read_text()):
        params.setdefault(name, int(value))
    if not params:
        raise ValueError(f"no parameters found in {top}")
    return params


def complete(defaults, base, overrides=None):
    """Full parameter dict: IP defaults, then the campaign base, then the overrides of a config."""
    params = dict(defaults)
    for source in (base or {}), (overrides or {}):
        for key, value in source.items():
            if key not in defaults:
                raise KeyError(f"{key} is no parameter of the IP")
            params[key] = int(value)
    return params


def _power_of_two(n):
    return n > 0 and n & (n - 1) == 0


# (rule, reason): rule(params) is True if the configuration is allowed. Extend here.
RULES = [
    (lambda p: p["CLUSTER_COLUMNS"] <= 2, "CLUSTER_COLUMNS > 2 is not supported"),
    (lambda p: p["DMA_BITWIDTH"] == 64, "DMA_BITWIDTH must be 64: the AXI DMA of create_project.tcl has 64-bit streams"),
    (lambda p: p["CLUSTER_ROWS"] > 1 or p["PSUM_ROTATION"] == 0, "PSUM_ROTATION needs CLUSTER_ROWS > 1"),
    (lambda p: _power_of_two(p["BRANCHES"]), "BRANCHES must be a power of two"),
    (lambda p: p["KERNEL_WIDTH"] <= 7, "KERNEL_WIDTH must be at most 7"),
    (lambda p: p["CLUSTER_ROWS"] >= 1 and p["CLUSTER_COLUMNS"] >= 1, "cluster counts must be positive"),
    (lambda p: p["PARALLEL_MACS"] >= 1, "PARALLEL_MACS must be positive"),
]


def violations(params):
    """Reasons why a configuration is not allowed (empty list: allowed)."""
    return [reason for rule, reason in RULES if not rule(params)]


def ip_args(params):
    """create_project.tcl arguments: -ip K=V for every parameter."""
    args = []
    for key, value in params.items():
        args += ["-ip", f"{key}={value}"]
    return args


def env(params):
    """Environment variables for the stream generation and the simulation."""
    return {key: str(value) for key, value in params.items()}
