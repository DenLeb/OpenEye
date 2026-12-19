# This file is part of the OpenEye project.
# SPDX-License-Identifier: SHL-2.1
"""Simulation gate of a (config, net) pair, in the workspace and with the demo/ of streams.generate:

  isolated  make run_isolated                    every layer on its own, in parallel, all checks
  chained   make sim PLAN_PATH=demo/plan.pkl ISOLATED_LAYER_TRIALS=0   layers back to back
  board_tb  make sim MODULE=OpenEye_FPGA_board_tb ...   AXI-like DMA, gaps, two inferences

chained and board_tb use the compiled sim_build through `make sim` (VERILOG_SOURCES empty), not
`make run`: its gen_rtl step (vh_file_creator) deletes demo/. The streams are deterministic
(OPENEYE_SEED, OPENEYE_LAYER_SEED), so run_isolated, which generates them again, writes the same
files; the orchestrator compares the blob hash after the gate.
"""
import re
from pathlib import Path

from . import streams

KINDS = ("isolated", "chained", "board_tb")


def _results_ok(paths):
    """True if all results files exist, have test cases and no failure/error."""
    if not paths:
        return False
    for p in paths:
        if not p.exists():
            return False
        text = p.read_text()
        if "<testcase" not in text or re.search(r"<(failure|error)\b", text):
            return False
    return True


def _prepare(tb, base, stream_dir):
    """sim_build and demo/ must exist for make sim (e.g. when the isolated stage is switched off)."""
    if not (tb / "sim_build").exists():
        code, _ = streams.run_make(tb, ["compile_only"], base, Path(stream_dir) / "compile.log")
        if code != 0:
            return False
    if not (tb / "demo" / "plan.pkl").exists():
        code, _ = streams.run_make(tb, ["gen_files"], base, Path(stream_dir) / "regen.log")
        if code != 0:
            return False
    return True


def run(stream_dir, params_env, net, seed, kind, timeout_s, layers):
    """Run one gate stage; returns a dict for the sims table."""
    tb = streams.tb_dir(stream_dir)
    log = Path(stream_dir) / f"sim_{kind}.log"
    base = streams.make_args(params_env, net.env, seed)
    if kind != "isolated" and not _prepare(tb, base, stream_dir):
        return {"status": "error", "seconds": 0, "log_path": str(log), "message": "compile or gen_files failed"}
    if kind == "isolated":
        for old in tb.glob("runs/*/results.xml"):
            old.unlink()
        code, secs = streams.run_make(tb, ["run_isolated"], base, log, timeout_s)
        results = sorted(tb.glob("runs/*/results.xml"))
        expected = len((tb / "demo" / "hw_layer_entries.txt").read_text().split())
        ok = code == 0 and len(results) == expected and _results_ok(results)
    elif kind == "chained":
        res = tb / "results_chained.xml"
        res.unlink(missing_ok=True)
        args = base + [f"PLAN_PATH={tb / 'demo' / 'plan.pkl'}", "ISOLATED_LAYER_TRIALS=0",
                       f"COCOTB_RESULTS_FILE={res}", "VERILOG_SOURCES="]
        code, secs = streams.run_make(tb, ["sim"], args, log, timeout_s)
        ok = code == 0 and _results_ok([res])
    elif kind == "board_tb":
        res = tb / "results_board_tb.xml"
        res.unlink(missing_ok=True)
        extra = {"MODULE": "OpenEye_FPGA_board_tb", "COCOTB_TEST_MODULES": "OpenEye_FPGA_board_tb",
                 "TESTCASE": "board_like", "COCOTB_TESTCASE": "board_like",
                 "OPENEYE_BOARD_LAYERS": ",".join(layers), "OPENEYE_BOARD_DEMO": str(tb / "demo"),
                 "OPENEYE_BOARD_RUNS": "2", "OPENEYE_BOARD_GAP_P": "0.2",
                 "OPENEYE_BOARD_REF": str(tb / streams.REF_NAME), "ISOLATED_LAYER_TRIALS": "0",
                 "COCOTB_RESULTS_FILE": str(res), "VERILOG_SOURCES": "", **net_board_env(net)}
        args = streams.make_args(params_env, net.env, seed, extra)
        code, secs = streams.run_make(tb, ["sim"], args, log, timeout_s)
        ok = code == 0 and _results_ok([res])
    else:
        raise ValueError(kind)
    status = "pass" if ok else ("timeout" if code == 124 else "fail")
    msg = "" if ok else _last_error(log)
    return {"status": status, "seconds": secs, "log_path": str(log), "message": msg}


def net_board_env(net):
    """Extra settings for the board testbench from the net (e.g. a longer timeout for big nets)."""
    return {k: v for k, v in net.env.items() if k.startswith("OPENEYE_BOARD_")}


def _last_error(log):
    try:
        lines = Path(log).read_text(errors="replace").splitlines()
    except OSError:
        return ""
    for line in reversed(lines):
        if re.search(r"FAIL|Error|ERROR|assert", line):
            return line.strip()[:500]
    return (lines[-1].strip()[:500]) if lines else ""
