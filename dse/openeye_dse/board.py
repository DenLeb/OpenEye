# This file is part of the OpenEye project.
# SPDX-License-Identifier: SHL-2.1
"""Board runs through xsdb: program a build once, then run the bench ELF for each stream blob.

The bench app (dse/bench_app) reads its settings from OE_CTRL_ADDR, the blob from OE_BLOB_ADDR and
writes oe_result_t to OE_RESULT_ADDR, all in DDR. xsdb only touches DDR and PS registers, never the
PL address range: on the TE0865 a DAP read of a hanging PL slave locks the board until a power cycle.
"""
import json
import re
import struct
import subprocess
import time
from pathlib import Path

from . import proc

CTRL_ADDR = 0x1EFFF000
CTRL_MAGIC = 0x5443454F
RESULT_ADDR = 0x1F000000
RESULT_MAGIC = 0x5345524F
POWER_ADDR = 0x1F001000
BLOB_ADDR = 0x20000000
PL_RANGE = (0xA0000000, 0xC0000000)  # never accessed from here

# oe_result_t (bench_app/oe_result.h)
RESULT_FIELDS = ("magic version done status stage runs errors axi_timeouts t_min_ns t_avg_ns t_max_ns "
                 "loop_inferences loop_ns loop_busy_ns p_idle_mw p_busy_mw n_idle n_busy n_power power_rails "
                 "first_err_index timer_hz first_err_got first_err_exp correctness_runs loop_ms idle_ms "
                 "sample_ms").split()
RESULT_FMT = "<IIIIiIIIQQQQQQIIIIIIIIQQIIII"
RESULT_SIZE = struct.calcsize(RESULT_FMT)  # 144
N_POWER_OFFSET = 96
STATUS = {0: "ok", 1: "wrong", 2: "timeout", 3: "axi_error", 4: "error", 5: "error"}


class BoardUnsafe(RuntimeError):
    """The board's debug targets look wrong: stop using it and tell the user."""


def platform_files(site, bcfg):
    ws = Path(site["vitis_ws"])
    p = bcfg["platform"]
    exp = ws / f"plat_{p}" / "export" / f"plat_{p}"
    return {"fsbl": exp / "sw" / "boot" / "fsbl.elf", "psu_init": exp / "hw" / "sdt" / "psu_init.tcl",
            "elf": ws / f"app_dse_{p}" / "build" / f"app_dse_{p}.elf"}


def _filter(bcfg):
    return f'jtag_cable_serial =~ "{bcfg["cable"]}*"'


def _xsdb(site, script, log, timeout_s):
    log = Path(log)
    tcl = log.with_suffix(".tcl")
    tcl.write_text(script)
    with open(log, "w") as f:
        code = proc.run([site["xsdb"], str(tcl)], timeout=timeout_s, stdout=f, stderr=subprocess.STDOUT)
    out = log.read_text(errors="replace")
    if code == 124:
        out += "\nTIMEOUT\n"
        log.write_text(out)
    return code, out


def check_targets(site, bcfg, log):
    """Read-only look at the board's targets. Raises BoardUnsafe if PSU/APU are missing or a target reports an error."""
    script = f'connect\nputs "TARGETS_BEGIN"\nputs [targets -nocase -filter {{{_filter(bcfg)}}}]\nputs "TARGETS_END"\ndisconnect\n'
    code, out = _xsdb(site, script, log, 60)
    m = re.search(r"TARGETS_BEGIN\n(.*?)TARGETS_END", out, re.S)
    text = m.group(1) if m else out
    missing = [t for t in ("PSU", "APU", "Cortex-A53 #0", "PS TAP") if t not in text]
    if code != 0 or missing or re.search(r"error", text, re.I):
        raise BoardUnsafe(f"targets not as expected (exit {code}, missing {missing}):\n{text.strip()}")
    return text


def _ctrl_words(bench, bcfg):
    w = [CTRL_MAGIC, int(bench["correctness_runs"]), int(bench["loop_seconds"] * 1000),
         int(bench["idle_seconds"] * 1000), int(bcfg.get("sample_ms", 0))]
    return w + [0] * (16 - len(w))


def run_timeout_s(bench):
    return int(bench["idle_seconds"] + bench["loop_seconds"] + 2 * bench["correctness_runs"] + 60)


def job_script(site, bcfg, bit, pl0_ref_ctrl, runs, bench):
    """xsdb script: program the board once, then one bench run per (blob, run_dir)."""
    f = platform_files(site, bcfg)
    mask, value = (int(x, 16) for x in pl0_ref_ctrl.split(":"))
    ctrl = " ".join(f"0x{w:08x}" for w in _ctrl_words(bench, bcfg))
    tmo_ms = run_timeout_s(bench) * 1000
    lines = [
        f'set c {{{_filter(bcfg)}}}',
        'proc tgt {pat} { global c; targets -set -nocase -filter "$c && name =~ \\"$pat\\"" }',
        "connect",
        "tgt PSU", "mwr 0xff5e0200 0x0100", "rst -system", "after 2000",
        'tgt "Cortex-A53 #0"', "rst -processor -clear-registers", f"dow {{{f['fsbl']}}}", "con",
        f"after {int(bcfg.get('fsbl_wait_ms', 8000))}", "catch {stop}",
        'puts "FSBL done"',
        'tgt "PS TAP"', f"fpga -file {{{bit}}}", 'puts "FPGA programmed"',
        'tgt "APU*"', f"source {{{f['psu_init']}}}", "psu_ps_pl_isolation_removal", "after 500",
        "set v [mrd -force -value 0xFF5E00C0]",
        f"mwr -force 0xFF5E00C0 [expr {{($v & ~0x{mask:08x}) | 0x{value:08x}}}]",
        'puts "PL0_REF_CTRL [format 0x%08x [mrd -force -value 0xFF5E00C0]]"',
    ]
    for blob, run_dir in runs:
        lines += [
            f'puts "RUN_BEGIN {run_dir}"',
            'tgt "APU*"', "psu_ps_pl_reset_config",
            'tgt "Cortex-A53 #0"', "rst -processor -clear-registers",
            f"dow {{{f['elf']}}}",
            f"dow -data {{{blob}}} 0x{BLOB_ADDR:08x}",
            f"mwr -force 0x{CTRL_ADDR:08x} [list {ctrl}]",
            f"mwr -force 0x{RESULT_ADDR:08x} 0 {RESULT_SIZE // 4}",
            "con",
            'tgt "APU*"',
            "set t0 [clock milliseconds]; set done 0",
            f"while {{[clock milliseconds] - $t0 < {tmo_ms}}} {{",
            "  after 1000",
            f"  if {{![catch {{mrd -force -value 0x{RESULT_ADDR + 8:08x}}} d] && $d == 1}} {{ set done 1; break }}",
            "}",
            'tgt "Cortex-A53 #0"', "catch {stop}", "after 200",
            'tgt "APU*"',
            f"mrd -force -bin -file {{{run_dir}/result.bin}} 0x{RESULT_ADDR:08x} {RESULT_SIZE // 4}",
            f"set n [mrd -force -value 0x{RESULT_ADDR + N_POWER_OFFSET:08x}]",
            f"if {{$n > 0 && $n <= 16384}} {{ mrd -force -bin -file {{{run_dir}/power.bin}} 0x{POWER_ADDR:08x} [expr {{$n * 4}}] }}",
            'puts "RUN_END done=$done seconds=[expr {([clock milliseconds] - $t0) / 1000.0}]"',
        ]
    lines.append("disconnect")
    script = "\n".join(lines) + "\n"
    for a in re.findall(r"0x([0-9a-fA-F]{8})\b", script):
        assert not (PL_RANGE[0] <= int(a, 16) < PL_RANGE[1]), f"PL address 0x{a} in xsdb script"
    return script


def parse_result(path):
    data = Path(path).read_bytes() if Path(path).exists() else b""
    if len(data) < RESULT_SIZE:
        return None
    return dict(zip(RESULT_FIELDS, struct.unpack(RESULT_FMT, data[:RESULT_SIZE])))


def parse_power(path):
    """[(t_ms, mw, phase)] from power.bin."""
    p = Path(path)
    if not p.exists():
        return []
    data = p.read_bytes()
    return [struct.unpack_from("<IIII", data, i)[:3] for i in range(0, len(data) - 15, 16)]


def evaluate(run_dir, res):
    """Row fields for board_runs from a parsed result (None: the app did not answer)."""
    run_dir = Path(run_dir)
    if res is None or res["magic"] != RESULT_MAGIC:
        return {"status": "timeout", "message": "no result structure (app did not start or hung early)"}
    row = {"runs": res["runs"], "errors": res["errors"], "axi_timeouts": res["axi_timeouts"], "stage": res["stage"],
           "loop_inferences": res["loop_inferences"], "loop_seconds": res["loop_ns"] / 1e9,
           "p_idle_mw": res["p_idle_mw"], "p_busy_mw": res["p_busy_mw"], "n_samples": res["n_power"]}
    if res["t_avg_ns"]:
        row.update(t_inf_us_min=res["t_min_ns"] / 1e3, t_inf_us_avg=res["t_avg_ns"] / 1e3, t_inf_us_max=res["t_max_ns"] / 1e3)
        if res["p_busy_mw"]:
            # mW * ns = 1e-12 J = 1e-6 uJ
            row["e_inf_total_uj"] = res["p_busy_mw"] * res["t_avg_ns"] * 1e-6
            if res["p_idle_mw"]:
                row["e_inf_uj"] = (res["p_busy_mw"] - res["p_idle_mw"]) * res["t_avg_ns"] * 1e-6
    if not res["done"]:
        row.update(status="timeout", message=f"app did not finish, stage {res['stage']}")
    else:
        row["status"] = STATUS.get(res["status"], "error")
        if res["errors"]:
            row["message"] = (f"{res['errors']} wrong words, first at {res['first_err_index']}: "
                              f"got 0x{res['first_err_got']:016x} expected 0x{res['first_err_exp']:016x}")
    with open(run_dir / "power.csv", "w") as f:
        f.write("t_ms,mw,phase\n")
        for t, mw, ph in parse_power(run_dir / "power.bin"):
            f.write(f"{t},{mw},{ph}\n")
    (run_dir / "result.json").write_text(json.dumps({**res, **row}, indent=1))
    return row


def _uart_start(bcfg, path, seconds):
    tty = bcfg.get("uart")
    if not tty:
        return None
    subprocess.run(["stty", "-F", tty, "115200", "raw", "-echo"], capture_output=True)
    return subprocess.Popen(["timeout", str(seconds), "cat", tty], stdout=open(path, "wb"), stderr=subprocess.DEVNULL)


def run_job(site, board, bcfg, build, runs, bench, job_dir):
    """Program build (dict with bit_path, pl0_ref_ctrl) and run each (run_id, blob) in runs.

    Returns {run_id: row}. Raises BoardUnsafe before touching the board if its targets look wrong,
    and after a failed run on a board with unsafe_dap if they look wrong then."""
    job_dir = Path(job_dir)
    job_dir.mkdir(parents=True, exist_ok=True)
    check_targets(site, bcfg, job_dir / "targets_before.log")
    pairs = []
    for run_id, blob in runs:
        d = job_dir / run_id
        d.mkdir(exist_ok=True)
        for f in ("result.bin", "power.bin"):
            (d / f).unlink(missing_ok=True)
        pairs.append((run_id, blob, d))
    script = job_script(site, bcfg, build["bit_path"], build["pl0_ref_ctrl"], [(b, d) for _, b, d in pairs], bench)
    timeout_s = 120 + int(bcfg.get("fsbl_wait_ms", 8000)) // 1000 + len(pairs) * (run_timeout_s(bench) + 30)
    uart = _uart_start(bcfg, job_dir / "uart.txt", timeout_s)
    t0 = time.time()
    code, out = _xsdb(site, script, job_dir / "xsdb.log", timeout_s)
    if uart:
        uart.terminate()
    rows = {}
    for run_id, _, d in pairs:
        row = evaluate(d, parse_result(d / "result.bin"))
        row.update(board=board, ts=t0, dir=str(d))
        if row["status"] == "timeout" and code != 0:
            row["message"] = (row.get("message", "") + f"; xsdb exit {code}").strip("; ")
        rows[run_id] = row
    if bcfg.get("unsafe_dap") and (code != 0 or any(r["status"] != "ok" for r in rows.values())):
        check_targets(site, bcfg, job_dir / "targets_after.log")
    return rows
