# This file is part of the OpenEye project.
# SPDX-License-Identifier: SHL-2.1
"""Vivado build of a (config, board, MHz) with fpga/vivado/create_project.tcl, report parsing, artefacts.

Directory builds/<cfg>_<board>_<mhz>/: build.log, utilization.rpt, timing.rpt, design.bit, design.xsa,
psu_init.tcl (from the XSA) and the project p/ (deleted unless keep_projects).
"""
import hashlib
import re
import shutil
import subprocess
import time
import zipfile
from pathlib import Path

from . import REPO
from . import params as prm
from . import proc

TCL = REPO / "fpga" / "vivado" / "create_project.tcl"
_UTIL = {"lut": "CLB LUTs", "ff": "CLB Registers", "bram": "Block RAM Tile", "uram": "URAM", "dsp": "DSPs"}
_NO_FIT = re.compile(r"UTLZ-1|Place 30-640|over-?utilized|more .* than are available", re.I)


def parse_utilization(text):
    """{lut, ff, bram, uram, dsp} and their percentages from report_utilization."""
    out = {}
    for key, name in _UTIL.items():
        m = re.search(r"^\|\s*" + re.escape(name) + r"\s*\|\s*([\d.]+)\s*\|.*\|\s*([\d.<]+)\s*\|\s*$", text, re.M)
        if m:
            out[key] = float(m.group(1)) if key == "bram" else int(float(m.group(1)))
            pct = m.group(2).lstrip("<")
            out[f"{key}_pct"] = float(pct)
    return out


def parse_timing_summary(text):
    """WNS, TNS, WHS of the 'Design Timing Summary' table."""
    m = re.search(r"Design Timing Summary.*?\n\s*-+.*?\n\s*([-\d.]+)\s+([-\d.]+)\s+\d+\s+\d+\s+([-\d.]+)", text, re.S)
    if not m:
        return {}
    return {"wns": float(m.group(1)), "tns": float(m.group(2)), "whs": float(m.group(3))}


def xsa_clock(xsa):
    """(PL0_REF_CTRL value as hex string, actual pl_clk0 MHz) from the XSA."""
    with zipfile.ZipFile(xsa) as z:
        init = z.read("psu_init.tcl").decode(errors="replace")
        hwh = next((z.read(n).decode(errors="replace") for n in z.namelist() if n.endswith(".hwh")), "")
    m = re.search(r"mask_write\s+0XFF5E00C0\s+(0x[0-9A-Fa-f]+)\s+(0x[0-9A-Fa-f]+)", init)
    ctrl = f"{m.group(1)}:{m.group(2)}" if m else None  # mask:value
    f = re.search(r'NAME="PSU__CRL_APB__PL0_REF_CTRL__ACT_FREQMHZ"\s+VALUE="([\d.]+)"', hwh)
    return ctrl, (float(f.group(1)) if f else None)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def command(site, board, board_cfg, build_dir, cfg_params, mhz, jobs):
    return [site["vivado"], "-mode", "batch", "-nojournal", "-log", str(build_dir / "build.log"),
            "-source", str(TCL), "-tclargs", board, "-name", "p", "-dir", str(build_dir),
            "-ip_repo", site["ip_repo"], "-pl_mhz", str(mhz), "-ila", "0", "-jobs", str(jobs),
            "-build", "1", "-force", *[str(x) for x in board_cfg.get("build_flags", [])], *prm.ip_args(cfg_params)]


def run(site, board, board_cfg, build_dir, cfg_params, mhz, jobs=8, keep_project=False, timeout_s=8 * 3600):
    """Build and evaluate; returns a dict for the builds table."""
    build_dir = Path(build_dir)
    if build_dir.exists():
        shutil.rmtree(build_dir)
    build_dir.mkdir(parents=True)
    cmd = command(site, board, board_cfg, build_dir, cfg_params, mhz, jobs)
    (build_dir / "command.txt").write_text(" ".join(cmd) + "\n")
    t0 = time.time()
    with open(build_dir / "build.out", "w") as f:
        code = proc.run(cmd, timeout=timeout_s, cwd=build_dir, stdout=f, stderr=subprocess.STDOUT)
    secs = time.time() - t0
    return evaluate(build_dir, code, secs, keep_project, board_cfg)


def evaluate(build_dir, code, secs, keep_project=False, board_cfg=None):
    build_dir = Path(build_dir)
    proj = build_dir / "p"
    out = (build_dir / "build.out").read_text(errors="replace") if (build_dir / "build.out").exists() else ""
    row = {"seconds": secs, "log_path": str(build_dir / "build.out"),
           "flags": " ".join(map(str, (board_cfg or {}).get("build_flags", [])))}
    logs = out
    for log in proj.glob("p.runs/*/runme.log"):
        logs += log.read_text(errors="replace")
    util = proj / "utilization.rpt"
    if util.exists():
        shutil.copy(util, build_dir / "utilization.rpt")
        row.update(parse_utilization(util.read_text()))
    tsum = next(iter(proj.glob("p.runs/impl_1/*_timing_summary_routed.rpt")), None)
    if tsum:
        shutil.copy(tsum, build_dir / "timing.rpt")
        row.update(parse_timing_summary(tsum.read_text()))
    m = re.search(r"INFO: timing WNS ([-\d.]+) ns, WHS ([-\d.]+) ns", out)
    if m:
        row["wns"], row["whs"] = float(m.group(1)), float(m.group(2))
    bit = next(iter(proj.glob("p.runs/impl_1/*.bit")), None)
    xsa = next(iter(proj.glob("*.xsa")), None)
    if bit:
        shutil.copy(bit, build_dir / "design.bit")
        row["bit_path"] = str(build_dir / "design.bit")
        row["bit_sha256"] = sha256(build_dir / "design.bit")
    if xsa:
        shutil.copy(xsa, build_dir / "design.xsa")
        ctrl, mhz = xsa_clock(xsa)
        row["pl0_ref_ctrl"], row["mhz_actual"] = ctrl, mhz
    said = set(l.strip() for l in out.splitlines() if l.startswith("ERROR:"))  # not the '#' echo of the Tcl source
    m = re.search(r"^INFO: avoid_(?:regions|rects): .*$", out, re.M)
    if m:
        row["message"] = m.group(0)[6:]
    # the Tcl checks timing first, so a design with negative slack never prints the avoid error: use the INFO line
    used = re.search(r"(\d+) cells, \d+ nets touch .*?, (\d+) use", m.group(0)) if m else None
    if any(l.startswith("ERROR: the design uses the") for l in said) or (used and (int(used.group(1)) or int(used.group(2)))):
        row["status"] = "avoid_failed"
    elif code == 0 and bit:
        row["status"] = "ok"
    elif bit and "ERROR: timing not met" in said:
        row["status"] = "timing_failed"
    elif _NO_FIT.search(logs):
        row["status"] = "does_not_fit"
    else:
        row["status"] = "error"
        if code == 124:
            row["message"] = "build timeout"
    if row["status"] in ("error", "does_not_fit"):
        errs = [l for l in logs.splitlines() if l.startswith("ERROR")]
        row["message"] = (errs[0] if errs else f"exit code {code}")[:500]
    if not keep_project and proj.exists():
        shutil.rmtree(proj, ignore_errors=True)
    return row
