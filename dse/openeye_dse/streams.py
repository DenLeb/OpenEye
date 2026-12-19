# This file is part of the OpenEye project.
# SPDX-License-Identifier: SHL-2.1
"""Streams of a (config, net) pair: own copy of the repository, Python-only generation, blob for the board.

Blob format (little endian, read by bench_app/oe_blob.h):
  header (64 bytes): magic 'OEBL', version, n_transfers, flags, total_bytes (u64), ref_offset (u64),
                     ref_bytes (u64), mask_offset (u64), rest 0
  table: n_transfers x {offset u64, length u64, out_len u64, reserved u64}
  data: the transfers (64-bit words of dma_stream_input*.txt), each 64-byte aligned, then the
        reference and its mask (same length, 0xFF = byte is defined), both 64-byte aligned.
out_len is the number of bytes read back while the transfer runs (only the last transfer for now).

Reference (board_ref.txt next to demo/, which make run_isolated rewrites; one binary word per line, '-' = undefined bit), written by
layer_info from the plan: quantized output -> rtl_stream_checkers.quantized_output_words (as the
testbench checks it); 32-bit output of a dense/GEMM layer -> dma_stream_ref.txt. The 32-bit output of
a conv layer has no exact word reference (dma_stream_ref.txt is only a debug file there): such nets
need QUANTIZE_OUTPUT=1 (or end with pooling).
"""
import hashlib
import json
import os
import struct
import subprocess
import sys
import time
from pathlib import Path

from . import REPO

MAGIC = 0x4C42454F  # 'OEBL'
VERSION = 1
HEADER = 64
ENTRY = 32
ALIGN = 64
REF_NAME = "board_ref.txt"
MAX_TRANSFER = (1 << 20) - 1  # c_sg_length_width 20 of the AXI DMA in create_project.tcl

sys.path.insert(0, str(REPO / "test" / "cocotb_fpga"))
import make_runner  # noqa: E402  (workspace copy, reused as is)
from . import proc  # noqa: E402


def fixed_settings(seed):
    """Settings of every run besides parameters and net."""
    return {"USE_RANDOM_VALUES": "1", "OPENEYE_LAYER_SEED": str(seed), "OPENEYE_SEED": str(seed), "LOGGER_LEVEL": "20", "WAVES": "0",
            "OPENEYE_BIAS_STEP": "1000"}


def make_args(params_env, net_env, seed, extra=None):
    settings = {**params_env, **net_env, **fixed_settings(seed), **(extra or {})}
    return [f"{k}={v}" for k, v in settings.items()]


def tb_dir(stream_dir):
    return Path(stream_dir).resolve() / "workspace" / "test" / "cocotb_fpga"


def ensure_workspace(stream_dir):
    ws = Path(stream_dir).resolve() / "workspace"
    if not (ws / "test" / "cocotb_fpga" / "Makefile").exists():
        if ws.exists():
            import shutil
            shutil.rmtree(ws)
        make_runner._create_workspace(ws)
    return tb_dir(stream_dir)


def run_make(cwd, targets, args, log, timeout=None, extra_env=None):
    """make <targets> <args> in cwd, output to log; returns (exit code, seconds). 124 = timeout."""
    ws = Path(cwd).parents[1]
    env = os.environ | {"PWD": str(cwd), "PYTHONPATH": os.pathsep.join(
        filter(None, [str(ws / "src"), str(cwd), os.environ.get("PYTHONPATH")]))} | (extra_env or {})
    t0 = time.time()
    with open(log, "w") as f:
        code = proc.run(["make", *targets, *args], timeout=timeout, cwd=cwd, env=env, stdout=f, stderr=subprocess.STDOUT)
    return code, time.time() - t0


_LAYER_INFO = r"""
import json, os, sys
from open_eye import execution_plan as ep
plan = ep.load_execution_plan(sys.argv[1])
hw = [a for a in plan.artifacts if getattr(a.lpar, "use_layer_on_hw", True)]
last = hw[-1]
lp = last.lpar
ref_kind = None
if getattr(lp, "tiles", None):
    ref_kind = "tiled"
elif getattr(lp, "quantize_output", 0):
    from open_eye.rtl_stream_checkers import quantized_output_words
    lines = quantized_output_words(plan.openeye_parameter, lp, last.quantized_results)
    ref_kind = "quantized"
else:
    name = str(last.layer_name)
    if any(k in name for k in ("dense", "gemm", "matmul")):
        with open(os.path.join(sys.argv[2], f"layer_{name}", "dma_stream_ref.txt")) as f:
            lines = f.read().split()
        ref_kind = "psum32"
    else:
        ref_kind = "conv_psum32"
if ref_kind in ("quantized", "psum32"):
    with open(sys.argv[3], "w") as f:
        f.write("\n".join(lines) + "\n")
out = []
for a in plan.artifacts:
    lp = a.lpar
    if not getattr(lp, "use_layer_on_hw", True):
        continue
    out.append({"name": str(a.layer_name), "to_host": bool(getattr(lp, "output_to_host", False)),
                "output_layer": bool(a.is_output_layer), "tiles": len(getattr(lp, "tiles", None) or []),
                "transmissions": int(getattr(lp, "needed_total_transmissions", 1))})
print(json.dumps({"layers": out, "ref_kind": ref_kind}))
"""


def layer_order(tb):
    """Hardware layer names in net order from demo/hw_layer_entries.txt ('idx:idx_name')."""
    names = []
    for entry in (tb / "demo" / "hw_layer_entries.txt").read_text().split():
        idx, dir_name = entry.split(":", 1)
        names.append(dir_name[len(idx) + 1:] if dir_name.startswith(idx + "_") else dir_name)
    return names


def layer_files(layer_dir):
    """Input stream files of a layer in transfer order (first transmission, then the tiles)."""
    files = []
    for f in layer_dir.glob("dma_stream_input*.txt"):
        stem = f.name[len("dma_stream_input"):-len(".txt")]
        if stem == "":
            files.append((0, f))
        elif stem.startswith("_") and stem[1:].isdigit():
            files.append((int(stem[1:]), f))
    return [f for _, f in sorted(files)]


def _pad(b):
    return b + bytes(-len(b) % ALIGN)


def words_bytes(words):
    return b"".join(struct.pack("<Q", w & 0xFFFFFFFFFFFFFFFF) for w in words)


def build_blob(demo, layers, ref_path=None):
    """Blob bytes and summary for the layers (net order) of a demo directory."""
    transfers = []
    for name in layers:
        files = layer_files(demo / f"layer_{name}")
        if not files:
            raise FileNotFoundError(f"no dma_stream_input*.txt for layer {name}")
        for f in files:
            transfers.append(words_bytes(int(x) for x in f.read_text().split()))
    last = demo / f"layer_{layers[-1]}"
    if len(layer_files(last)) > 1:
        raise ValueError(f"last layer {layers[-1]} is sent in several tiles: not supported yet")
    ref, mask = ref_and_mask(Path(ref_path or Path(demo).parent / REF_NAME).read_text().split())
    big = max([len(t) for t in transfers] + [len(ref)])
    if big > MAX_TRANSFER:
        raise ValueError(f"a transfer of {big} bytes exceeds the DMA limit of {MAX_TRANSFER} bytes")
    n = len(transfers)
    offset = HEADER + n * ENTRY
    offset += -offset % ALIGN
    table, data = b"", b""
    for i, t in enumerate(transfers):
        out_len = len(ref) if i == n - 1 else 0
        table += struct.pack("<QQQQ", offset + len(data), len(t), out_len, 0)
        data += _pad(t)
    ref_offset = offset + len(data)
    data += _pad(ref)
    mask_offset = offset + len(data)
    data += _pad(mask)
    total = offset + len(data)
    header = struct.pack("<IIIIQQQQ", MAGIC, VERSION, n, 1, total, ref_offset, len(ref), mask_offset)
    header += bytes(HEADER - len(header))
    head = header + table
    head += bytes(offset - len(head))
    blob = head + data
    assert len(blob) == total
    return blob, {"n_transfers": n, "bytes": sum(len(t) for t in transfers), "out_bytes": len(ref)}


def ref_and_mask(lines, word_bits=64):
    """Reference bytes and mask bytes (0xFF defined, 0x00 undefined) of binary words with '-'."""
    ref, mask = b"", b""
    for line in lines:
        line = line.strip().zfill(word_bits)
        value = int(line.replace("-", "0"), 2)
        defined = int("".join("0" if c == "-" else "1" for c in line), 2)
        ref += struct.pack("<Q", value)
        mask += bytes(0xFF if (defined >> (8 * i)) & 0xFF == 0xFF else 0 for i in range(word_bits // 8))
    return ref, mask


def read_blob(blob):
    """Inverse of build_blob: (transfers, out_lens, reference, mask) for tests."""
    magic, version, n, _, total, ref_offset, ref_bytes, mask_offset = struct.unpack_from("<IIIIQQQQ", blob)
    assert magic == MAGIC and version == VERSION and total == len(blob)
    transfers, outs = [], []
    for i in range(n):
        off, length, out_len, _ = struct.unpack_from("<QQQQ", blob, HEADER + i * ENTRY)
        transfers.append(blob[off:off + length])
        outs.append(out_len)
    return transfers, outs, blob[ref_offset:ref_offset + ref_bytes], blob[mask_offset:mask_offset + ref_bytes]


def generate(stream_dir, params_env, net, seed, log_name="streams.log"):
    """Create the workspace, generate headers and streams, write blob.bin. Returns a dict for the db."""
    stream_dir = Path(stream_dir).resolve()
    stream_dir.mkdir(parents=True, exist_ok=True)
    tb = ensure_workspace(stream_dir)
    args = make_args(params_env, net.env, seed)
    code, secs = run_make(tb, ["gen_rtl", "gen_files"], args, stream_dir / log_name)
    if code != 0:
        tail = (stream_dir / log_name).read_text()[-2000:]
        return {"status": "mapping_failed", "seconds": secs, "message": tail.strip().splitlines()[-1:] and
                tail.strip().splitlines()[-1][:500]}
    demo = tb / "demo"
    layers = net.layers or layer_order(tb)
    info = layer_info(tb)
    if info is None:
        return {"status": "error", "seconds": secs, "message": "plan.pkl could not be read"}
    host = [l["name"] for l in info["layers"] if l["to_host"] and l["name"] != layers[-1]]
    if host:
        return {"status": "mapping_failed", "seconds": secs,
                "message": f"intermediate results through the host not supported yet: {host}"}
    if info["ref_kind"] not in ("quantized", "psum32"):
        why = {"tiled": "last layer is sent in tiles (not supported yet)",
               "conv_psum32": "32-bit conv output has no exact word reference: set QUANTIZE_OUTPUT=1"}
        return {"status": "mapping_failed", "seconds": secs, "message": why.get(info["ref_kind"], info["ref_kind"])}
    try:
        blob, summary = build_blob(demo, layers)
    except (ValueError, FileNotFoundError) as e:
        return {"status": "mapping_failed", "seconds": secs, "message": str(e)}
    path = stream_dir / "blob.bin"
    path.write_bytes(blob)
    (stream_dir / "layers.json").write_text(json.dumps({"layers": layers, "info": info}, indent=1))
    return {"status": "ok", "seconds": secs, "blob_path": str(path),
            "blob_sha256": hashlib.sha256(blob).hexdigest(), **summary, "message": ",".join(layers)}


def layer_info(tb):
    """{"layers": [...], "ref_kind": ...} from plan.pkl, writes board_ref.txt next to demo/; None on failure."""
    tb = Path(tb).resolve()
    ws = tb.parents[1]
    env = os.environ | {"PYTHONPATH": os.pathsep.join([str(ws / "src"), str(tb)])}
    r = subprocess.run([sys.executable, "-c", _LAYER_INFO, str(tb / "demo" / "plan.pkl"), str(tb / "demo"), str(tb / REF_NAME)], cwd=tb, env=env,
                       capture_output=True, text=True)
    if r.returncode != 0:
        return None
    try:
        return json.loads(r.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        return None
