# This file is part of the OpenEye project.
# © Fachhochschule Dortmund – University of Applied Sciences and Arts (until 2025), Universität Duisburg-Essen (since 2025).
# SPDX-License-Identifier: SHL-2.1
# For more details, see the LICENSE file in the root directory of this project.
"""Write the DMA streams of a whole net into one binary blob for the board bench app (oe_bench.c).

Input: the demo directory of `make gen_files` (or `make run`) with plan.pkl. Every transmission of
every hardware layer becomes one transfer. Transmissions whose results go to the host (quantized
output: intermediate layers that send to the host, and the last layer) get their expected bytes and
a mask, computed like the testbench check (rtl_stream_checkers.quantized_output_words). The layout is
described in oe_blob.h.

The input stream of a layer that reads its activations from the host is the stream of the plan,
built from the reference; the testbench asserts that it equals the stream built from the received
results, so it is the right one whenever the received results are correct.

    PYTHONPATH=src python fpga/sw/make_stream_blob.py -d DEMO_DIR -o blob.bin [--net TEXT]
"""

import argparse
import struct
from pathlib import Path

import numpy as np

import generate_dma_header as gdh

MAGIC = 0x4C42454F
VERSION = 1
HEADER = struct.Struct("<IIIIQQQQ64s")
TRANSFER = struct.Struct("<QQIIHHI")
ALIGN = 64


def align(n):
    return (n + ALIGN - 1) // ALIGN * ALIGN


def read_words(path):
    """64-bit words of a stream file (one decimal word per line) as little-endian bytes."""
    return np.array(path.read_text().split(), dtype=np.uint64).astype("<u8").tobytes()


def expected_output(oep, part, art):
    """Reference bytes and mask of one transmission with quantized output."""
    from open_eye import rtl_stream_checkers as rsc

    words = rsc.quantized_output_words(oep, part, rsc.transmission_results(part, art.quantized_results))
    ref, mask = bytearray(), bytearray()
    for word in words:
        for j in range(gdh.WORD_BYTES):  # little endian: byte j is bits 8j..8j+7
            bits = word[len(word) - 8 * (j + 1): len(word) - 8 * j]
            undefined = "-" in bits
            ref.append(0 if undefined else int(bits, 2))
            mask.append(0 if undefined else 0xFF)
    return bytes(ref), bytes(mask)


def collect(demo_dir, plan_path):
    from open_eye import execution_plan as ep

    plan = ep.load_execution_plan(str(plan_path))
    oep = plan.openeye_parameter
    if int(oep.DMA_BITWIDTH) != 64:
        raise SystemExit(f"DMA_BITWIDTH={oep.DMA_BITWIDTH}: the board designs use 64 bit")
    transfers = []  # (layer, part, last, tx bytes, ref, mask)
    layer = 0
    for art in plan.artifacts:
        layer_dir = demo_dir / f"layer_{art.layer_name}"
        if not art.lpar.use_layer_on_hw or not layer_dir.is_dir():
            continue
        files = gdh.layer_streams(layer_dir)
        lpar = art.lpar
        n = int(lpar.needed_total_transmissions)
        if n != len(files):
            raise SystemExit(f"{layer_dir.name}: {n} transmissions in the plan, {len(files)} stream files")
        for i, f in enumerate(files):
            part = lpar.for_transmission(i)
            ref = mask = b""
            if part.quantize_output:
                ref, mask = expected_output(oep, part, art)
            elif art.is_output_layer and not part.store_in_psum:
                raise SystemExit(f"{art.layer_name} sends 32-bit psums; build the plan with QUANTIZE_OUTPUT=1")
            transfers.append((layer, i, i == n - 1, read_words(f), ref, mask))
        print(f"{art.layer_name}: {n} transfers, {sum(len(t[3]) for t in transfers if t[0] == layer)} bytes, "
              f"{sum(len(t[4]) for t in transfers if t[0] == layer)} bytes back")
        layer += 1
    return transfers, layer


def write_blob(transfers, n_layers, out, net):
    table_off = align(HEADER.size)
    pos = align(table_off + TRANSFER.size * len(transfers))
    entries = []
    for layer, part, last, tx, ref, mask in transfers:
        tx_off = pos
        pos = align(pos + len(tx))
        entries.append([tx_off, 0, len(tx), len(ref), layer, part, int(last)])
    for entry, (_, _, _, _, ref, _) in zip(entries, transfers):
        if ref:
            entry[1] = pos
            pos = align(pos + 2 * len(ref))
    size = pos
    total_tx = sum(len(t[3]) for t in transfers)
    total_rx = sum(len(t[4]) for t in transfers)
    with open(out, "wb") as f:
        f.write(HEADER.pack(MAGIC, VERSION, len(transfers), n_layers, total_tx, total_rx, table_off, size,
                            net.encode()[:63]))
        f.seek(table_off)
        for e in entries:
            f.write(TRANSFER.pack(*e))
        for e, t in zip(entries, transfers):
            f.seek(e[0])
            f.write(t[3])
            if t[4]:
                f.seek(e[1])
                f.write(t[4])
                f.write(t[5])
        f.truncate(size)
    return size, total_tx, total_rx


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-d", "--demo-dir", type=Path, required=True)
    parser.add_argument("--plan", type=Path, help="plan.pkl (default: DEMO_DIR/plan.pkl)")
    parser.add_argument("-o", "--out", type=Path, required=True)
    parser.add_argument("--net", default="", help="description stored in the blob")
    args = parser.parse_args()
    transfers, n_layers = collect(args.demo_dir, args.plan or args.demo_dir / "plan.pkl")
    size, tx, rx = write_blob(transfers, n_layers, args.out, args.net)
    print(f"{args.out}: {n_layers} layers, {len(transfers)} transfers, {tx} bytes in, {rx} bytes back, "
          f"blob {size} bytes")


if __name__ == "__main__":
    main()
