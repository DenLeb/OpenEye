# This file is part of the OpenEye project.
# © Fachhochschule Dortmund – University of Applied Sciences and Arts (until 2025), Universität Duisburg-Essen (since 2025).
# SPDX-License-Identifier: SHL-2.1
# For more details, see the LICENSE file in the root directory of this project.
"""Board-like test of OpenEye_FPGA: send the DMA streams of a whole net as an AXI DMA does.

OpenEye_FPGA_tb.py sends one word per cycle and waits for ready_dma_o between the layers. An AXI DMA
on the board instead transfers a word only on valid && ready, may leave gaps in valid and sends the
next stream right after the previous one. This test does the same with the streams of an earlier
`make run` and compares the output of the last layer, like fpga/sw/openeye_test.c, for several
inferences in a row without reset.

Run it with the configuration that wrote the streams, after a run with ISOLATED_LAYER_TRIALS=0:

    make run LAYER=MNIST ISOLATED_LAYER_TRIALS=0 ...            # writes demo/layer_<name>/
    make run LAYER=MNIST MODULE=OpenEye_FPGA_board_tb COCOTB_TEST_MODULES=OpenEye_FPGA_board_tb \\
        TESTCASE=board_like OPENEYE_BOARD_LAYERS=conv2d,conv2d_1,conv2d_2,dense ...

Environment:
    OPENEYE_BOARD_LAYERS     layer names in net order, comma separated (required)
    OPENEYE_BOARD_DEMO       directory with layer_<name>/dma_stream_input.txt (default: demo next to this file)
    OPENEYE_BOARD_RUNS       inferences in a row (default 2)
    OPENEYE_BOARD_GAP_P      probability of a gap in valid before a word (default 0)
    OPENEYE_BOARD_GAP_SEED   seed of the gaps (default 1)
    OPENEYE_BOARD_LAYER_GAP  idle cycles between the streams (default 0: back to back)
    OPENEYE_BOARD_TIMEOUT_US time limit of one inference (default 20000)
    OPENEYE_BOARD_REF        reference file instead of dma_stream_ref.txt of the last layer: one binary
                             word per line, '-' marks bits that are not compared (undefined bytes of
                             a quantized output); written by dse/openeye_dse/streams.py as board_ref.txt
    OPENEYE_BOARD_BLOB       blob of the board bench app (fpga/sw/make_stream_blob.py, also .lz4): play its
                             transfers like fpga/sw/oe_bench.c and compare every output; OPENEYE_BOARD_LAYERS
                             and OPENEYE_BOARD_REF are then not needed
    OPENEYE_BOARD_SNAP       debugging with OPENEYE_BOARD_BLOB: 1 reports the signals of the top level and its
                             children that differ before the same transfer of the first two inferences
    OPENEYE_BOARD_WRITES     debugging with OPENEYE_BOARD_BLOB: 1 hashes the writes into the iact and psum
                             buffers per transfer and reports the transfers whose writes differ between
                             the first two inferences (the first such transfer is the faulty layer)
    OPENEYE_BOARD_SNAP_STATE debugging: main FSM state (e.g. 7, START_CONVERTER); at each entry the
                             signals of the top level are recorded, and the test reports those that
                             differ between the first two inferences
"""

import os
import random

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import FallingEdge, ReadOnly, RisingEdge, SimTimeoutError, Timer, with_timeout

CLK_NS = 10


def load_blob(path):
    """Transfers of a board blob (fpga/sw/make_stream_blob.py, layout in oe_blob.h) as
    (layer, part, 64-bit words, expected bytes, mask bytes)."""
    import struct

    with open(path, "rb") as f:
        data = f.read()
    if data[:4] == b"\x04\x22\x4d\x18":  # lz4 frame
        import lz4.frame

        data = lz4.frame.decompress(data)
    magic, version, n_transfers, _, _, _, table_off, _, _ = struct.unpack_from("<IIIIQQQQ64s", data, 0)
    assert magic == 0x4C42454F and version == 1, f"{path}: no blob"
    transfers = []
    for i in range(n_transfers):
        tx_off, ref_off, tx_len, rx_len, layer, part, _ = struct.unpack_from("<QQIIHHI", data, table_off + 32 * i)
        words = list(struct.unpack_from(f"<{tx_len // 8}Q", data, tx_off))
        transfers.append((layer, part, words, data[ref_off:ref_off + rx_len], data[ref_off + rx_len:ref_off + 2 * rx_len]))
    return transfers


def load_streams(demo, layers, ref_file=None):
    """Input streams of all layers and the expected output of the last one as (value, mask) pairs."""
    streams = []
    for layer in layers:
        with open(os.path.join(demo, f"layer_{layer}", "dma_stream_input.txt")) as f:
            streams.append([int(x) for x in f.read().split()])
    with open(ref_file or os.path.join(demo, f"layer_{layers[-1]}", "dma_stream_ref.txt")) as f:
        ref = [(int(x.replace("-", "0"), 2), int("".join("0" if c == "-" else "1" for c in x), 2))
               for x in f.read().split()]
    return streams, ref


async def axis_send(dut, words, gap_p, rng):
    """AXI-Stream master: a word is transferred at a rising edge with valid and ready high."""
    i = 0
    valid = 0
    while i < len(words):
        await FallingEdge(dut.clk_i)
        if not valid and rng.random() < gap_p:
            dut.enable_dma_i.value = 0
            await RisingEdge(dut.clk_i)
            continue
        dut.data_dma_i.value = words[i]
        dut.enable_dma_i.value = 1
        valid = 1  # valid stays high until the word is taken
        await ReadOnly()
        ready = int(dut.ready_dma_o.value)
        await RisingEdge(dut.clk_i)
        if ready:
            i += 1
            valid = 0
    await FallingEdge(dut.clk_i)
    dut.enable_dma_i.value = 0


async def axis_receive(dut, out):
    """AXI-Stream slave, always ready: collect the output words up to tlast."""
    while True:
        await RisingEdge(dut.clk_i)
        await ReadOnly()
        if int(dut.enable_dma_o.value) and int(dut.ready_dma_i.value):
            out.append(int(dut.data_dma_o.value))
            if int(dut.last_data_o.value):
                return


def snapshot(dut):
    """Values of the signals of the top level and its direct children."""
    values = {}

    def walk(handle, prefix, depth):
        for child in handle:
            name = prefix + child._name
            try:
                value = child.value
                if hasattr(value, "is_resolvable"):
                    values[name] = str(value)
                    continue
            except Exception:
                pass
            if depth > 0:
                try:
                    walk(child, name + ".", depth - 1)
                except Exception:
                    pass

    walk(dut, "", 1)
    return values


async def snapshot_monitor(dut, state, snapshots):
    """Record a snapshot at each entry of the main FSM into `state`."""
    last = None
    while True:
        await RisingEdge(dut.clk_i)
        current = int(dut.fsm_current_state.value)
        if current == state and last != state:
            snapshots.append(snapshot(dut))
        last = current


def _bits(value):
    """Bits of a vector or of an unpacked array (cocotb Array) as one string."""
    if isinstance(value, (list, tuple)) or not hasattr(value, "is_resolvable"):
        return "".join(str(v) for v in value)
    return str(value)


async def write_monitor(dut, current, digests):
    """Hash of all writes into the iact and psum buffers, per (run, transfer) in current[0]."""
    import hashlib

    while True:
        await RisingEdge(dut.clk_i)
        await ReadOnly()
        parts = []
        iact_en = _bits(dut.iact_buffer_en_w.value)
        if "1" in iact_en:
            parts.append(f"i{iact_en}:{dut.iact_buffer_data_w.value}")
        psum_en = _bits(dut.psum_buffer_en_w.value)
        if "1" in psum_en:
            parts.append(f"p{psum_en}:{dut.psum_buffer_addr.value}:{dut.psum_buffer_data_w.value}")
        if parts and current[0] and current[0][1] <= int(os.environ.get("OPENEYE_BOARD_WRITES_LIST", "-1")):
            # full list of the first transfers: (time, main state, psum state, kind, write)
            state = (int(dut.fsm_current_state.value), int(dut.psum_pipeline_inst.fsm_psum_current_state.value))
            for part in parts:
                digests.setdefault(("list",) + current[0] + (part[0],), []).append(
                    (cocotb.utils.get_sim_time("ns"), state, part))
        if parts:
            entry = digests.setdefault(current[0], [hashlib.sha1(), 0, 0])
            entry[0].update(";".join(parts).encode())
            entry[1] += "1" in iact_en
            entry[2] += "1" in psum_en


async def config_monitor(dut, current):
    """Log the state changes of the main FSM and of the PE config sender of OpenEye_Parallel."""
    par = dut.OpenEye_Parallel
    last = None
    while True:
        await RisingEdge(dut.clk_i)
        await ReadOnly()
        if not current[0] or current[0][1] > int(os.environ.get("OPENEYE_BOARD_CFG_LOG", "-1")):
            continue
        now = (int(dut.fsm_current_state.value), str(par.fsm_transmission_state.value))
        if now != last:
            dut._log.info("cfg run %d transfer %d: state %d, sender %s, stream %s, raw_wght_i %s raw_wght_i_reg %s "
                          "kernel_y %s channels %s", current[0][0], current[0][1], now[0], now[1],
                          par.data_stream_reg.value, par.raw_wght_i.value, par.raw_wght_i_reg.value,
                          par.kernel_size_y_i.value, par.iact_channels_per_pe_i_reg.value)
            last = now


def _deep_snapshot(handle, prefix="", depth=3, values=None):
    values = {} if values is None else values
    for child in handle:
        name = prefix + child._name
        try:
            value = child.value
            if hasattr(value, "is_resolvable") or isinstance(value, (list, tuple)):
                values[name] = _bits(value) if isinstance(value, (list, tuple)) else str(value)
                continue
        except Exception:
            pass
        if depth > 0:
            try:
                _deep_snapshot(child, name + ".", depth - 1, values)
            except Exception:
                pass
    return values


async def pe_snap_monitor(dut, current, snaps):
    """OPENEYE_BOARD_PE_SNAP: snapshots of PE (0,0) of cluster (0,0) in transfer 0 at the entry of GET_WGHT
    (main state 4) and at the first compute pulse."""
    pe = dut.OpenEye_Parallel.gen_x[0].gen_y[0].OpenEye_Cluster.pe_cluster.gen_X[0].gen_Y[0].pe
    last_state, last_compute = None, 0
    while True:
        await RisingEdge(dut.clk_i)
        await ReadOnly()
        if not current[0] or current[0][1] > 1:
            last_state = None
            continue
        run = current[0][0]
        state = int(dut.fsm_current_state.value)
        compute = int(dut.OpenEye_Parallel.compute_i.value)
        if current[0][1] == 0 and state == 4 and last_state != 4 and (run, "wght") not in snaps:
            snaps[(run, "wght")] = _deep_snapshot(pe)
        # layer 0 computes after its stream is sent, i.e. while transfer 1 is being sent
        if compute and not last_compute and (run, "compute") not in snaps:
            snaps[(run, "compute")] = _deep_snapshot(pe)
        last_state, last_compute = state, compute


async def pe_input_monitor(dut, current, events):
    """OPENEYE_BOARD_PE_INPUTS: inputs of PE (0,0) of cluster (0,0) up to its first compute pulse in layer 0:
    weight words, iact words and config words (handshake), per run."""
    pe = dut.OpenEye_Parallel.gen_x[0].gen_y[0].OpenEye_Cluster.pe_cluster.gen_X[0].gen_Y[0].pe
    done = set()
    while True:
        await RisingEdge(dut.clk_i)
        await ReadOnly()
        if not current[0] or current[0][1] > 1 or current[0][0] in done:
            continue
        run = current[0][0]
        log = events.setdefault(run, {"w": [], "i": [], "c": []})
        if str(pe.wght_enable_i.value) == "1" and str(pe.wght_ready_o.value) == "1":
            log["w"].append(str(pe.wght_data_i.value))
        if "1" in str(pe.iact_enable_i.value):
            log["i"].append(f"{pe.iact_enable_i.value}/{pe.iact_ready_o.value}:{pe.iact_data_i.value}")
        if str(pe.enable_stream_i.value) == "1":
            log["c"].append(str(pe.data_stream_i.value))
        if str(pe.compute_i.value) == "1":
            done.add(run)


async def run_blob(dut, transfers, runs, gap_p, rng, timeout_us):
    """Play the transfers of a blob like fpga/sw/oe_bench.c and compare every output byte with its mask."""
    failed = 0
    snap = os.environ.get("OPENEYE_BOARD_SNAP") == "1"
    snapshots = []  # per run: snapshot before every transfer
    current, digests = [None], {}
    if os.environ.get("OPENEYE_BOARD_WRITES") == "1":
        cocotb.start_soon(write_monitor(dut, current, digests))
    if os.environ.get("OPENEYE_BOARD_CFG_LOG"):
        cocotb.start_soon(config_monitor(dut, current))
    pe_events = {}
    if os.environ.get("OPENEYE_BOARD_PE_INPUTS") == "1":
        cocotb.start_soon(pe_input_monitor(dut, current, pe_events))
    pe_snaps = {}
    if os.environ.get("OPENEYE_BOARD_PE_SNAP") == "1":
        cocotb.start_soon(pe_snap_monitor(dut, current, pe_snaps))
    for run in range(runs):
        start = cocotb.utils.get_sim_time("ns")
        errors = 0
        snapshots.append([])
        for i, (layer, part, words, ref, mask) in enumerate(transfers):
            current[0] = (run, i)
            if snap:
                snapshots[-1].append(snapshot(dut))
            out = []
            receiver = cocotb.start_soon(axis_receive(dut, out)) if ref else None
            await axis_send(dut, words, gap_p, rng)
            if receiver is None:
                continue
            try:
                await with_timeout(receiver, timeout_us, "us")
            except SimTimeoutError:
                assert False, f"run {run} layer {layer} part {part} hangs: state {int(dut.fsm_current_state.value)}"
            got = b"".join(w.to_bytes(8, "little") for w in out)[:len(ref)]
            wrong = [k for k in range(len(ref)) if k >= len(got) or (got[k] ^ ref[k]) & mask[k]]
            if wrong:
                dut._log.info("run %d layer %d part %d: %d of %d bytes wrong (%d bytes received), first %s",
                              run, layer, part, len(wrong), len(ref), len(got),
                              ", ".join(f"{k}: {got[k] if k < len(got) else -1:02x}/{ref[k]:02x}" for k in wrong[:6]))
            errors += len(wrong)
        dut._log.info("run %d: %d errors, %d ns", run, errors, cocotb.utils.get_sim_time("ns") - start)
        failed += errors != 0
        for _ in range(100):
            await RisingEdge(dut.clk_i)
    if 0 in pe_events and 1 in pe_events:
        for kind, label in (("c", "config"), ("w", "weight"), ("i", "iact")):
            a, b = pe_events[0][kind], pe_events[1][kind]
            k = next((n for n, (x, y) in enumerate(zip(a, b)) if x != y), None)
            dut._log.info("PE (0,0) %s words before the first compute of layer 0: run 0 %d, run 1 %d, first difference %s",
                          label, len(a), len(b), k)
            if k is not None or len(a) != len(b):
                k = min(len(a), len(b)) if k is None else k
                for n in range(max(0, k - 2), min(k + 6, max(len(a), len(b)))):
                    dut._log.info("   %d: %s | %s", n, a[n] if n < len(a) else "-", b[n] if n < len(b) else "-")
    for moment in ("wght", "compute"):
        first, second = pe_snaps.get((0, moment)), pe_snaps.get((1, moment))
        if first and second:
            diff = [k for k in sorted(first) if first[k] != second.get(k)]
            dut._log.info("PE (0,0) at %s of layer 0: %d of %d signals differ between run 0 and 1",
                          moment, len(diff), len(first))
            for k in diff[:150]:
                a, b = first[k], second.get(k, "?")
                if len(a) > 64:  # memories: the first differing position
                    n = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), -1)
                    dut._log.info("   %s: %d bits, first difference at bit %d: %s -> %s", k, len(a), n,
                                  a[max(0, n - 8):n + 56], b[max(0, n - 8):n + 56])
                else:
                    dut._log.info("   %s: %s -> %s", k, a, b)
    if digests and runs > 1:
        for key in sorted(k for k in digests if k[0] == "list" and k[1] == 0):
            first, second = digests[key], digests.get(("list", 1) + key[2:], [])
            k = next((n for n, (a, b) in enumerate(zip(first, second)) if a[2] != b[2]), None)
            if k is None and len(first) == len(second):
                dut._log.info("transfer %d, %s writes: all %d equal", key[2], key[3], len(first))
                continue
            k = min(len(first), len(second)) if k is None else k
            dut._log.info("transfer %d, %s writes: %d / %d, first difference at write %d:", key[2], key[3],
                          len(first), len(second), k)
            for n in range(max(0, k - 1), min(k + 3, len(first), len(second))):
                dut._log.info("   %d run 0 t=%d state %s %s", n, first[n][0], first[n][1], first[n][2][:200])
                dut._log.info("   %d run 1 t=%d state %s %s", n, second[n][0], second[n][1], second[n][2][:200])
        # OPENEYE_BOARD_WRITES=1: the writes of a transfer must be the same in every inference
        for i, (layer, part, *_) in enumerate(transfers):
            a, b = digests.get((0, i)), digests.get((1, i))
            fa = (a[0].hexdigest()[:12], a[1], a[2]) if a else None
            fb = (b[0].hexdigest()[:12], b[1], b[2]) if b else None
            dut._log.info("writes of transfer %d (layer %d part %d): run 0 %s, run 1 %s%s",
                          i, layer, part, fa, fb, "" if fa == fb else "   DIFFERENT")
    if snap and runs > 1:
        # OPENEYE_BOARD_SNAP=1: signals that differ before the same transfer of run 0 and run 1
        for i, (first, second) in enumerate(zip(snapshots[0], snapshots[1])):
            diff = [k for k in sorted(first) if first[k] != second.get(k)]
            dut._log.info("before transfer %d (layer %d part %d): %d of %d signals differ between run 0 and 1",
                          i, transfers[i][0], transfers[i][1], len(diff), len(first))
            for k in diff[:80]:
                dut._log.info("   %s: %s -> %s", k, first[k][-48:], second.get(k, "?")[-48:])
    assert failed == 0, f"{failed} of {runs} inferences wrong"


@cocotb.test()
async def board_like(dut):
    if os.environ.get("OPENEYE_BOARD_BLOB"):
        # OPENEYE_BOARD_BLOB: the blob of the board bench app instead of the demo streams
        cocotb.start_soon(Clock(dut.clk_i, CLK_NS, unit="ns").start())
        dut.rst_ni.value = 0
        dut.enable_dma_i.value = 0
        dut.data_dma_i.value = 0
        dut.ready_dma_i.value = 1
        await Timer(10 * CLK_NS, unit="ns")
        dut.rst_ni.value = 1
        await Timer(10 * CLK_NS, unit="ns")
        await run_blob(dut, load_blob(os.environ["OPENEYE_BOARD_BLOB"]), int(os.environ.get("OPENEYE_BOARD_RUNS", "2")),
                       float(os.environ.get("OPENEYE_BOARD_GAP_P", "0")),
                       random.Random(int(os.environ.get("OPENEYE_BOARD_GAP_SEED", "1"))),
                       int(os.environ.get("OPENEYE_BOARD_TIMEOUT_US", "20000")))
        return
    layers = os.environ["OPENEYE_BOARD_LAYERS"].split(",")
    demo = os.environ.get("OPENEYE_BOARD_DEMO", os.path.join(os.path.dirname(os.path.abspath(__file__)), "demo"))
    runs = int(os.environ.get("OPENEYE_BOARD_RUNS", "2"))
    gap_p = float(os.environ.get("OPENEYE_BOARD_GAP_P", "0"))
    rng = random.Random(int(os.environ.get("OPENEYE_BOARD_GAP_SEED", "1")))
    layer_gap = int(os.environ.get("OPENEYE_BOARD_LAYER_GAP", "0"))
    timeout_us = int(os.environ.get("OPENEYE_BOARD_TIMEOUT_US", "20000"))
    snap_state = os.environ.get("OPENEYE_BOARD_SNAP_STATE")
    streams, ref = load_streams(demo, layers, os.environ.get("OPENEYE_BOARD_REF") or None)

    cocotb.start_soon(Clock(dut.clk_i, CLK_NS, unit="ns").start())
    dut.rst_ni.value = 0
    dut.enable_dma_i.value = 0
    dut.data_dma_i.value = 0
    dut.ready_dma_i.value = 1
    await Timer(10 * CLK_NS, unit="ns")
    dut.rst_ni.value = 1
    await Timer(10 * CLK_NS, unit="ns")

    failed = 0
    snapshots = []
    for run in range(runs):
        out = []
        receiver = cocotb.start_soon(axis_receive(dut, out))
        snapshots.append([])
        monitor = cocotb.start_soon(snapshot_monitor(dut, int(snap_state), snapshots[-1])) if snap_state else None
        start = cocotb.utils.get_sim_time("ns")
        for n, words in enumerate(streams):
            await axis_send(dut, words, gap_p, rng)
            dut._log.info("run %d: stream %d (%s, %d words) sent after %d ns",
                          run, n, layers[n], len(words), cocotb.utils.get_sim_time("ns") - start)
            if n < len(streams) - 1:
                for _ in range(layer_gap):
                    await RisingEdge(dut.clk_i)
        try:
            await with_timeout(receiver, timeout_us, "us")
        except SimTimeoutError:
            assert False, (f"run {run} hangs: state {int(dut.fsm_current_state.value)}, "
                           f"psum state {int(dut.psum_pipeline_inst.fsm_psum_current_state.value)}, "
                           f"fsm_cycle {int(dut.fsm_cycle.value)}")
        if monitor is not None:
            monitor.cancel()
        errors = sum(1 for a, (b, m) in zip(out, ref) if (a ^ b) & m) + abs(len(out) - len(ref))
        dut._log.info("run %d: %d words out, %d errors, %d ns",
                      run, len(out), errors, cocotb.utils.get_sim_time("ns") - start)
        shown = 0
        for k, (a, (b, m)) in enumerate(zip(out, ref)):
            if (a ^ b) & m and shown < 4:
                dut._log.info("  word %d: %016x, expected %016x", k, a, b)
                shown += 1
        failed += errors != 0
        for _ in range(100):
            await RisingEdge(dut.clk_i)

    if snap_state and runs > 1:
        for n, (first, second) in enumerate(zip(snapshots[0], snapshots[1])):
            diff = [k for k in sorted(first) if first[k] != second.get(k)]
            dut._log.info("entry %d into state %s: %d of %d signals differ between run 0 and 1",
                          n, snap_state, len(diff), len(first))
            for k in diff[:60]:
                dut._log.info("   %s: %s -> %s", k, first[k][-64:], second.get(k, "?")[-64:])
    assert failed == 0, f"{failed} of {runs} inferences wrong"
