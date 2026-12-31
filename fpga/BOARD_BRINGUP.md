# OpenEye on the boards: bring-up notes (state 2026-12-18)

Fact sheet of the board bring-up of OpenEye on three Zynq UltraScale+ boards, written so that a reader
(or an agent) finds commands, files, results and pitfalls quickly. Paths under `/home/lebold/work/` are
on the development workstation and not part of the repository; everything under `fpga/`, `hdl/` and
`test/` is in the repository.

**Milestone 1 (set 2026-12-22): scalability on ZCU104 and KV260, see section 10.**

## 1. Summary

| | ZCU104 | KV260 | TE0865 ("zu19") |
|---|---|---|---|
| Part | xczu7ev-ffvc1156-2-e | xck26-sfvc784-2LV-c (SOM SMK-K26-XCL2G, carrier SCK-KV-G) | xczu19eg-ffvc1760-1-e |
| MNIST, 1x1 cluster, 100 MHz | 10/10 correct, 1.64 ms | 10/10, 1.64 ms | 10/10, 1.634 ms (build `-avoid_regions`) |
| MNIST, high clock | 10/10 at 187.5 MHz, 892 us | 10/10 at 187.5 MHz, 892 us | 10/10 at 200 MHz, 838 us (avoid build, timing missed by 0.318 ns) |
| Timing at 5.0 ns (re-timed) | +0.424 ns | +0.052 ns | see section 6 |
| Power sensor | IRPS5401 PMBus, PS I2C1 0x43/0x44 | INA260, PS I2C1 0x40 | LTM4700 PMBus, PS I2C0 0x4E |
| Special | EEPROM byte overwritten (section 7) | identified as KV260, not KR260 | **defective configuration memory** (section 6) |

IP configuration on all boards (set in `create_project.tcl`): 1x1 cluster, `NUM_GLB_IACT/PSUM/WGHT`
1/4/3, `PARALLEL_MACS 1`, `PSUM_ROTATION 0`, `QUANT_AMOUNT 1024`, `SPARSITY_EN 0` (dense), DMA 64 bit.
OpenEye IP version **1.2 or later is required** (section 3).

## 2. Toolchain and file map

Tools (Vivado/Vitis **2025.2**; 2024.2 cannot build the embedded target):

- Vivado `/eda/Xilinx_new/Vivado/2025.2/2025.2/Vivado/bin/vivado`
- Vitis / xsdb `/eda/Xilinx_new/Vivado/2025.2/2025.2/Vitis/bin/{vitis,xsdb}`
- aarch64 GCC `/eda/Xilinx_new/Vivado/2025.2/2025.2/gnu/aarch64/lin/aarch64-none/bin/`

| What | Where | Notes |
|---|---|---|
| RTL | `hdl/` | `OpenEye_FPGA.v` is the top inside the IP |
| IP update | `fpga/ip/update_ip.py IP_DIR`, then `vivado -mode batch -source fpga/ip/package_ip.tcl -tclargs IP_DIR 1.4` | copies RTL, generates `dma_storage.v`, headers, passes all parameters to the IP GUI |
| IP repository | `/home/lebold/work/ip_repo/open_eye_mt_1.0` (version 1.4) | backup of old versions in `/home/lebold/work/ip_repo_backup` |
| Vivado project + build | `fpga/vivado/create_project.tcl` | options in the header of the script and in `fpga/vivado/README.md` |
| TE0865 PS configuration | `fpga/vivado/boards/te0865_ps.tcl` | ZCU104/KV260 use board presets |
| Vivado projects | `/home/lebold/work/openeye_<board>[_variant]` | table in section 5 |
| Build logs | `/home/lebold/work/build_logs/<name>.{log,out}` | |
| Stream headers | `fpga/sw/generate_dma_header.py` | section 4 |
| Bare-metal test app (repo copy) | `fpga/sw/openeye_test.c` | the working copy is in the Vitis workspace |
| Vitis workspace | `/home/lebold/work/vitis_openeye` | section 8 |
| Board run scripts | `/home/lebold/work/vitis_openeye/board/` | section 8 |
| Board-like simulation | `test/cocotb_fpga/OpenEye_FPGA_board_tb.py` | section 3 |
| Large test runs and results | `/storage_hdd/lebold/openeye/` (7.3 TB HDD, slower than `/home`) | simulation runs, build logs and board results for milestone 1 (section 10); not `/tmp` (root fs nearly full) |

## 3. RTL faults found on the boards (fixed in commit efeb469, IP 1.2)

All three passed the normal cocotb testbench, because it drives one word per cycle, ignores ready
inside a stream and waits for `ready_dma_o` between layers. A real AXI DMA honours `tready`, has
gaps in `tvalid` and sends the next layer back to back.

1. **`psum_cycle_count` not reset per layer** (`hdl/psum_pipeline.v`, state `PSUM_IDLE` in
   `GET_PARAMETERS`). Dense layers count it up without wrapping, so the following conv layer of the
   *next inference* shifted its bias packing: run 0 correct, run 1+ wrong. Found on the KV260 by
   diffing snapshots (`psum_buffer_addr` 0x0C3F vs 0x0BC4).
2. **`GET_BIAS` left the state without `enable_dma_i_reg`** (`hdl/OpenEye_FPGA.v`): with a DMA gap
   before the last bias word that word was taken as the first quantization word.
3. **DMA handshake**: the registered enable was checked against the current `ready_dma_o`, so a word
   was lost or doubled when ready changed at a layer boundary; the board hung in `GET_IACT`
   (ILA on the ZCU104: `fsm_cycle` 8382). Fix: `ready_dma_o` is now a wire,
   `enable_dma_i_reg <= enable_dma_i & ready_dma_o`, `ready_dma_r` internal, ready drops for the
   last quantization word (`last_quant_word`).

Workaround for old bitstreams (IP 1.1): pause about 2 ms between layers (`OE_LAYER_GAP_US=2000`
in the app).

**Board-like testbench** `test/cocotb_fpga/OpenEye_FPGA_board_tb.py` reproduces all three: AXI-Stream
driver with handshake, optional random `tvalid` gaps, layers back to back, several inferences without
reset. Needs streams from a run with `ISOLATED_LAYER_TRIALS=0`. Example (1x1 configuration):

```bash
cd test/cocotb_fpga
make run LAYER=MNIST MODULE=OpenEye_FPGA_board_tb COCOTB_TEST_MODULES=OpenEye_FPGA_board_tb \
  TESTCASE=board_like COCOTB_TESTCASE=board_like OPENEYE_BOARD_LAYERS=conv2d,conv2d_1,conv2d_2,dense \
  OPENEYE_BOARD_RUNS=3 OPENEYE_BOARD_GAP_P=0.2 <IP parameters, see section 4>
```

Env: `OPENEYE_BOARD_LAYERS` (required), `_DEMO`, `_RUNS` (2), `_GAP_P`, `_GAP_SEED`, `_LAYER_GAP`,
`_TIMEOUT_US` (20000), `_SNAP_STATE`. Results: original RTL fails from run 1; with all fixes 3 runs
back to back, also with 30 % gaps, pass (1.61 ms per inference in simulation).

## 4. Streams and C headers

The app sends precomputed DMA streams from C headers. They come from a simulation with the **same
parameters as the IP**:

```bash
# parameters of the board IP (1x1)
P="AVERAGE_POOLING=0 BRANCHES=1 BUFFER_WIDTH_IACT=10 BUFFER_WIDTH_PSUM=14 BUFFER_WIDTH_WGHT=12 \
CHANNEL_CYCLE_WIDTH=12 CLUSTER_COLUMNS=1 CLUSTER_ROWS=1 COMPUTE_CYCLE_WIDTH=12 CYCLE_WIDTH=32 \
DATA_PSUM_BITWIDTH=32 DEPTHWISE_ENABLED=0 DMA_BITWIDTH=64 FC_SIZE_WIDTH=20 IACT_RAM_CELLS=4 \
KERNEL_WIDTH=4 LIMIT_SIZE_IACT=18 LIMIT_SIZE_PSUM=12 LIMIT_SIZE_WGHT=12 MAX_POOLING=1 NUM_GLB_IACT=1 \
NUM_GLB_PSUM=4 NUM_GLB_WGHT=3 PAGU_LEVELS_IACT_READ=5 PAGU_LEVELS_IACT_WRITE=3 PAGU_LEVELS_PSUM=5 \
PARALLEL_MACS=1 PE_POS_WIDTH=8 PSUM_DELAY_STAGES=22 PSUM_ROTATION=0 QUANTIZED_OUTPUT_ENABLED=1 \
QUANT_AMOUNT=1024 SIZE_X_WIDTH=12 SIZE_Y_WIDTH=8 SPARSITY_EN=0 STRIDE_ENABLED=0 STRIDE_WIDTH=3 \
TILING_ENABLED=1 TRANS_IACT_WIDTH=24 TRANS_PSUM_WIDTH=24 TRANS_WGHT_WIDTH=24 TRANS_WORDS=4 USE_DSP=0 \
WGHT_CYCLE_WIDTH=16"
# Python only, no RTL simulation (about 8 s): writes demo/layer_<name>/ in the CURRENT directory
# (--out only takes plan.pkl, hw_layers.txt, hw_layer_entries.txt); same as `make gen_files`
cd test/cocotb_fpga
env $P LAYER=MNIST LOGGER_LEVEL=20 ONLY_FILES=1 PYTHONPATH=<repo>/src:$PWD python -m open_eye.execution_plan --out demo
python3 <repo>/fpga/sw/generate_dma_header.py -d demo -o <out> conv2d conv2d_1 conv2d_2 dense
# or with verification by the RTL simulation (writes the same files; in a copy of the repository,
# because the run regenerates headers in hdl/)
PYTHONPATH=<copy>/src make run LAYER=MNIST LOGGER_LEVEL=20 WAVES=0 ISOLATED_LAYER_TRIALS=0 $P
```

How the streams come about (`src/open_eye/execution_plan.py`, `precompute_model_artifacts`): Keras model
from `LAYER` (`data_create.py`; random weights and inputs with `USE_RANDOM_VALUES=1`,
`OPENEYE_LAYER_SEED` fixes the Keras/numpy seed) -> `build_layer_topology` (pooling merged into conv)
-> `build_layer_parameters` (`LayerParameters` per layer, tiling, host in/out) -> per layer the golden
result (`collect_results`, `make_ref` writes `dma_stream_ref.txt` and weight/iact/psum files) and the
stream (`test_utils_main.write_stream` -> `conv_mapper`/`dense_mapper`/... `make_stream`;
`generic_test_utils.create_stream_file` writes registers, iacts, weights, biases, quantization words
in this order). A following layer gets the quantized golden result as input, so the chain needs no
simulation. The streams do not depend on the simulation; only when an intermediate result goes
through the host (tiling) the testbench forwards the hardware output, which equals the reference if
the hardware is right. Checked 2026-12-18: Python-only and simulation streams of MNIST have the same
length per layer and identical register words (first 17 words of conv2d); the data differ because of
the random values.

- `ISOLATED_LAYER_TRIALS` only changes the simulation, not the stream files: with the default (1) the
  testbench resets the DUT and preloads the iacts before every layer (so `make run_isolated` can run
  the layers in parallel); with 0 the layers run back to back as on the board, which only the
  sequential run verifies (and `OpenEye_FPGA_board_tb.py` with the real DMA behaviour).
- Output: `dma_stream.h` (`n_layers`, `dma_input_stream_lengths`, `dma_input_stream`; MNIST: 4
  transfers, 123,792 bytes) and `dma_stream_out.h` (`dma_output_length`, `dma_output_reference`;
  MNIST: 80 bytes = 10 quantized results). Each transmission is one DMA transfer; only the last one
  is read back.
- Stored sets: `/home/lebold/work/vitis_openeye/streams/mnist/` (with the `demo/` directory it was
  made from) and `streams/conv_single/` (`Convolution_Single`).
- `src/open_eye/artifact.py` (`ArtifactBuilder.demo_transfers`) reads the same demo layout for the
  artifact runtime in `fpga/sw/runtime/`.

## 5. Vivado projects and clocks

```bash
vivado -mode batch -source fpga/vivado/create_project.tcl -tclargs <board> \
  -ip_repo /home/lebold/work/ip_repo -dir /home/lebold/work [-name N] [-pl_mhz 200] [-ila 0] \
  [-avoid_regions X1Y1,X1Y2 -ps_if_regions X1Y0,X2Y0 | -avoid_rects SLICE_..:SLICE_..,...] -build 1
```

| Project (`/home/lebold/work/`) | IP | Clock | Result |
|---|---|---|---|
| `openeye_zcu104` | 1.2 | 100 | 10/10 (bitstream written from routed dcp, **no XSA**) |
| `openeye_kv260` | 1.2 | 100 | 10/10 |
| `openeye_te0865` | 1.2 | 100 | with ILA, WNS +2.834, not tested on the board |
| `openeye_te0865_avoid` | 1.2 | 100 | `-avoid_regions`, 10/10 and 60,000 runs without error |
| `openeye_zcu104_200`, `openeye_kv260_200` | 1.2 | 187.5 | WNS +0.757 / +0.385, 10/10 |
| `openeye_te0865_avoid_200` | 1.2 | 200 | WNS -0.318 (TNS -36.4), still 10/10 |
| `openeye_te0865_200` | 1.2 | 200 | no avoidance, WNS +0.455, **fails on the board** (section 6) |
| `openeye_te0865_rects_200` | 1.2 | 200 | `-avoid_rects`, section 6 |
| `*_ip11`, `openeye_te0865_noila`, `openeye_te0865_protect` | 1.1 | 100 | old, IP without the handshake fix |

**PL clock:** `-pl_mhz` sets `PL0_REF_CTRL`. On ZCU104/KV260 the source is the IOPLL at 1500 MHz, so
200 MHz is not reachable and Vivado picks 187.5 MHz (divisor 8). The TE0865 uses the RPLL with
divisor 4 for a true 200 MHz. The Vitis platforms were made from the 100 MHz XSAs; the run script sets
the divisor afterwards with `OE_PL0_DIV0` (8 on ZCU104/KV260 -> `PL0_REF_CTRL 0x01010800`; 4 on the
TE0865 -> `0x01010402`).

### Timing-critical paths at 5 ns (from the 200 MHz builds)

| # | Path | zu19 avoid | KV260 | RTL place |
|---|---|---|---|---|
| 1 | S2MM `tready` -> `quant_stall` -> psum_buffer enables, `current_filter`, PSUM FSM (fanout 130 -> 74 -> 231) | -0.318 | +0.93 | `hdl/psum_pipeline.v:181` combinational `quant_stall` |
| 2 | `current_filter` -> 1024:1 mux over `quant_reg` -> `sum_s1` adder of the quantization unit | -0.161 | +0.289 | `hdl/OpenEye_FPGA.v:1101`, `:1610` (40,960-bit shift register) |
| 3 | `fsm_cycle` compare -> `dma_i_tready` -> MM2S skid buffer of the DMA | -0.120 | +1.07 | ready from counter compares, incl. `last_quant_word` |
| 4 | psum_buffer: cascade of 8 RAMB36 | +0.49 | +0.052 | `hdl/RAM_DP_RW_generic.v` (cascade height) |
| 5 | main FSM state -> load enable of `quant_reg` (fanout 41,449) | +0.446 | +0.070 | same as 2 |

Proposed RTL fixes (not done): register `quant_stall` (skid buffer at the output stream); move the
quantization factors into a BRAM read by `quant_index`; registered "last word" flags for
`ready_dma_o`; `cascade_height` attribute. Analysis scripts: `get_timing_paths` on the routed dcp
after `create_clock -period 5.0 -name clk_pl_0 [get_property SOURCE_PINS [get_clocks clk_pl_0]]`
(re-defining the clock; adding a second clock with `-add` gives bogus inter-clock paths).

## 6. TE0865 (zu19): defective configuration memory

**Finding (configuration readback, 2026-12-18):** after programming, about 11,300 unmasked
configuration bits read back wrong (mostly 0 -> 1), at the same positions for two different
bitstreams and stable between runs; 3710 of 97,691 frames, 1-4 wrong bits each. They form two narrow
horizontal stripes: about SLICE X23-39 **Y90-99** (clock region X1Y1) and **Y120-129** (X1Y2), in logic,
routing and BRAM columns. The KV260 reads back with 0 differences by the same method. Failing builds
had their DMA at X34-37 Y88-95 and X37-38 Y112-120. Which stripe breaks a given design depends on what
is placed or routed there; both contain wrong bits.

Tools: `/home/lebold/work/vitis_openeye/board/readback.tcl` (env `RB_CABLE RB_PART RB_BIT RB_OUT
[RB_NOPROG]`, also prints SYSMON), `rbcompare.py <bit> <msk> <readback.bin>` (compare with bitstream
and mask, needs a bitstream written with a `.msk`), `analyze.py` (frames, bit positions),
`cmpsets.py` (compare the wrong bits of several readbacks). Bitstreams and masks used are in
`board/readback/`.

**Avoidance:**

- `-avoid_regions X1Y1,X1Y2 -ps_if_regions X1Y0,X2Y0 -ila 0`: pblock over all other clock regions with
  `CONTAIN_ROUTING`, `PROHIBIT` on the sites of the regions, PS interface logic (interconnect,
  SmartConnect, DMA, reset) kept in X1Y0/X2Y0. HPM1 is left out (its PL pins are in X1Y1/X1Y2), so no
  `-firewall`. After routing the script lists nets with PIPs in the regions (4 nets / 21 PIPs remain,
  the reset net through INT_X20; harmless so far). Costs 3.5 % of the slices and about 0.77 ns at
  200 MHz (detour of the PS interface logic).
- `-avoid_rects SLICE_X22Y86:SLICE_X41Y103,SLICE_X22Y116:SLICE_X41Y133`: only the two stripes plus a
  margin: the slices of X1Y1/X1Y2 start at X22 and end at X40, so the stripes cover the whole width of
  the regions plus column X41; 4 rows above and below. All tiles between the corners (also BRAM, DSP,
  interconnect) are prohibited (402 sites per rectangle) and cut out of the pblock, same check after
  routing. 36 of the 120 rows of the two regions, about 1 % of the slices. Corners must be existing
  sites (there is no SLICE_X21 in these rows).
  Result: see the end of this section.
- `-avoid_margin <rows>`: extra free rows next to avoided regions; 10 made the HPM0 nets unroutable.

**Results:** build without avoidance at 200 MHz meets timing (+0.455 ns) but places 7,804 cells
(4 BRAMs) in X1Y1 and 233 in X1Y2; on the board the accelerator accepts all four input streams (MM2S
completes) but never completes the output transfer (S2MM timeout after 200 ms in run 0). Avoid build:
works at 100 and 200 MHz.

**Result of `openeye_te0865_rects_200` (2026-12-18): fails in routing.** Placement went through, but
after 1 h 27 min of routing many nets were still not completely routed (`Route 35-54`, e.g.
`psum_pipeline_inst/dma_o_tdata[*]`, the AXI downsizer `cmd_depth_reg[*]`); the build was stopped.
Likely cause: `CONTAIN_ROUTING` on a pblock with holes leaves too few routes around the two rects.
Not tried yet: without `CONTAIN_ROUTING` (placement kept out of the rects, but routing may still
cross the defective frames, so the post-route check would have to verify it). Until then the zu19 uses
`-avoid_regions X1Y1,X1Y2 -ps_if_regions X1Y0,X2Y0` (also in `dse/boards.local.yaml`).

**Second try `openeye_te0865_rects_psif_200`** (`-avoid_rects` plus `-ps_if_regions X1Y0,X2Y0`, now
allowed together): also not routable, 28 nets not completely routed after 22 min of routing, now at
the border of the PS interface pblock (`open_eye_mt_v1_0_cfg_reg_inst/slv_reg*`, DMA `m_axis_mm2s_tdata`).
Stopped.

### Working safely with the zu19 (it must not need another power cycle)

- **Never read PL addresses through the JTAG DAP** (`mrd` in xsdb on 0xA000_0000 etc.) while the PL may
  not answer: the DAP transaction then stays pending and only taking the module **really** off power
  clears it (a short power-off of the carrier was not enough; check with a readback: identical to
  the last bitstream means the PL kept its power).
- Before any action check the targets read-only (`connect; targets` in xsdb). If the DAP reports an
  error, touch nothing.
- Apps enable the FPD **AXI timeout blocks** for HPM0/HPM1 before the first PL access
  (`app_src/oe_safety.h`): FPD_SLCR 0xFD610000, ERR_ISR +0x6000, CMD_STORE_EN +0x6010, RESP_EN
  +0x6014, RESP_TYPE +0x6018 (1 = SLVERR), PRESCALE +0x6020 (bit 16 enable, value 9 -> about 13 ms).
  Order: clear RESP_EN bits -> CMD_STORE_EN -> RESP_TYPE -> PRESCALE -> clear ISR -> set RESP_EN.
  `psu_init` leaves RESP_EN at 0, i.e. without this a hung PL stalls the CPU for good.
- The MNIST app waits for the DMA at most `OE_DMA_TIMEOUT_MS` (200 ms) and then makes no further PL
  access; `oe_stage` (DDR) shows the progress: 1 started, 2 DMA configured, 3 running, 4 done, -1/-2
  MM2S/S2MM timeout, -3 DMA setup failed. The run script reads it, never the PL.
- A failing bitstream was tested this way on 2026-12-18 and the board stayed usable: `rst -system`
  and the avoid bitstream ran 10/10 right after.
- The zu19 has ECC DDR: the FSBL must run first (the run script does it).
- I2C0 devices other than the LTM4700: 0x0C, 0x53 (EEPROM), 0x5A, 0x5B, unidentified: do not write
  to them; the TCA9548 scan of `power_test.c` is off by default (`OE_MUX_SCAN 0`).

**Rule (user decision, 2026-12-18): only builds that pass the avoid check completely go onto the zu19**
(0 cells and 0 nets with PIPs in the avoided area, line `INFO: avoid_regions: ...` / `INFO: avoid_rects: ...`
in the build log). `create_project.tcl` checks timing first, so with negative slack the avoid error is
never printed: read the INFO line. `dse/openeye_dse/build.py` gives such builds the status
`avoid_failed`, the DSE does not run them on a board.

Background: none of the `-avoid_regions` builds so far was tight. `openeye_te0865_avoid` (100 MHz, used
for all zu19 tests up to 2026-12-18) routes 4 nets with 21 PIPs through X1Y1/X1Y2, `..._avoid_200`
6 nets / 26 PIPs, the 8 zu19 builds of the DSE campaign `mnist_smoke` 1-9 nets / 10-61 PIPs (no cells).
All of them ran 10/10 on the board, but they are no longer used. Until a tight variant exists, the zu19
gets no DSE runs.

Margin builds (2026-12-18, config 1x1, `/home/lebold/work/dse_runs/zu19_margin/`): A = `-avoid_regions
X1Y1,X1Y2 -ps_if_regions X1Y0,X2Y0 -avoid_margin 6`, B = the same with the whole column `X1Y1..X1Y10`.
All four (A/B at 100/200 MHz) fail in `route_design` before any avoid check: 825-1107 unrouted pins
(B 200 MHz: initial routing aborts on congestion). The unrouted nets are in the AXI interconnect of the
PS master port (`ps8_0_axi_periph/s00_couplers` downsizer and protocol converter), i.e. in the PS-IF
pblock that the margin makes 6 rows smaller.

Row builds (2026-12-19, same config): C = `-avoid_regions X1Y1,X1Y2 -ps_if_regions X0Y0,X1Y0,X2Y0,X3Y0
-avoid_margin 6` (PS-IF pblock over the whole bottom row). 100 MHz routes (WNS +2.09 ns, WHS +0.010 ns,
48,259 LUT); 200 MHz fails in `route_design` (12 node overlaps).

**Check against the defect stripes (user decision 2026-12-19):** placement and routing still keep out of
the whole regions X1Y1/X1Y2, but the post-route check (`-check_rects`, `fpga/vivado/avoid_check.tcl`)
only requires 0 cells and 0 PIPs in the stripes plus 4 rows, `SLICE_X22Y86:SLICE_X40Y103,
SLICE_X22Y116:SLICE_X40Y133` (INT columns 16-27; `INT_X28` already belongs to X2). Use in the rest of the
regions is only printed (`region_use`, "not checked"). Rechecked existing projects:

| Build | Stripes |
|---|---|
| C 100 MHz | 0 cells, 0 nets with PIPs: clean |
| `openeye_te0865_avoid` (100 MHz, all earlier board tests) | PS reset net `peripheral_aresetn`, 3 PIPs at INT_X20Y86/Y98/Y122: fails (Y98 is inside a stripe) |
| `openeye_te0865_avoid_200` | the same reset net, INT_X17Y93/Y117/Y129: fails |

`dse/boards.*.yaml` uses the C flags plus `-check_rects` for the te0865.

Board test of C 100 MHz (2026-12-19, DSE board worker, MNIST blob of config `993f3fbf65`, platform
`te0865_avoid`): 10/10 correct, 1.629 ms per inference, 5983 inferences in 10 s, no AXI timeouts.

## 7. Power measurement

App: `/home/lebold/work/vitis_openeye/app_src/power_test.c` (`app_power_<board>`). It scans PS I2C,
prints EEPROM strings (FRU), finds INA226/INA260 (TI ID 0x5449) and PMBus devices, and prints
voltage, current and power idle and while OpenEye runs the stream in a loop. It only reads, except
mux channel select and PMBus `PAGE`.

| Board | Device | Reading | Results |
|---|---|---|---|
| ZCU104 | IRPS5401 PMBus at I2C1 0x43 / 0x44, pages 0-4 | per rail | rails sum about 3.8 W, no visible load change |
| KV260 | INA260 at I2C1 0x40 (5 V SOM input) | V, I, P registers | 3.57 W idle, 3.66 W busy (Convolution_Single) |
| zu19 | LTM4700 at PS I2C0 (MIO30-31) 0x4E, pages 0/1 = VCCINT 0.85 V | READ_VIN/IIN/VOUT/IOUT/TEMPERATURE_1 (0x8D) | idle page 0 about 3.36 A / 2.86 W, page 1 about 0.3 A, total 3.1-3.2 W; input 11.9 V, 0.30 A; 47-48 degC; no measurable change while busy |

- LTM4700 telemetry updates only every 17-94 ms (mean 72.5 ms, `telemetry_rate()` polls READ_IOUT for
  2 s), not every millisecond. The TE0865 has no INA-type monitor; a faster meter may be on the
  carrier (its I2C bus on MIO24-25 is not enabled in the PS configuration; carrier not identified).
- An inference takes 0.84-1.6 ms, far below the sensor update rates: energy per inference has to come
  from long loops (e.g. 60,000 runs in 98.17 s on the zu19) and the power difference idle/busy.
- KV260 vs KR260: carrier EEPROM at 0x51 reads `SCK-KV-G`, SOM `SMK-K26-XCL2G` (4 GB) -> KV260.

**ZCU104 EEPROM incident:** on 2026-12-18 an I2C read with a two-byte address to the 24C08 board
EEPROM (behind mux 0x74 ch0, 0x54-0x57) overwrote the first byte of the board serial number with 0x00.
Rest intact, board works. Read unknown EEPROMs with current-address reads only. Scanning mux channel 2
of the ZCU104 hangs the polled I2C driver.

## 8. Vitis workspace and board runs

Workspace `/home/lebold/work/vitis_openeye` (Vitis 2025.2, Python API, standalone on
`psu_cortexa53_0`):

| Script | Call | Creates |
|---|---|---|
| `create_workspace.py` | `vitis -s create_workspace.py <board>...` | `plat_<board>` from `/home/lebold/work/openeye_<board>/open_eye_bd_wrapper.xsa` and `app_<board>` |
| `create_mnist_app.py` | `vitis -s create_mnist_app.py <board>...` | `app_mnist_<board>`; links `app_src/*` and `streams/mnist/dma_stream*.h` |
| `create_power_app.py` | `[STREAMS=mnist] vitis -s create_power_app.py <board>...` | `app_power_<board>` |
| `build_app.py` | `APP=app_mnist vitis -s build_app.py <board>...` | rebuilds `<APP>_<board>` |

- Sources are shared in `app_src/` and symlinked into every app (`openeye_test.c`, `power_test.c`,
  `oe_safety.h`, `platform.*`). Boards: `zcu104`, `kv260`, `te0865` (platform with HPM1),
  `te0865_avoid` (platform of the avoid build, no HPM1). All builds of a board share the address map,
  so one platform serves the 100/200 MHz and the avoid/rects bitstreams.
- `openeye_test.c`: 10 inferences, compares with `dma_output_reference`, prints `run time N us`, AXI
  timeouts at the end; options `OE_LAYER_GAP_US`, `OE_DMA_TIMEOUT_MS`. Results also in DDR variables
  `oe_runs_done`, `oe_total_errors`, `oe_stage` for runs without UART.

Run on a board (programs FSBL, bitstream, PS-PL isolation removal, optional PL clock divisor, ELF;
reads the result variables from DDR; captures the UARTs):

```bash
cd /home/lebold/work/vitis_openeye
[OE_BIT=<bitstream>] [OE_PL0_DIV0=4|8] [OE_WAIT=ms] APP=app_mnist board/oe_run.sh <zcu104|kv260|te0865|te0865_avoid>
```

- `board/oe_run.sh` holds the JTAG cable serial and UART per board (all three boards are on one hw_server;
  UARTs: ZCU104 `/dev/ttyUSB1`, KV260 `/dev/ttyUSB4`, zu19 `/dev/ttyUSB5`); `board/oe_board.tcl` is the
  xsdb sequence. Boot without boot-mode switches: `mwr 0xff5e0200 0x0100; rst -system`.
- UART logs: `board/logs/uart_<board>_<tty>.txt`.
- `fpga/sw/runtime/` (artifact runtime, `hal_xaxidma.c`, `main_baremetal.c`) is the repository's
  runtime; the board tests above used the simpler `openeye_test.c`.

### Bench app for whole nets (`app_bench_<board>`, 2026-12-24)

For nets whose streams do not fit into a C header (full-size VGG-16: hundreds of MB, hundreds of
transfers, results to the host between layers):

1. `PYTHONPATH=src:fpga/sw python fpga/sw/make_stream_blob.py -d <demo dir with plan.pkl> -o net.bin`
   writes one blob (`fpga/sw/oe_blob.h`): every transmission of every layer is one transfer; those
   with results for the host (quantized output: intermediate layers to the host, last layer) carry
   their reference and a byte mask. Optional `lz4 -9 net.bin net.bin.lz4`.
2. `vitis -s create_bench_app.py zcu104 kv260` builds `app_bench_<board>` from `fpga/sw/oe_bench.c`
   (symlinked into `app_src/` with `oe_blob.h`, `oe_lz4.h`; shared `oe_power.h`, `oe_safety.h`).
3. `OE_BLOB=net.bin OE_BLOB_ADDR=0x10000000 OE_POLL=1 APP=app_bench board/oe_run.sh <board>`
   (compressed: `OE_BLOB=net.bin.lz4 OE_BLOB_ADDR=0x50000000`). xsdb writes the file to DDR after the
   ELF and polls `oe_stage` in DDR (never PL addresses) until it is 4 or negative.

The app unpacks an lz4 frame at 0x50000000 to 0x10000000, plays all transfers 5 times (`OE_RUNS`),
receives the results of each transfer into its own place of the receive area (0x04000000) and compares
them with the reference after the inference (outside the timing). TX transfers are split into pieces
of the DMA length register (1 MB with `c_sg_length_width 20`; the accelerator ignores tlast on its
input). It prints `RUNTIME min avg max`, the time per layer (`LAYER l transfers bytes us`: from the
end of the previous layer's last transfer to the end of this layer's last one) and, on the KV260,
`POWER` and `ENERGY` (see below). The host-side conversion of results into the next layer's stream is
not done on the board: the blob holds that stream, built from the reference (identical when the
results are correct, which the app checks).

- JTAG writes DDR at 0.2-0.35 MB/s (KV260, 15 or 30 MHz JTAG clock); the streams compress about 10x
  with lz4.
- Power (`oe_power.h`, also in `openeye_test.c`): KV260 only (INA260 at PS I2C1 0x40 found by its
  IDs, only register reads). Idle 3 s, the net in a loop for 10 s (at least 3 inferences) with the
  power register sampled every 1 ms during the DMA waits, idle 3 s again. `ENERGY total` = busy power
  x time per inference (whole SoM, 5 V input), `dynamic` = (busy - mean idle) x time per inference.

## 9. Open points

- RTL timing fixes from section 5 (would give 200 MHz with margin on all three boards).
- True 200 MHz on ZCU104/KV260 needs another clock source (other PS PLL or an MMCM in the PL).
- XSA of `openeye_zcu104` is missing (only needed for a new platform).
- `openeye_te0865` (with ILA) not tested on the board.
- Energy per inference on the KV260 with MNIST (INA260) not measured yet.
- `-pl_mhz` and `-avoid_rects` in `create_project.tcl` are not committed yet.

## 10. Milestone 1: scalability on ZCU104 and KV260 (set 2026-12-22)

All results in one place: `/storage_hdd/lebold/openeye/RESULTS/` (`README.md`, `TABLES.md`, `board_runs.csv`,
`builds.csv`, `simulations.csv`; regenerate with `collect_results.py` there). Caveat (2026-12-27): the VGG-16
and MobileNet blobs used the default quantization shift, so the activations are almost all zero after a few
layers; dense times hold, sparse times are too optimistic (zero activations are skipped). Sparse was
re-measured on 2026-12-28/29 with blobs generated with `OPENEYE_CALIBRATE_QUANT=1` (same bitstreams, all 192
runs bit-exact, 10-15 % slower than before); `TABLES.md` compares dense, sparse calibrated and sparse old. Doing
so found a fault of the sparse weight stream (trailing zero words dropped while the hardware reads them, so the
first layer took the last layer's weights from the second inference on), fixed in `wght_stream_mapper.py`.

Goal: show how OpenEye scales with the number of clusters, on the boards, dense and sparse, with
inference time and energy consumption at 200 MHz.

### Configurations

Cluster sizes are columns x rows (`CLUSTER_COLUMNS` x `CLUSTER_ROWS`), as in CLAUDE.md.

| Board | Cluster sizes | Modes |
|---|---|---|
| KV260 | 1x1, 1x2, 2x1, 2x2 (up to 4 clusters) | dense (`SPARSITY_EN=0`) and sparse (`SPARSITY_EN=1`) each |
| ZCU104 | the KV260 sizes, plus the twice as large ones with 4 rows: 1x4 and 2x4 (up to 8 clusters) | dense and sparse each |

That gives 4 x 2 = 8 bitstreams on the KV260 and 6 x 2 = 12 on the ZCU104. 4 columns are not
implemented and not part of the milestone.

### Network: VGG-16 in full size

Measured net: VGG-16 (configuration D) with 224x224 input, all 64...512 filters, dense 4096/4096/1000.
About 15.5 GMAC and 138 M weights per inference, so every inference streams about 140 MB of weights
over the DMA. Pure Python mapping (`LAYER=VGG-16 VGG_INPUT_SIZE=224 VGG_ALPHA=1 SIZE_X_WIDTH=15`,
buffers 17/19/19 bit, 2026-12-22) works:

| Clusters | Splits | Through the host |
|---|---|---|
| 1x1 | dense 37 parts, dense_1 6, dense_2 2 | results of conv2d and conv2d_1 (224x224x64 do not fit the psum buffer) |
| 2x2 | dense 9 parts, dense_1 2 | nothing |

To do before the boards:

- `SIZE_X_WIDTH=15`: the first dense layer has 25088 inputs.
- Input channels (decided 2026-12-22): 4, the 4th channel is all zeros (RGB + 0; later room for e.g.
  lidar data). No special case for 3 channels. Real ImageNet weights (`tf.keras.applications.VGG16`)
  get zero weights for the 4th channel and need the quantization with the 25-bit factors and no zero
  points.
- Simulation (decided 2026-12-22): the full-size net is tested with Verilator, all layers in parallel
  (isolated runs, `make run_isolated SIM=verilator`); the whole net in one Icarus run is not feasible. Small versions pass
  (`pytest test/cocotb_fpga/test_vgg16.py`, input 32, alpha 0.0625/0.125, 1x1 and 2x2).
- Full-size result (2026-12-22, Verilator 5.052, 2x2, 4 input channels with the 4th zero, 70 % zero
  weights, `OPENEYE_SEED=1 OPENEYE_LAYER_SEED=1`, `SIZE_X_WIDTH=15`, `OUTPUT_SIZE=1000`): all 16 layers
  pass isolated, dense and sparse (all checks; PE operand check only dense). Wall time 6.3 h dense,
  3.7 h sparse (16 processes in parallel). Simulated time per layer at 100 MHz (10 ns clock), DMA
  transfers included (testbench sends one 64-bit word per cycle):

  | Layer | dense ms | sparse ms | | Layer | dense ms | sparse ms |
  |---|---|---|---|---|---|---|
  | conv2d | 75 | 57 | | conv2d_8 | 924 | 650 |
  | conv2d_1 | 827 | 590 | | conv2d_9 | 924 | 641 |
  | conv2d_2 | 410 | 286 | | conv2d_10 | 243 | 178 |
  | conv2d_3 | 808 | 565 | | conv2d_11 | 243 | 178 |
  | conv2d_4 | 461 | 319 | | conv2d_12 | 243 | 178 |
  | conv2d_5 | 915 | 637 | | dense | 352 | 432 |
  | conv2d_6 | 915 | 626 | | dense_1 | 57 | 70 |
  | conv2d_7 | 462 | 322 | | dense_2 | 14 | 18 |
  | **sum** | **7871** | **5748** | | | | |

  Sparse is 1.42x faster on the convs, but slower on the dense layers (open point). The chained run
  of the whole net would take about 40 h; instead `make run_segments SEGMENT_LENGTH=2` checks every
  hand-over in overlapping pairs of layers in parallel (same verdict as the chain on the small VGG and
  on a negative control, see CLAUDE.md); full-size pairs started 2026-12-24.
- Board app: results that go through the host (1x1) need the ARM to build the next iact stream from
  the received data; the bench app only replays fixed streams so far.
- Sparse (decided 2026-12-22): weights with 70 % zeros (pruned), for the sparse and the dense build
  alike, so both compute the same net. Dense ImageNet weights have hardly any zeros and the random test
  weights none, so the zeros have to be made on purpose.
- Expected time: 1x1 has 12 MACs, so at least about 6.5 s per inference at 200 MHz; 2x4 about
  0.8 s. Energy per inference then comes directly from the power readings.

### Results to deliver per board, cluster size and mode

- Inference time at 200 MHz: min/avg/max per inference over the correctness runs and a long loop;
  correctness against the reference (all runs correct).
- Energy consumption, broken down:
  - power idle (bitstream loaded, OpenEye idle) and busy (inference loop), per rail where the sensor
    allows it (ZCU104 IRPS5401: per rail and page; KV260 INA260: SOM input only);
  - dynamic power (busy - idle), energy per inference (total and dynamic);
  - resources (LUT, FF, BRAM, URAM, DSP) and timing (WNS) of each build, so that energy and time can be
    set against the hardware cost.
- Collected with the DSE framework (`dse/`, campaign YAML -> SQLite/CSV), one campaign for this
  milestone.

### First board results: small VGG-16 on the ZCU104 (2026-12-24)

Small version of the net (`VGG_INPUT_SIZE=32 VGG_ALPHA=0.125`, 4th input channel zero, 70 % zero
weights, `QUANTIZE_OUTPUT=1`, `OPENEYE_BIAS_STEP=1`, `QUANT_AMOUNT=64`), IP 1.4, every build
simulated first in the same configuration (Verilator, isolated and chained). All runs 10/10
correct, no AXI timeout. Details, logs and streams: `/storage_hdd/lebold/openeye/RESULTS.md`.

| Clusters | Buffers (iact/psum/wght) | Mode | BRAM tiles | 100 MHz | 187.5 MHz |
|---|---|---|---|---|---|
| 2x1 | 12/14/16 | dense | 263 (84 %) | 10.45 ms | 5.84 ms |
| 2x1 | 12/14/16 | sparse | 305 (98 %) | 8.99 ms | 5.32 ms |
| 2x2 | 12/13/15 | dense | 265 (85 %) | 6.82 ms | 3.92 ms |
| 2x2 | 12/13/15 | sparse | 307 (98 %) | 6.11 ms | 3.70 ms |

Scaling series with the same buffers 12/13/15 for all sizes (time per inference, board; all 10/10):

| Clusters (cols x rows) | dense 100 MHz | dense 187.5 MHz | sparse 100 MHz | sparse 187.5 MHz | BRAM dense / sparse |
|---|---|---|---|---|---|
| 1x1 | 20.22 ms | 11.31 ms | 13.03 ms | 7.48 ms | 114 / 124 |
| 1x2 | 10.73 ms | 6.01 ms | 9.31 ms | 5.52 ms | 164 / 185 |
| 2x1 | 10.48 ms | 5.87 ms | 9.05 ms | 5.36 ms | 164 / 185 |
| 2x2 | 6.82 ms | 3.92 ms | 6.11 ms | 3.70 ms | 265 / 307 |
| 1x4 | 6.78 ms | 3.90 ms | 6.08 ms | 3.67 ms | 265 / 307 |

1 -> 4 clusters is 2.97x faster dense and 2.13x sparse; the DMA transfer of the streams (1.7-3.3 MB
per inference, 8 bytes per cycle) does not shrink with the array. The board is 3-8 % slower than the
simulation. All builds meet timing at 100 and 187.5 MHz (WNS +0.35 to +0.97 ns at 187.5 MHz).

KV260 series (same net and settings, IP 1.4; buffers iact/psum/wght chosen to fit the 144 RAMB36;
all 16 runs 10/10 correct, no AXI timeout; every build simulated first, Verilator, isolated and
chained, all pass):

| Clusters (cols x rows) | Buffers | dense 100 MHz | dense 187.5 MHz | sparse 100 MHz | sparse 187.5 MHz | LUT dense / sparse | BRAM tiles dense / sparse | WNS 187.5 dense / sparse |
|---|---|---|---|---|---|---|---|---|
| 1x1 | 12/13/15 | 20.27 ms | 11.28 ms | 13.08 ms | 7.45 ms | 20,480 / 23,519 | 114 / 124 | +0.407 / +0.329 |
| 1x2 | 11/12/14 | 10.82 ms | 6.04 ms | 9.42 ms | 5.54 ms | 30,232 / 35,853 | 54.5 / 65 | +0.672 / +0.462 |
| 2x1 | 11/12/14 | 10.57 ms | 5.89 ms | 9.17 ms | 5.38 ms | 28,950 / 34,747 | 54.5 / 65 | +0.431 / +0.432 |
| 2x2 | 11/11/13 | 6.94 ms | 3.98 ms | 6.27 ms | 3.73 ms | 46,560 / 58,495 | 54.5 / 65 | +0.385 / +0.299 |

The KV260 times are within 1-2 % of the ZCU104 ones for the same cluster count (same PS, same PL
clock); the smaller buffers cost no measurable time on this net.

- Block RAM is the limit: about 120 RAMB36 per cluster with 12/14/16 (weights 48, psums 2 x 29, iact
  constructor 15); synthesis uses no URAM for the buffers (4 URAM in all builds). 2x2 with 12/14/16
  needs 458 RAMB36 (312 available).
- With smaller buffers the last dense layer (512 x 1000) is split into tiles to the host. The board
  app now reads back every tile: `generate_dma_header.py --plan demo/plan.pkl` writes
  `DMA_OUTPUT_PARTS`, the length of each part and a byte mask (undefined bytes), `openeye_test.c`
  receives one output per tile. Needs a quantized last layer.
- The sparse weight stream is larger than the dense one despite 70 % zeros (2x1: 3.17 vs 1.67 MB).
- Streams for the board come from the Python-only plan (`make gen_files`); with fixed seeds they are
  byte-identical to the streams of the simulation (checked with md5 for 2x1 and 2x2).

### PARALLEL_MACS=2 on the KV260 (2026-12-24)

Small VGG-16 as above, IP 1.5, bench app (`oe_bench.c`, 5 checked runs, then a power loop with the
INA260). Sparse with `PARALLEL_MACS=2` works since the encoder fix of 2026-12-24 (rows end on a word
boundary, `doc/sparse_weight_encoding.md`); all builds simulated first (Verilator, isolated and
chained), all runs 5/5 correct. Energy = busy power x time per inference; dynamic = (busy - idle) x time.

| Clusters | Buffers | Mode | 100 MHz | 187.5 MHz | Energy/inf 187.5 MHz total / dynamic | BRAM tiles |
|---|---|---|---|---|---|---|
| 1x1 | 12/13/15 | dense | 10.73 ms | (6.01 ms) | 22.6 / 0.38 mJ | |
| 1x1 | 12/13/**14** | sparse | 9.28 ms | 5.34 ms | 21.1 / 0.77 mJ | 130 |
| 1x2 | 11/12/14 | dense | 6.95 ms | (4.01 ms) | 15.5 / 0.51 mJ | |
| 1x2 | 11/12/14 | sparse | 6.24 ms | 3.65 ms | 15.0 / 0.73 mJ | |
| 2x1 | 11/12/14 | dense | (6.83 ms) | 3.83 ms | 15.5 / 0.48 mJ | |
| 2x1 | 11/12/14 | sparse | 6.06 ms | 3.54 ms | 14.6 / 0.70 mJ | |
| 2x2 | 11/11/13 | dense | 4.37 ms | 2.51 ms | 10.8 / 0.47 mJ | |
| 2x2 | 11/11/13 | sparse | (4.68 ms) | 2.72 ms | 12.0 / 0.69 mJ | 121 |

Values in brackets: the UART line of that run was garbled, time taken from the energy line. Logs:
`/storage_hdd/lebold/openeye/bench/kv260_*`.

- 1x1 sparse with PM=2 and wght buffer 15 needs 154 RAMB36 (144 available). With two weights per word the
  word of the wght buffer is twice as wide, so one address bit less holds the same weights:
  `BUFFER_WIDTH_WGHT=14` fits (130 tiles), no RTL change, same results.
- The weight SPad of the PEs has `WGHT_DATA_WORDS = 192 / PARALLEL_MACS` words (`PE_cluster.v`, since
  2026-12-24; before always 192, of which the mapper used only 192 / `PARALLEL_MACS`). With PM=2 that is 128
  instead of 256 LUTRAM entries per PE (of twice the width). The board results above are from builds before
  this change; it was checked in simulation (all eight PM2 configurations above, chained and isolated).

### Full-size VGG-16 on the boards (2026-12-24)

VGG-16 224x224, alpha 1, 1000 classes, 4th input channel zero, 70 % zero weights, `QUANTIZE_OUTPUT=1`,
buffers 12/13/15, `SIZE_X_WIDTH=15`, `URAM_BUFFERS=3` (IP 1.5). fc1 (25088 inputs) is split along the
inputs (Split-K, CLAUDE.md "Tiling"); all conv results go through the host. One inference is 1157
transfers on 2x2 (970 on 2x4), 384 MB (dense) / 514 MB (sparse) in, 8.8 MB back; the blob is lz4
compressed (84-126 MB) for the JTAG download and unpacked by the app. The host-side conversion between
layers is not timed: the blob holds the input streams of every layer, computed by the Python model, and
the app compares every received output with the reference. All builds meet timing; all runs 5/5 correct.

| Board | Clusters | Mode | 100 MHz | 187.5 MHz | Energy/inf 187.5 MHz total / dynamic |
|---|---|---|---|---|---|
| ZCU104 | 2x2 | dense | 8.48 s | 4.58 s | (no sensor) |
| ZCU104 | 2x2 | sparse | 5.17 s | 2.83 s | |
| ZCU104 | 2x4 | dense | 4.80 s | 2.61 s | |
| ZCU104 | 2x4 | sparse | 3.23 s | 1.80 s | |
| KV260 | 2x2 | dense | 8.49 s | 4.58 s | 18.2 / 0.36 J |
| KV260 | 2x2 | sparse | 5.18 s | 2.83 s | 11.6 / 0.24 J |

- The full net has not been simulated with these board settings (too long); the board runs check every
  output against the reference. The pairs of the full net with 17/19/19 run in simulation (Verilator,
  `run_segments`).
- Both boards share one `hw_server`: two board runs at the same time made the KV260 reset fail and gave an
  S2MM timeout on the ZCU104. Run the boards one after the other.

### KV260 campaign: all cluster sizes, PM1/PM2, dense/sparse (IP 1.6, 2026-12-25)

One build per configuration with the settings of the full net (buffers 12/13/15, `SIZE_X_WIDTH=15`,
`URAM_BUFFERS=3`, `QUANT_AMOUNT=64`), IP 1.6 (`WGHT_DATA_WORDS = 192 / PARALLEL_MACS`), 100 and 187.5 MHz:
32 builds, all meet timing. Every configuration simulated first with the small net (Verilator, chained
and isolated, 32/32 pass). Bench app on the KV260, one board run after the other: 5 checked inferences,
then idle power (3 s) and a loop of at least 10 s with the INA260 (whole board, 12 V input). Time, power
and energy are read from the DDR of the app (`VALUES` line of `oe_board.tcl`). Energy per inference:
total = P busy x time, dynamic = (P busy - P idle) x time. Scripts and logs:
`/storage_hdd/lebold/openeye/bench/m1/`, tables: `m1_report.py`.

Resources (187.5 MHz builds):

| Clusters | PM | Mode | LUT | BRAM | URAM | WNS 187.5 |
|---|---|---|---|---|---|---|
| 1x1 | 1 | dense | 20716 | 63 | 16 | 0.415 |
| 1x1 | 1 | sparse | 24173 | 63 | 16 | 0.415 |
| 1x1 | 2 | dense | 24526 | 63 | 16 | 0.319 |
| 1x1 | 2 | sparse | 28160 | 63 | 16 | 0.375 |
| 1x2 | 1 | dense | 30520 | 63 | 20 | 0.402 |
| 1x2 | 1 | sparse | 36362 | 63 | 20 | 0.358 |
| 1x2 | 2 | dense | 37076 | 63 | 28 | 0.399 |
| 1x2 | 2 | sparse | 44005 | 63 | 28 | 0.358 |
| 2x1 | 1 | dense | 29610 | 63 | 20 | 0.503 |
| 2x1 | 1 | sparse | 35161 | 63 | 20 | 0.408 |
| 2x1 | 2 | dense | 35991 | 63 | 28 | 0.419 |
| 2x1 | 2 | sparse | 43236 | 63 | 28 | 0.226 |
| 2x2 | 1 | dense | 47402 | 63 | 36 | 0.363 |
| 2x2 | 1 | sparse | 58973 | 63 | 36 | 0.226 |
| 2x2 | 2 | dense | 61071 | 63 | 44 | 0.269 |
| 2x2 | 2 | sparse | 75240 | 63 | 52 | 0.055 |

With IP 1.6 the PE weight SPads (PM2: 128 words) are LUTRAM; with 192 / 256 words (IP 1.5) Vivado put them
into RAMB18. 2x2 PM2 sparse, same settings: IP 1.5 87 BRAM tiles, 74,673 LUT (4,137 as memory); IP 1.6
63 tiles, 75,240 LUT (6,393 as memory). The change frees 24 BRAM tiles for about 570 LUTs.

### small VGG-16 (32x32, alpha 0.125)

| Clusters | PM | Mode | MHz | correct | time/inf | P idle | P busy | E/inf total | E/inf dynamic |
|---|---|---|---|---|---|---|---|---|---|
| 1x1 | 1 | dense | 100 | 5/0err | 20.11 ms | 3600 mW | 3599 mW | 72.38 mJ | -0.02 mJ |
| 1x1 | 1 | dense | 187.5 | 5/0err | 11.12 ms | 3664 mW | 3710 mW | 41.26 mJ | 0.51 mJ |
| 1x1 | 1 | sparse | 100 | 5/0err | 12.92 ms | 3606 mW | 3630 mW | 46.90 mJ | 0.31 mJ |
| 1x1 | 1 | sparse | 187.5 | 5/0err | 7.29 ms | 3680 mW | 3765 mW | 27.43 mJ | 0.62 mJ |
| 1x1 | 2 | dense | 100 | 5/0err | 10.73 ms | 3604 mW | 3606 mW | 38.69 mJ | 0.02 mJ |
| 1x1 | 2 | dense | 187.5 | 5/0err | 5.93 ms | 3679 mW | 3730 mW | 22.12 mJ | 0.30 mJ |
| 1x1 | 2 | sparse | 100 | 5/0err | 9.23 ms | 3610 mW | 3667 mW | 33.85 mJ | 0.53 mJ |
| 1x1 | 2 | sparse | 187.5 | 5/0err | 5.32 ms | 3693 mW | 3828 mW | 20.35 mJ | 0.72 mJ |
| 1x2 | 1 | dense | 100 | 5/0err | 10.67 ms | 3620 mW | 3635 mW | 38.79 mJ | 0.16 mJ |
| 1x2 | 1 | dense | 187.5 | 5/0err | 5.92 ms | 3709 mW | 3778 mW | 22.35 mJ | 0.41 mJ |
| 1x2 | 1 | sparse | 100 | 5/0err | 9.21 ms | 3638 mW | 3701 mW | 34.09 mJ | 0.58 mJ |
| 1x2 | 1 | sparse | 187.5 | 5/0err | 5.33 ms | 3737 mW | 3892 mW | 20.76 mJ | 0.83 mJ |
| 1x2 | 2 | dense | 100 | 5/0err | 6.93 ms | 3641 mW | 3683 mW | 25.52 mJ | 0.29 mJ |
| 1x2 | 2 | dense | 187.5 | 5/0err | 3.92 ms | 3747 mW | 3869 mW | 15.15 mJ | 0.48 mJ |
| 1x2 | 2 | sparse | 100 | 5/0err | 6.22 ms | 3654 mW | 3741 mW | 23.28 mJ | 0.54 mJ |
| 1x2 | 2 | sparse | 187.5 | 5/0err | 3.64 ms | 3784 mW | 3965 mW | 14.43 mJ | 0.66 mJ |
| 2x1 | 1 | dense | 100 | 5/0err | 10.43 ms | 3614 mW | 3628 mW | 37.85 mJ | 0.15 mJ |
| 2x1 | 1 | dense | 187.5 | 5/0err | 5.78 ms | 3706 mW | 3775 mW | 21.81 mJ | 0.40 mJ |
| 2x1 | 1 | sparse | 100 | 5/0err | 8.95 ms | 3628 mW | 3692 mW | 33.05 mJ | 0.57 mJ |
| 2x1 | 1 | sparse | 187.5 | 5/0err | 5.18 ms | 3739 mW | 3892 mW | 20.16 mJ | 0.79 mJ |
| 2x1 | 2 | dense | 100 | 5/0err | 6.76 ms | 3639 mW | 3679 mW | 24.88 mJ | 0.27 mJ |
| 2x1 | 2 | dense | 187.5 | 5/0err | 3.82 ms | 3744 mW | 3859 mW | 14.74 mJ | 0.44 mJ |
| 2x1 | 2 | sparse | 100 | 5/0err | 6.05 ms | 3653 mW | 3737 mW | 22.59 mJ | 0.51 mJ |
| 2x1 | 2 | sparse | 187.5 | 5/0err | 3.53 ms | 3776 mW | 3960 mW | 13.99 mJ | 0.65 mJ |
| 2x2 | 1 | dense | 100 | 5/0err | 6.77 ms | 3670 mW | 3726 mW | 25.23 mJ | 0.38 mJ |
| 2x2 | 1 | dense | 187.5 | 5/0err | 3.84 ms | 3807 mW | 3947 mW | 15.16 mJ | 0.54 mJ |
| 2x2 | 1 | sparse | 100 | 5/0err | 6.06 ms | 3705 mW | 3805 mW | 23.05 mJ | 0.61 mJ |
| 2x2 | 1 | sparse | 187.5 | 5/0err | 3.56 ms | 3894 mW | 4096 mW | 14.57 mJ | 0.72 mJ |
| 2x2 | 2 | dense | 100 | 5/0err | 4.33 ms | 3710 mW | 3797 mW | 16.46 mJ | 0.38 mJ |
| 2x2 | 2 | dense | 187.5 | 5/0err | 2.48 ms | 3890 mW | 4076 mW | 10.13 mJ | 0.46 mJ |
| 2x2 | 2 | sparse | 100 | 5/0err | 4.55 ms | 3746 mW | 3868 mW | 17.60 mJ | 0.55 mJ |
| 2x2 | 2 | sparse | 187.5 | 5/0err | 2.70 ms | 3962 mW | 4189 mW | 11.31 mJ | 0.61 mJ |

#### Full VGG-16 (224x224), KV260

| Clusters | PM | Mode | MHz | correct | time/inf | P idle | P busy | E/inf total | E/inf dynamic |
|---|---|---|---|---|---|---|---|---|---|
| 1x1 | 1 | dense | 100 | 5/0err | 28.701 s | 3581 mW | 3551 mW | 101.92 J | -861.03 mJ |
| 1x1 | 1 | dense | 187.5 | 5/0err | 15.374 s | 3651 mW | 3637 mW | 55.91 J | -215.23 mJ |
| 1x1 | 1 | sparse | 100 | 5/0err | 15.779 s | 3590 mW | 3560 mW | 56.17 J | -473.36 mJ |
| 1x1 | 1 | sparse | 187.5 | 5/0err | 8.484 s | 3662 mW | 3656 mW | 31.02 J | -50.90 mJ |
| 1x1 | 2 | dense | 100 | 5/0err | 14.857 s | 3590 mW | 3563 mW | 52.94 J | -401.15 mJ |
| 1x1 | 2 | dense | 187.5 | 5/0err | 7.962 s | 3664 mW | 3666 mW | 29.19 J | 15.92 mJ |
| 1x1 | 2 | sparse | 100 | 5/0err | 8.754 s | 3599 mW | 3580 mW | 31.34 J | -166.32 mJ |
| 1x1 | 2 | sparse | 187.5 | 5/0err | 4.737 s | 3681 mW | 3695 mW | 17.50 J | 66.32 mJ |
| 1x2 | 1 | dense | 100 | 5/0err | 15.299 s | 3610 mW | 3586 mW | 54.86 J | -367.17 mJ |
| 1x2 | 1 | dense | 187.5 | 5/0err | 8.210 s | 3701 mW | 3713 mW | 30.49 J | 98.52 mJ |
| 1x2 | 1 | sparse | 100 | 5/0err | 8.883 s | 3622 mW | 3610 mW | 32.07 J | -106.59 mJ |
| 1x2 | 1 | sparse | 187.5 | 5/0err | 4.815 s | 3721 mW | 3747 mW | 18.04 J | 125.19 mJ |
| 1x2 | 2 | dense | 100 | 5/0err | 8.128 s | 3627 mW | 3628 mW | 29.49 J | 8.13 mJ |
| 1x2 | 2 | dense | 187.5 | 5/0err | 4.383 s | 3738 mW | 3789 mW | 16.61 J | 223.53 mJ |
| 1x2 | 2 | sparse | 100 | 5/0err | 4.981 s | 3645 mW | 3654 mW | 18.20 J | 44.83 mJ |
| 1x2 | 2 | sparse | 187.5 | 5/0err | 2.715 s | 3776 mW | 3842 mW | 10.43 J | 179.22 mJ |
| 2x1 | 1 | dense | 100 | 5/0err | 15.260 s | 3607 mW | 3582 mW | 54.66 J | -381.51 mJ |
| 2x1 | 1 | dense | 187.5 | 5/0err | 8.184 s | 3700 mW | 3711 mW | 30.37 J | 90.03 mJ |
| 2x1 | 1 | sparse | 100 | 5/0err | 8.848 s | 3618 mW | 3605 mW | 31.90 J | -115.02 mJ |
| 2x1 | 1 | sparse | 187.5 | 5/0err | 4.794 s | 3726 mW | 3751 mW | 17.98 J | 119.86 mJ |
| 2x1 | 2 | dense | 100 | 5/0err | 8.093 s | 3627 mW | 3626 mW | 29.35 J | -8.09 mJ |
| 2x1 | 2 | dense | 187.5 | 5/0err | 4.363 s | 3735 mW | 3782 mW | 16.50 J | 205.07 mJ |
| 2x1 | 2 | sparse | 100 | 5/0err | 4.942 s | 3646 mW | 3652 mW | 18.05 J | 29.65 mJ |
| 2x1 | 2 | sparse | 187.5 | 5/0err | 2.695 s | 3767 mW | 3838 mW | 10.35 J | 191.38 mJ |
| 2x2 | 1 | dense | 100 | 5/0err | 8.483 s | 3661 mW | 3675 mW | 31.18 J | 118.76 mJ |
| 2x2 | 1 | dense | 187.5 | 5/0err | 4.577 s | 3799 mW | 3882 mW | 17.77 J | 379.92 mJ |
| 2x2 | 1 | sparse | 100 | 5/0err | 5.178 s | 3699 mW | 3716 mW | 19.24 J | 88.02 mJ |
| 2x2 | 1 | sparse | 187.5 | 5/0err | 2.828 s | 3889 mW | 3974 mW | 11.24 J | 240.40 mJ |
| 2x2 | 2 | dense | 100 | 5/0err | 4.550 s | 3703 mW | 3751 mW | 17.07 J | 218.39 mJ |
| 2x2 | 2 | dense | 187.5 | 5/0err | 2.469 s | 3886 mW | 4026 mW | 9.94 J | 345.65 mJ |
| 2x2 | 2 | sparse | 100 | 5/0err | 3.040 s | 3736 mW | 3796 mW | 11.54 J | 182.38 mJ |
| 2x2 | 2 | sparse | 187.5 | 5/0err | 1.681 s | 3957 mW | 4110 mW | 6.91 J | 257.13 mJ |

- All 64 runs (small and full net) 5/5 correct. The full net is not simulated with these settings; every
  output is compared with the reference of the Python model.
- 2x2 PM2 sparse at 187.5 MHz: 1.68 s and 6.9 J per inference; 1x1 PM1 dense at 100 MHz: 28.7 s, 102 J.
  PM2 halves the time nearly everywhere (1.8-1.9x), sparse (70 % zero weights) gives 1.6-1.8x on the full
  net; 1 -> 4 clusters 3.4x (dense PM1) to 2.8x (sparse PM2).
- Idle power grows with the array and the clock (3.58 W 1x1 at 100 MHz to 3.96 W 2x2 PM2 sparse at
  187.5 MHz): the board idles at about 3.6 W, so total energy per inference follows the time.
- "Dynamic" (busy - idle) is not reliable when the PL load is small (1x1 and 100 MHz on the full net): the
  values become negative. Idle is measured while the CPU polls the INA260, busy while it polls the DMA;
  this difference (about -30 mW) is larger than the PL load there. Use the total energy, or compare the
  busy power of two configurations.

### ZCU104 campaign: 1 to 4 cluster rows, PM1/PM2, dense/sparse (IP 1.6, 2026-12-25)

Same settings and procedure as the KV260 campaign, with 3 and 4 cluster rows in addition (1x1 to 2x4,
columns x rows): 64 builds, all meet timing (tightest: 2x4 PM2 sparse, WNS +0.103 ns, URAM 96/96). The 32
new configurations (3 and 4 rows) were simulated with the small net first (Verilator, chained and isolated,
all pass). Power: IRPS5401 PMBus regulators (I2C 0x43 pages 0-2, 0x44 pages 0-4; VOUT x IOUT, only PAGE
writes, after the MFR_ID check), one rail every 2 ms; "P" is the sum of all rails, VCCINT is 0x43 page 0
(0.85 V). Scripts and logs: `/storage_hdd/lebold/openeye/bench/m1z/`, tables: `report_zcu104.md`.

Resources (187.5 MHz builds):

| Clusters | PM | Mode | LUT | BRAM | URAM | WNS 187.5 |
|---|---|---|---|---|---|---|
| 1x1 | 1 | dense | 20717 | 63 | 16 | 0.656 |
| 1x1 | 1 | sparse | 24202 | 63 | 16 | 0.289 |
| 1x1 | 2 | dense | 24523 | 63 | 16 | 0.677 |
| 1x1 | 2 | sparse | 28146 | 63 | 16 | 0.952 |
| 1x2 | 1 | dense | 30500 | 63 | 20 | 0.883 |
| 1x2 | 1 | sparse | 36339 | 63 | 20 | 1.144 |
| 1x2 | 2 | dense | 37071 | 63 | 28 | 0.436 |
| 1x2 | 2 | sparse | 44023 | 63 | 28 | 0.805 |
| 1x3 | 1 | dense | 38862 | 48 | 24 | 0.795 |
| 1x3 | 1 | sparse | 47785 | 48 | 32 | 0.622 |
| 1x3 | 2 | dense | 48968 | 48 | 32 | 0.725 |
| 1x3 | 2 | sparse | 59351 | 48 | 40 | 0.447 |
| 1x4 | 1 | dense | 47612 | 63 | 36 | 0.576 |
| 1x4 | 1 | sparse | 59129 | 63 | 36 | 0.658 |
| 1x4 | 2 | dense | 61028 | 63 | 44 | 0.698 |
| 1x4 | 2 | sparse | 75061 | 63 | 52 | 0.334 |
| 2x1 | 1 | dense | 29614 | 63 | 20 | 0.950 |
| 2x1 | 1 | sparse | 35142 | 63 | 20 | 1.009 |
| 2x1 | 2 | dense | 36017 | 63 | 28 | 0.542 |
| 2x1 | 2 | sparse | 43208 | 63 | 28 | 0.701 |
| 2x2 | 1 | dense | 47415 | 63 | 36 | 0.575 |
| 2x2 | 1 | sparse | 58841 | 63 | 36 | 0.422 |
| 2x2 | 2 | dense | 61090 | 63 | 44 | 0.409 |
| 2x2 | 2 | sparse | 75011 | 63 | 52 | 0.413 |
| 2x3 | 1 | dense | 64703 | 48 | 44 | 0.298 |
| 2x3 | 1 | sparse | 81920 | 48 | 52 | 0.398 |
| 2x3 | 2 | dense | 84922 | 48 | 60 | 0.256 |
| 2x3 | 2 | sparse | 105650 | 48 | 76 | 0.355 |
| 2x4 | 1 | dense | 82194 | 63 | 60 | 0.156 |
| 2x4 | 1 | sparse | 105075 | 63 | 68 | 0.294 |
| 2x4 | 2 | dense | 108716 | 63 | 84 | 0.176 |
| 2x4 | 2 | sparse | 136683 | 93 | 96 | 0.103 |

#### Full VGG-16 (224x224), ZCU104

| Clusters | PM | Mode | MHz | correct | time/inf | P idle | P busy | E/inf total | E/inf dynamic | VCCINT idle | VCCINT busy | E/inf VCCINT dyn |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1x1 | 1 | dense | 100 | 5/0err | 28.683 s | 4511 mW | 4514 mW | 129.47 J | 86.05 mJ | 1911 mW | 1911 mW | 0.00 mJ |
| 1x1 | 1 | dense | 187.5 | 5/0err | 15.378 s | 4613 mW | 4620 mW | 71.05 J | 107.65 mJ | 2018 mW | 2018 mW | 0.00 mJ |
| 1x1 | 1 | sparse | 100 | 5/0err | 15.765 s | 4516 mW | 4522 mW | 71.29 J | 94.59 mJ | 1911 mW | 1911 mW | 0.00 mJ |
| 1x1 | 1 | sparse | 187.5 | 5/0err | 8.483 s | 4616 mW | 4626 mW | 39.24 J | 84.83 mJ | 2017 mW | 2018 mW | 8.48 mJ |
| 1x1 | 2 | dense | 100 | 5/0err | 14.851 s | 4514 mW | 4520 mW | 67.13 J | 89.11 mJ | 1911 mW | 1912 mW | 14.85 mJ |
| 1x1 | 2 | dense | 187.5 | 5/0err | 7.969 s | 4624 mW | 4631 mW | 36.90 J | 55.78 mJ | 2018 mW | 2019 mW | 7.97 mJ |
| 1x1 | 2 | sparse | 100 | 5/0err | 8.741 s | 4513 mW | 4526 mW | 39.56 J | 113.64 mJ | 1912 mW | 1912 mW | 0.00 mJ |
| 1x1 | 2 | sparse | 187.5 | 5/0err | 4.738 s | 4619 mW | 4651 mW | 22.04 J | 151.61 mJ | 2018 mW | 2028 mW | 47.38 mJ |
| 1x2 | 1 | dense | 100 | 5/0err | 15.294 s | 4517 mW | 4521 mW | 69.14 J | 61.18 mJ | 1912 mW | 1912 mW | 0.00 mJ |
| 1x2 | 1 | dense | 187.5 | 5/0err | 8.209 s | 4624 mW | 4722 mW | 38.76 J | 804.49 mJ | 2018 mW | 2110 mW | 755.24 mJ |
| 1x2 | 1 | sparse | 100 | 5/0err | 8.872 s | 4519 mW | 4556 mW | 40.42 J | 328.26 mJ | 1913 mW | 1939 mW | 230.67 mJ |
| 1x2 | 1 | sparse | 187.5 | 5/0err | 4.814 s | 4730 mW | 4752 mW | 22.88 J | 105.92 mJ | 2124 mW | 2124 mW | 0.00 mJ |
| 1x2 | 2 | dense | 100 | 5/0err | 8.126 s | 4534 mW | 4630 mW | 37.62 J | 780.05 mJ | 1927 mW | 2014 mW | 706.92 mJ |
| 1x2 | 2 | dense | 187.5 | 5/0err | 4.384 s | 4730 mW | 4816 mW | 21.11 J | 377.03 mJ | 2124 mW | 2197 mW | 320.03 mJ |
| 1x2 | 2 | sparse | 100 | 5/0err | 4.966 s | 4600 mW | 4633 mW | 23.01 J | 163.89 mJ | 1999 mW | 2017 mW | 89.40 mJ |
| 1x2 | 2 | sparse | 187.5 | 5/0err | 2.716 s | 4816 mW | 4870 mW | 13.23 J | 146.67 mJ | 2211 mW | 2236 mW | 67.90 mJ |
| 1x3 | 1 | dense | 100 | 5/0err | 12.024 s | 4533 mW | 4622 mW | 55.58 J | 1.07 J | 1927 mW | 2011 mW | 1.01 J |
| 1x3 | 1 | dense | 187.5 | 5/0err | 6.488 s | 4723 mW | 4835 mW | 31.37 J | 726.64 mJ | 2123 mW | 2220 mW | 629.33 mJ |
| 1x3 | 1 | sparse | 100 | 5/0err | 6.992 s | 4617 mW | 4630 mW | 32.37 J | 90.90 mJ | 2017 mW | 2016 mW | -6.99 mJ |
| 1x3 | 1 | sparse | 187.5 | 5/0err | 3.807 s | 4835 mW | 4862 mW | 18.51 J | 102.78 mJ | 2230 mW | 2236 mW | 22.84 mJ |
| 1x3 | 2 | dense | 100 | 5/0err | 6.360 s | 4613 mW | 4643 mW | 29.53 J | 190.80 mJ | 2019 mW | 2033 mW | 89.04 mJ |
| 1x3 | 2 | dense | 187.5 | 5/0err | 3.447 s | 4820 mW | 4945 mW | 17.04 J | 430.83 mJ | 2231 mW | 2332 mW | 348.11 mJ |
| 1x3 | 2 | sparse | 100 | 5/0err | 4.000 s | 4629 mW | 4744 mW | 18.97 J | 459.95 mJ | 2024 mW | 2119 mW | 379.96 mJ |
| 1x3 | 2 | sparse | 187.5 | 5/0err | 2.200 s | 4923 mW | 5005 mW | 11.01 J | 180.44 mJ | 2320 mW | 2364 mW | 96.82 mJ |
| 1x4 | 1 | dense | 100 | 5/0err | 8.518 s | 4620 mW | 4728 mW | 40.27 J | 919.89 mJ | 2018 mW | 2115 mW | 826.20 mJ |
| 1x4 | 1 | dense | 187.5 | 5/0err | 4.601 s | 4829 mW | 4970 mW | 22.87 J | 648.73 mJ | 2236 mW | 2355 mW | 547.51 mJ |
| 1x4 | 1 | sparse | 100 | 5/0err | 5.209 s | 4729 mW | 4749 mW | 24.74 J | 104.18 mJ | 2123 mW | 2124 mW | 5.21 mJ |
| 1x4 | 1 | sparse | 187.5 | 5/0err | 2.853 s | 4941 mW | 5045 mW | 14.39 J | 296.73 mJ | 2336 mW | 2406 mW | 199.72 mJ |
| 1x4 | 2 | dense | 100 | 5/0err | 4.571 s | 4727 mW | 4817 mW | 22.02 J | 411.39 mJ | 2124 mW | 2201 mW | 351.96 mJ |
| 1x4 | 2 | dense | 187.5 | 5/0err | 2.485 s | 4941 mW | 5129 mW | 12.74 J | 467.11 mJ | 2336 mW | 2499 mW | 405.00 mJ |
| 1x4 | 2 | sparse | 100 | 5/0err | 3.057 s | 4730 mW | 4834 mW | 14.78 J | 317.89 mJ | 2124 mW | 2202 mW | 238.42 mJ |
| 1x4 | 2 | sparse | 187.5 | 5/0err | 1.700 s | 5046 mW | 5199 mW | 8.84 J | 260.17 mJ | 2442 mW | 2545 mW | 175.15 mJ |
| 2x1 | 1 | dense | 100 | 5/0err | 15.254 s | 4516 mW | 4526 mW | 69.04 J | 152.54 mJ | 1912 mW | 1920 mW | 122.03 mJ |
| 2x1 | 1 | dense | 187.5 | 5/0err | 8.188 s | 4707 mW | 4734 mW | 38.76 J | 221.08 mJ | 2100 mW | 2124 mW | 196.52 mJ |
| 2x1 | 1 | sparse | 100 | 5/0err | 8.833 s | 4519 mW | 4559 mW | 40.27 J | 353.33 mJ | 1922 mW | 1952 mW | 265.00 mJ |
| 2x1 | 1 | sparse | 187.5 | 5/0err | 4.797 s | 4715 mW | 4744 mW | 22.76 J | 139.11 mJ | 2123 mW | 2125 mW | 9.59 mJ |
| 2x1 | 2 | dense | 100 | 5/0err | 8.088 s | 4604 mW | 4619 mW | 37.36 J | 121.31 mJ | 2016 mW | 2021 mW | 40.44 mJ |
| 2x1 | 2 | dense | 187.5 | 5/0err | 4.361 s | 4729 mW | 4833 mW | 21.08 J | 453.55 mJ | 2124 mW | 2218 mW | 409.94 mJ |
| 2x1 | 2 | sparse | 100 | 5/0err | 4.931 s | 4605 mW | 4661 mW | 22.98 J | 276.13 mJ | 2018 mW | 2054 mW | 177.51 mJ |
| 2x1 | 2 | sparse | 187.5 | 5/0err | 2.697 s | 4828 mW | 4938 mW | 13.32 J | 296.62 mJ | 2230 mW | 2307 mW | 207.64 mJ |
| 2x2 | 1 | dense | 100 | 5/0err | 8.475 s | 4611 mW | 4698 mW | 39.81 J | 737.31 mJ | 2018 mW | 2092 mW | 627.13 mJ |
| 2x2 | 1 | dense | 187.5 | 5/0err | 4.581 s | 4837 mW | 4967 mW | 22.75 J | 595.54 mJ | 2234 mW | 2350 mW | 531.40 mJ |
| 2x2 | 1 | sparse | 100 | 5/0err | 5.170 s | 4626 mW | 4725 mW | 24.43 J | 511.82 mJ | 2022 mW | 2105 mW | 429.10 mJ |
| 2x2 | 1 | sparse | 187.5 | 5/0err | 2.833 s | 4942 mW | 4998 mW | 14.16 J | 158.65 mJ | 2336 mW | 2364 mW | 79.32 mJ |
| 2x2 | 2 | dense | 100 | 5/0err | 4.544 s | 4674 mW | 4767 mW | 21.66 J | 422.60 mJ | 2067 mW | 2147 mW | 363.52 mJ |
| 2x2 | 2 | dense | 187.5 | 5/0err | 2.471 s | 4943 mW | 5087 mW | 12.57 J | 355.77 mJ | 2336 mW | 2457 mW | 298.95 mJ |
| 2x2 | 2 | sparse | 100 | 5/0err | 3.028 s | 4729 mW | 4791 mW | 14.51 J | 187.76 mJ | 2123 mW | 2157 mW | 102.97 mJ |
| 2x2 | 2 | sparse | 187.5 | 5/0err | 1.685 s | 5027 mW | 5187 mW | 8.74 J | 269.54 mJ | 2421 mW | 2528 mW | 180.26 mJ |
| 2x3 | 1 | dense | 100 | 5/0err | 7.828 s | 4629 mW | 4744 mW | 37.14 J | 900.28 mJ | 2021 mW | 2124 mW | 806.33 mJ |
| 2x3 | 1 | dense | 187.5 | 5/0err | 4.261 s | 4944 mW | 5085 mW | 21.67 J | 600.85 mJ | 2337 mW | 2455 mW | 502.84 mJ |
| 2x3 | 1 | sparse | 100 | 5/0err | 5.095 s | 4732 mW | 4807 mW | 24.49 J | 382.13 mJ | 2124 mW | 2174 mW | 254.75 mJ |
| 2x3 | 1 | sparse | 187.5 | 5/0err | 2.823 s | 5052 mW | 5207 mW | 14.70 J | 437.53 mJ | 2444 mW | 2551 mW | 302.04 mJ |
| 2x3 | 2 | dense | 100 | 5/0err | 4.262 s | 4731 mW | 4880 mW | 20.80 J | 634.98 mJ | 2124 mW | 2254 mW | 554.01 mJ |
| 2x3 | 2 | dense | 187.5 | 5/0err | 2.340 s | 5050 mW | 5303 mW | 12.41 J | 591.92 mJ | 2443 mW | 2664 mW | 517.05 mJ |
| 2x3 | 2 | sparse | 100 | 5/0err | 3.001 s | 4838 mW | 4980 mW | 14.94 J | 426.12 mJ | 2230 mW | 2341 mW | 333.10 mJ |
| 2x3 | 2 | sparse | 187.5 | 5/0err | 1.687 s | 5263 mW | 5489 mW | 9.26 J | 381.21 mJ | 2655 mW | 2816 mW | 271.57 mJ |
| 2x4 | 1 | dense | 100 | 5/0err | 4.799 s | 4761 mW | 4885 mW | 23.44 J | 595.07 mJ | 2154 mW | 2266 mW | 537.49 mJ |
| 2x4 | 1 | dense | 187.5 | 5/0err | 2.614 s | 5149 mW | 5331 mW | 13.94 J | 475.84 mJ | 2542 mW | 2701 mW | 415.71 mJ |
| 2x4 | 1 | sparse | 100 | 5/0err | 3.237 s | 4846 mW | 4969 mW | 16.08 J | 398.16 mJ | 2242 mW | 2336 mW | 304.28 mJ |
| 2x4 | 1 | sparse | 187.5 | 5/0err | 1.802 s | 5258 mW | 5467 mW | 9.85 J | 376.68 mJ | 2655 mW | 2809 mW | 277.55 mJ |
| 2x4 | 2 | dense | 100 | 5/0err | 2.781 s | 4856 mW | 5055 mW | 14.06 J | 553.45 mJ | 2248 mW | 2423 mW | 486.70 mJ |
| 2x4 | 2 | dense | 187.5 | 5/0err | 1.541 s | 5260 mW | 5615 mW | 8.65 J | 547.19 mJ | 2655 mW | 2966 mW | 479.37 mJ |
| 2x4 | 2 | sparse | 100 | 5/0err | 2.107 s | 5029 mW | 5156 mW | 10.86 J | 267.55 mJ | 2422 mW | 2500 mW | 164.32 mJ |
| 2x4 | 2 | sparse | 187.5 | 5/0err | 1.203 s | 5498 mW | 5843 mW | 7.03 J | 415.05 mJ | 2890 mW | 3150 mW | 312.79 mJ |

- All 64 full runs 5/5 correct (and 64/64 with the small net).
- 2x4 PM2 sparse at 187.5 MHz: 1.20 s and 7.0 J per inference, 12.8x faster than 1x1 PM1 dense (15.4 s,
  71 J). 1 -> 8 clusters: 5.9x (PM1 dense, 187.5 MHz) to 3.9x (PM2 sparse); 1 -> 4 rows on one column:
  3.3x (PM1 dense) to 2.8x (PM2 sparse).
- Three rows scale worse than two or four (1x2 -> 1x3 PM1 dense 8.21 -> 6.49 s, 1.27x). Not analyzed; a likely cause is that psum
  rotation needs a power-of-two number of rows.
- Times match the KV260 within 0.5 % (same design and clock). The ZCU104 rails draw more (4.5-5.5 W
  sum vs 3.6-4.0 W KV260 board), so the energy per inference is about 25 % higher.
- VCCINT rises from 1.91 W (1x1, 100 MHz) to 2.89/3.15 W idle/busy (2x4 PM2 sparse, 187.5 MHz); most of
  it is static and clock power of the larger array, the busy-idle difference is at most about 0.3 W. The
  dynamic columns are noisy (round robin over 8 rails, CPU polling in idle), use the total energy.

### Open points and blockers

| Point | State |
|---|---|
| 4 cluster rows | supported by RTL and mapping (tested in simulation, e.g. 11x11 and 5x5 kernels on 4 rows); 1x4 runs on the ZCU104 (small VGG, 2026-12-24); 2x4 runs on the ZCU104 with `URAM_BUFFERS=3` (full VGG-16, 2026-12-24). |
| True 200 MHz on ZCU104/KV260 | the PS IOPLL (1500 MHz) only gives 187.5 MHz (section 5). Needs another clock source (other PS PLL, or an MMCM in the PL). |
| Timing at 200 MHz | dense 1x1 meets it on ZCU104/KV260 (at 187.5 MHz with margin, section 5). Sparse 1x1 failed at 200 MHz on the zu19 (WNS -0.404 ns, path `wght_data_handler/overhead_reg` -> `overhead_new_calc_reg` in the PE, 93 % routing). On the ZCU104 all builds of the series (1x1 to 2x2 and 1x4, dense and sparse) meet 187.5 MHz (WNS +0.35 to +0.97 ns, 2026-12-24). |
| Sparse on the boards | runs on the ZCU104 since 2026-12-24 (small VGG, 70 % zeros, all sizes of the series, 10/10). Sparse with random zero weights (pruned) **works in simulation since 2026-12-22**: two faults of the host weight stream were fixed in Python, no RTL change (streams of different length were cut to the first PE's length; zeros at region ends could make `data_pipeline_wght.v` store a word of 0 that the next word overwrites), see `doc/sparse_weight_encoding.md`. `pytest -n 16 test/cocotb_fpga/test_sparse_weights.py` (5-95 % zeros, zero channel, 2x2, 2x4, 64 filters) and the pruned VGG-16 cases of `test_vgg16.py` (70 % zeros, zero 4th channel, 1x1 and 2x2, sparse chained) pass. `PARALLEL_MACS=2` with random zeros works since 2026-12-24 (rows end on a word boundary, `doc/sparse_weight_encoding.md`; KV260 PM2 sparse 1x2, 2x1, 2x2 5/5). Still open: channel counts that are no multiple of the channel group (e.g. 6). |
| Fit / URAM | Block RAM limits the array: 2x2 fits the ZCU104 only with buffers 12/13/15 (85-98 % BRAM), 2x4 and the KV260 (144 RAMB36) need the URAM (ZCU104 96, K26 64). Solved with `URAM_BUFFERS` (IP 1.5): wght and psum buffers in URAM, 2x4 on the ZCU104 and 2x2 with the full-VGG settings on the KV260 fit and meet 187.5 MHz. |
| Network | **VGG-16 in full size** runs on ZCU104 (2x2, 2x4) and KV260 (2x2), see "Full-size VGG-16 on the boards". Open: 1x1, 1x2, 2x1 and 1x4 with the full net. |
| ResNet (2026-12-30) | **ResNet-18 and ResNet-34 224x224** run on the ZCU104 2x4 (PM1 dense/sparse, PM2 dense, 100/187.5 MHz, 12 of 12 bit-exact, calibrated data), with the residual adds and the global average pooling on the chip: IP 1.8, `BRANCHES=2`, `RESIDUAL_ENABLED=1`, `BUFFER_WIDTH_IACT=14` (the block input that conv a and the shortcut read must stay on the chip; i13 does not map), `URAM_BUFFERS=11` (new bit 3: iact buffer in UltraRAM; without it 354 of 312 RAMB36, the iact_stream_constructor RAMs grow with `BUFFER_WIDTH_IACT` and are too shallow for the URAM). 187.5 MHz: ResNet-18 214.7 ms (PM2 dense) to 334.0 ms (PM1 dense), ResNet-34 380.6 to 622.8 ms, 1.19-3.25 J per inference. PM2 sparse does not fit (356 RAMB36, URAM full). The 7x7 stem found a mapping fault of PM2 dense with an odd filter count per PE (fixed in Python, see CLAUDE.md). Tables in `RESULTS/TABLES.md`. |
| ResNet on the KV260 (2026-12-31) | **ResNet-18 and ResNet-34 224x224** run on the KV260 1x4 (PM1 dense/sparse, 100/187.5 MHz, 8 of 8 bit-exact, calibrated data, adds and GAP on the chip). 2x2 cannot run the 7x7 stem (needs 3 cluster rows). IP 1.9 with the new parameter `IACT_CONSTRUCTOR_SHRINK=1` (iact_stream_constructor RAMs one address bit shallower; with `BUFFER_WIDTH_IACT=14` they would need 232 of 144 RAMB36, the mapping only tiles the stem more), `BUFFER_WIDTH_PSUM=14` (one cluster column holds twice the psums of stage 0; with 13 the block outputs go to the host, which does not support two successors), `URAM_BUFFERS=11`: 123/144 RAMB36, 64/64 URAM, 49k/60k LUT, WNS +0.25/+0.31 ns at 187.5 MHz. 187.5 MHz: ResNet-18 613.2 ms / 2.45 J (dense), 425.6 ms / 1.74 J (sparse); ResNet-34 1.157 s / 4.64 J, 801.4 ms / 3.28 J. PM2 does not fit (URAM). The gate simulations found a false alarm of the PE psum check (7x7 sparse with one cluster column: results_ready rises before PEs behind the first row are done; fixed in `rtl_pe_checkers.py`). |
| Power resolution | ZCU104: no visible load change of the rail sum with 1x1 (section 7); KV260: 3.57 W idle -> 3.66 W busy. Energy per inference comes from long loops and the idle/busy difference. Larger arrays should show more. |
| IP | version 1.5 (`URAM_BUFFERS`, `/home/lebold/work/ip_repo_15`) is used by all builds since 2026-12-24. |

