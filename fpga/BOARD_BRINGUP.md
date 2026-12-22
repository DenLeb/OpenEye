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

## 9. Open points

- RTL timing fixes from section 5 (would give 200 MHz with margin on all three boards).
- True 200 MHz on ZCU104/KV260 needs another clock source (other PS PLL or an MMCM in the PL).
- XSA of `openeye_zcu104` is missing (only needed for a new platform).
- `openeye_te0865` (with ILA) not tested on the board.
- Energy per inference on the KV260 with MNIST (INA260) not measured yet.
- `-pl_mhz` and `-avoid_rects` in `create_project.tcl` are not committed yet.

## 10. Milestone 1: scalability on ZCU104 and KV260 (set 2026-12-22)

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

### Open points and blockers

| Point | State |
|---|---|
| 4 cluster rows | supported by RTL and mapping (tested in simulation, e.g. 11x11 and 5x5 kernels on 4 rows); 1x4 and 2x4 have not been built for a board yet. |
| True 200 MHz on ZCU104/KV260 | the PS IOPLL (1500 MHz) only gives 187.5 MHz (section 5). Needs another clock source (other PS PLL, or an MMCM in the PL). |
| Timing at 200 MHz | dense 1x1 meets it on ZCU104/KV260 (at 187.5 MHz with margin, section 5). Sparse 1x1 failed at 200 MHz on the zu19 (WNS -0.404 ns, path `wght_data_handler/overhead_reg` -> `overhead_new_calc_reg` in the PE, 93 % routing). Larger arrays have not been built at 200 MHz yet. |
| Sparse on the boards | never run on a board. Sparse with random zero weights (pruned) **works in simulation since 2026-12-22**: two faults of the host weight stream were fixed in Python, no RTL change (streams of different length were cut to the first PE's length; zeros at region ends could make `data_pipeline_wght.v` store a word of 0 that the next word overwrites), see `doc/sparse_weight_encoding.md`. `pytest -n 16 test/cocotb_fpga/test_sparse_weights.py` (5-95 % zeros, zero channel, 2x2, 2x4, 64 filters) and the pruned VGG-16 cases of `test_vgg16.py` (70 % zeros, zero 4th channel, 1x1 and 2x2, sparse chained) pass. Still open: `PARALLEL_MACS=2` with random zeros, and channel counts that are no multiple of the channel group (e.g. 6). |
| Fit | whether 2x2 fits the KV260 (K26) and 2x4 the ZCU104 (xczu7ev) is not known: the builds decide. |
| Network | **VGG-16 in full size** (224x224, alpha 1, 13 convs, 3 dense, 1000 classes), see below. |
| Power resolution | ZCU104: no visible load change of the rail sum with 1x1 (section 7); KV260: 3.57 W idle -> 3.66 W busy. Energy per inference comes from long loops and the idle/busy difference. Larger arrays should show more. |
| IP | version 1.4 (GAP, ReLU6) is packaged; no board build with it yet. |

