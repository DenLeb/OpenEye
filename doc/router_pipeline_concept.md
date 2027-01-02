# Concept: pipelined router links for large arrays (2x6, 2x8) at 187.5 MHz

Status (2027-01-02): step 1 implemented (`ROUTER_PIPELINE`, `URAM_CASCADE_HEIGHT`, `max_fanout`, IP 2.0);
steps 2-4 open. Differences to section 3.2/3.4 as built: the router mode registers sit in `OpenEye_Parallel`
(per cluster, `SERIAL` branch), not in `OpenEye_Cluster`; the weight stage is the existing port register of
`OpenEye_Parallel` (`wght_data_i_reg`); `psum_pipeline` gets the weight enable delayed as well
(`wght_busy_psum` in `OpenEye_FPGA.v`), because its wait in `WAIT_TO_SEND_READY_SIGNAL` must match
`cycle_break_counter`. `ROUTER_PIPELINE=0` is cycle-identical to before.

## 1. Problem

On the zu19 (xczu19eg, speed grade -1) all configurations up to 2x4 and 1x6 meet 200 MHz, most 1x8 and
2x6 meet 187.5 MHz, but 2x8 misses even 160 MHz (10 of 16 builds; WNS -0.04 to -0.54 ns at 160 MHz,
-0.3 to -3.1 ns at 200 MHz). The violating paths grow with the number of cluster rows:

| Class | Path | 2x8 delay | Cause |
|---|---|---|---|
| A | router modes / `g_iact_rotation.turn` -> `OpenEye_Parallel/iact_ready_o` | 6.0-6.6 ns, 25-33 LUT levels | `ready_src_port_*` of `router_iact.v` is combinational in `ready_dst_port_*`; the links between clusters (`OpenEye_Parallel.v` 779-797) chain all routers of a column plus the side link, so with multicast (modes 9/17, iact rotation) ready is an AND over 8-16 routers |
| C | layer registers / router modes -> router data mux of every row -> PE `iact_data_handler` (`payload`, `first/second_spad_*`) | 5.2-6.6 ns, 70-78 % routing | the iact data and enable are multicast down the column through the combinational muxes of every `router_iact` (`data_dst_port_*`) |
| B | `psum_turn_o` / layer registers -> `psum_ready_o`, `delay_cluster` | up to 6 ns | the same chain through `router_psum` |
| D | URAM cascade of the weight buffer | ~5 ns | 128 URAMs in one cascade |
| E | weight buffer output -> PE, `psum_pipeline` FSM fanout | 5.1-5.6 ns | long wide buses, high fanout |

A and C are the main problem; both are one combinational path through every cluster row.

## 2. Facts the design relies on

1. **The iact source checks ready only at the start of a burst.** `iact_stream_constructor.v` (state IDLE,
   `fsm_enc_cycle == 1`) waits for `iact_ready_i` all ones, then streams the whole burst without looking
   at ready again.
2. **Ready is already registered once.** `OpenEye_Parallel.v` registers `iact_ready_o` and `psum_ready_o`
   (line ~401), so the system already works with one cycle of ready latency.
3. **A PE's iact ready means "not computing".** In both PE FSMs `mux_iact_ready` is 1 in IDLE and falls
   when the computation starts (`compute_pe`); the iact SPad is sized by the mapper so that a burst fits,
   i.e. ready does not fall in the middle of a burst for lack of space.
4. **The end of an iact packet is the falling edge of enable.** `data_pipeline_iact.v` commits the last
   word when `enable_i` falls (`enable_delay_reg`). A link therefore must keep the shape of enable
   (no gaps inside a burst): a plain skid buffer that inserts bubbles on back-pressure is not allowed.
5. **The psum path already has delay handling.** `delay_cluster` (`PSUM_DELAY_STAGES`) in
   `OpenEye_Cluster` and `cycle_break_counter` in `OpenEye_Parallel` (grows with `needed_y_cls`), plus the
   matching wait in `WAIT_TO_SEND_READY_SIGNAL` of `psum_pipeline.v`.

## 3. Design

New parameter **`ROUTER_PIPELINE`** (environment, RTL parameter and IP parameter, default 0): 0 builds
exactly the current RTL; 1 puts one register stage into every link between two clusters. Only large arrays
use it; all existing configurations and bitstreams stay unchanged.

### 3.1 Iact links (fixes A and C)

In `OpenEye_Parallel.v`, every inter-cluster iact link (top/bottom between rows, side between columns)
gets a fixed-latency stage for **data and enable** and one for **ready** in the other direction:

```
src router --data/enable--> [reg] --> dst router
src router <----ready------ [reg] <-- dst router
```

- Data and enable are delayed together by one cycle per hop: the burst keeps its shape, so the falling-edge
  packet end (fact 4) still works. There is no buffer and no back-pressure inside the link.
- Ready is delayed by one cycle per hop. Because the source samples ready only at the start of a burst
  (fact 1) and ready does not fall inside a burst (fact 3), a later ready only makes the source start later.
- **Stale ready after the start of a computation.** A PE drops ready when it starts computing; the source
  sees that up to `H` cycles later (`H` = hops of the longest path, at most `CLUSTER_ROWS + 1`). The source
  must not start a burst in that window: `iact_stream_constructor.v` gets a hold-off counter that ignores
  `iact_ready_i` for `H` cycles after `compute_i` (or after the end of its own burst). With
  `ROUTER_PIPELINE=0`, `H` is 0 and the counter is removed by synthesis.
- **Start of the computation.** `compute_i` must not reach a PE before the last iact of the burst: the
  compute pulse to a cluster is delayed by the hops of that cluster (or globally by `H`), next to
  `compute_i_reg` in `OpenEye_Parallel.v`.
- **Iact rotation** (rows of a package take turns, `g_iact_rotation`): two senders can reach one router
  with different latency. The change of `turn` must leave a gap of at least `H` cycles between the last
  word of one sender and the first of the next, or all senders of a package get the same latency (delay
  equalization with extra stages on the shorter paths). To be decided when implementing; the hold-off of
  the previous point already gives such a gap if `turn` changes only between bursts.

### 3.2 Router modes and per-layer values (rest of C)

The router modes (`router_mode_iact_i`, `router_mode_psum_i`, `router_mode_wght_i`), `iact_choose_i`,
`psum_choose_i`, `dw_mode`, `gemm_mode_i` are constant during a layer. Register them once more at the input
of every `OpenEye_Cluster` (local copy). They change only in `GET_PARAMETERS` / `GET_ROUTER_CONFIG`, many
cycles before a computation, so one more cycle is safe. This also applies to `ROUTER_PIPELINE=0` only if
it does not change any cycle count the tests check; otherwise only with `ROUTER_PIPELINE=1`.

### 3.3 Psum links (fixes B)

The psum links between cluster rows (`router_psum`, psums flow to the first row of a package and from the
storing row to the psum pipeline) get the same stages as 3.1. The extra latency per hop is added where the
psum timing is already modeled:

- `cycle_break_counter` in `OpenEye_Parallel.v` and the wait in `WAIT_TO_SEND_READY_SIGNAL` of
  `psum_pipeline.v` (they must match, see CLAUDE.md "Kernels larger than 3x3"): add the hops of the
  package (`needed_y_cls`) times `ROUTER_PIPELINE`.
- `delay_cluster` (`PSUM_DELAY_STAGES`): the psums of different rows must still meet in the right cycle
  where a PE adds the psum of the row below; check in `PE_cluster`/`OpenEye_Cluster` whether the vertical
  accumulation is inside one cluster (then unaffected) or crosses a link (then the delay of the upper row
  must grow by the link stages).
- Psum rotation (`psum_turn_o`, `psum_row_start`): same turn-gap consideration as iact rotation.

### 3.4 Smaller fixes (D, E), independent of `ROUTER_PIPELINE`

- **URAM cascade:** `(* cascade_height = 4 *)` on the UltraRAM memory in the RAM module used by the weight
  buffer (and the psum/iact buffers when in URAM). No functional change; costs a few LUTs for the muxes.
- **Weight buffer output:** one register stage between the weight buffer and the weight routers; the weight
  FSM in `OpenEye_FPGA.v` must account for one more cycle of read latency.
- **`psum_pipeline` fanout:** `(* max_fanout = 32 *)` on `fsm_current_state`/`fsm_cycle` (or explicit
  duplicates) so that `psum_buffer_data_w` and `quant_word_cnt` are driven locally.

## 4. Affected files

| File | Change |
|---|---|
| `hdl/OpenEye_Parallel.v` | link stages for iact/psum (generate on `ROUTER_PIPELINE`), delayed `compute_i` per cluster, `cycle_break_counter` |
| `hdl/OpenEye_Cluster.v` | registered router modes and per-layer inputs |
| `hdl/iact_stream_constructor.v` | ready hold-off counter |
| `hdl/psum_pipeline.v` | wait in `WAIT_TO_SEND_READY_SIGNAL`, fanout attributes |
| `hdl/OpenEye_FPGA.v` | parameter pass-through, weight buffer output stage |
| `hdl/RAM_*.v` (URAM variant) | `cascade_height` |
| `src/open_eye/open_eye_parameters.py`, `vh_file_creator.py` | `ROUTER_PIPELINE` |
| `src/open_eye/layer_parameters.py` | only if a cycle count that the host computes changes (e.g. wait cycles sent as registers) |
| `fpga/ip/package_ip.tcl`, IP 2.0 | new parameter |
| `test/cocotb_fpga/rtl_pe_checkers.py` and other checkers | cycle-exact expectations (PE operand check at `compute_cluster_i_reg`) |

No change to `router_iact.v`, `router_psum.v` or `PE.v` is planned: the routers keep their combinational
muxes inside a cluster, only the links between clusters get registers.

## 5. Verification plan

1. Lint (`-Wall`) and the Yosys check for `ROUTER_PIPELINE` 0 and 1, dense and sparse.
2. `ROUTER_PIPELINE=0`: the existing unit tests and a system run must be cycle-identical to today (same
   cycle counts in the logs).
3. New unit test of one pipelined link (burst shape kept, ready latency, no words lost).
4. Unit tests: routers, PE cluster, memories, PAGU.
5. System simulations with `ROUTER_PIPELINE=1` (Verilator, all checks on), small inputs first:
   `Convolution_Single` 3x3/5x5/7x7 with stride 1/2 on 1x8, 2x4, 2x6, 2x8; iact rotation and psum rotation
   on; dense/sparse; PM1/PM2; `Conv_Pool_Conv`, `Residual_Block` (`BRANCHES=2`), `Depthwise_Stack`, a dense
   layer; `OPENEYE_READY_PERCENT=50` and `OpenEye_FPGA_board_tb.py` for the handshake with the DMA.
6. Full-size nets as layer pairs (the running zu19 campaign) on 2x6 and 2x8 with `ROUTER_PIPELINE=1`.
7. zu19 builds 2x8 (all four PM/mode combinations) at 187.5 MHz (`-pl_src IOPLL`); target WNS >= 0.

## 6. Expected effect and risks

- Class A/B/C paths shrink from 25-33 to about 4-8 LUT levels between two registers; with the local mode
  copies and the fixes of 3.4 this should give 187.5 MHz for 2x8 PM1. 2x8 PM2 (sparse) is tight in
  routing (URAM full, up to 821 RAMB36, 65-78 % of the delay is routing); 187.5 MHz is likely but not
  certain and may need a timing strategy on top.
- Cost: about 1.3k flip-flops for the iact links and 4-5k for the psum links on 2x8; a few cycles more per
  burst and per psum read-out (below 0.1 % of the layer time of the full nets).
- Risks: turn changes with different latencies (3.1, 3.3); cycle counts in the host mapping or in the
  testbench checkers that assume the current latencies; the vertical psum accumulation if it crosses a link.
  The first implementation step is therefore to find every place that depends on the link latency, with
  `ROUTER_PIPELINE=1` simulations of small layers before any large run.

## 7. Steps

1. 3.4 (URAM cascade, fanout, weight buffer stage) and 3.2 (local registers): small, measurable alone
   (zu19 2x8 builds), shown for review before the build.
2. 3.1 iact links with hold-off and delayed compute; small system simulations.
3. 3.3 psum links; small system simulations.
4. Full verification (section 5), zu19 builds, documentation (`OpenEye_FPGA_documentation.md`, CLAUDE.md).
