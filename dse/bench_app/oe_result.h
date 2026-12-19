// This file is part of the OpenEye project.
// SPDX-License-Identifier: SHL-2.1
// Fixed DDR areas shared with dse/openeye_dse/board.py (xsdb reads and writes them, never PL addresses).
#ifndef OE_RESULT_H
#define OE_RESULT_H
#include "xil_types.h"

#define OE_CTRL_ADDR    0x1EFFF000UL   // oe_ctrl_t, written by xsdb before the run
#define OE_RESULT_ADDR  0x1F000000UL   // oe_result_t, read by xsdb
#define OE_POWER_ADDR   0x1F001000UL   // oe_power_sample_t[OE_POWER_MAX]
#define OE_POWER_MAX    16384
#define OE_BLOB_ADDR    0x20000000UL   // stream blob (oe_blob.h)
#define OE_OUT_ADDR     0x30000000UL   // DMA receive buffer

#define OE_CTRL_MAGIC   0x5443454FU    // 'OECT'
#define OE_RESULT_MAGIC 0x5345524FU    // 'ORES'

enum { OE_ST_OK = 0, OE_ST_WRONG = 1, OE_ST_TIMEOUT = 2, OE_ST_AXI = 3, OE_ST_BLOB = 4, OE_ST_SETUP = 5 };
enum { OE_PH_IDLE = 0, OE_PH_BUSY = 1 };

typedef struct {
    u32 magic;
    u32 correctness_runs;   // inferences compared with the reference
    u32 loop_ms;            // duration of the power loop
    u32 idle_ms;            // idle power measurement before
    u32 sample_ms;          // minimum time between power samples
    u32 reserved[11];
} oe_ctrl_t;

typedef struct {
    u32 magic, version, done, status;
    s32 stage;              // 1 started, 2 blob ok, 3 DMA ok, 4 idle, 5 correctness, 6 loop, 7 done; <0 error
    u32 runs, errors, axi_timeouts;
    u64 t_min_ns, t_avg_ns, t_max_ns;           // per inference, correctness runs and loop
    u64 loop_inferences, loop_ns, loop_busy_ns;  // power loop: inferences, wall time, time inside inferences
    u32 p_idle_mw, p_busy_mw, n_idle, n_busy;    // mean power of the samples
    u32 n_power, power_rails;                    // samples in OE_POWER_ADDR, rails summed per sample
    u32 first_err_index, timer_hz;
    u64 first_err_got, first_err_exp;
    u32 correctness_runs, loop_ms, idle_ms, sample_ms;
} oe_result_t;

typedef struct { u32 t_ms, mw, phase, reserved; } oe_power_sample_t;

#endif
