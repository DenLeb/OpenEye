// This file is part of the OpenEye project.
// SPDX-License-Identifier: SHL-2.1
// Power of the board, from fixed sensors only (no bus scan, no writes to unknown devices):
//   KV260   INA260 at 0x40 (5 V input of the SOM), power register
//   ZCU104  IRPS5401 at 0x43 and 0x44, pages 0-4, READ_POUT summed
//   TE0865  LTM4700 at 0x4E, pages 0-1 (VCCINT), READ_POUT summed
// The board is chosen by oe_board.h (written by create_bench_app.py).
#ifndef OE_POWER_H
#define OE_POWER_H
#include "xil_types.h"

int oe_power_init(void);          // 0: ok
int oe_power_rails(void);         // rails summed per sample
int oe_power_read_mw(u32 *mw);    // 0: ok
extern int oe_power_err_addr, oe_power_err_step;
#endif
