// This file is part of the OpenEye project.
// SPDX-License-Identifier: SHL-2.1
// For more details, see the LICENSE file in the root directory of this project.
//
// AXI timeout blocks (ATB) of the FPD for M_AXI_HPM0_FPD and M_AXI_HPM1_FPD (UG1087, FPD_SLCR).
// psu_init leaves them without response (ATB_RESP_EN = 0): a PL slave that never answers then
// stalls the CPU for good. With a response enabled the ATB ends such a transfer with SLVERR after
// the timeout, so the CPU takes a data abort and stays haltable over JTAG.
// Timeout = 131071 * TOPSW_LSBUS period * (OE_ATB_PRESCALE + 1), about 13 ms at 100 MHz for 9.
#ifndef OE_SAFETY_H
#define OE_SAFETY_H

#include "xil_io.h"

#define OE_FPD_SLCR            0xFD610000UL
#define OE_ATB_ERR_ISR         (OE_FPD_SLCR + 0x6000)
#define OE_ATB_CMD_STORE_EN    (OE_FPD_SLCR + 0x6010)
#define OE_ATB_RESP_EN         (OE_FPD_SLCR + 0x6014)
#define OE_ATB_RESP_TYPE       (OE_FPD_SLCR + 0x6018)
#define OE_ATB_PRESCALE        (OE_FPD_SLCR + 0x6020)
#define OE_ATB_HPM             0x6U   // afifs0 (HPM0_FPD) and afifs1 (HPM1_FPD)
#ifndef OE_ATB_PRESCALE_VALUE
#define OE_ATB_PRESCALE_VALUE  9U
#endif

// Call before the first access to the PL, while no PL transfer is pending.
static inline void oe_enable_axi_timeout(void) {
    Xil_Out32(OE_ATB_RESP_EN, Xil_In32(OE_ATB_RESP_EN) & ~OE_ATB_HPM);        // before changing the type
    Xil_Out32(OE_ATB_CMD_STORE_EN, Xil_In32(OE_ATB_CMD_STORE_EN) | OE_ATB_HPM);
    Xil_Out32(OE_ATB_RESP_TYPE, Xil_In32(OE_ATB_RESP_TYPE) | OE_ATB_HPM);    // 1: SLVERR
    Xil_Out32(OE_ATB_PRESCALE, (1U << 16) | OE_ATB_PRESCALE_VALUE);
    Xil_Out32(OE_ATB_ERR_ISR, OE_ATB_HPM);                                   // clear old events
    Xil_Out32(OE_ATB_RESP_EN, Xil_In32(OE_ATB_RESP_EN) | OE_ATB_HPM);
}

// Bits of HPM0/HPM1 that timed out since oe_enable_axi_timeout (0: none).
static inline u32 oe_axi_timeouts(void) { return Xil_In32(OE_ATB_ERR_ISR) & OE_ATB_HPM; }

#endif
