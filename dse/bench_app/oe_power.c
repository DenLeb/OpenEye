// This file is part of the OpenEye project.
// SPDX-License-Identifier: SHL-2.1
#include "oe_power.h"
#include "oe_board.h"
#include "xiicps.h"
#include "xparameters.h"

#define I2C_HZ 100000

static XIicPs iic;
int oe_power_err_addr = -1, oe_power_err_step = 0;  // last failing sensor access, for the UART log
#define FAIL(a, st) do { oe_power_err_addr = (a); oe_power_err_step = (st); return -1; } while (0)
typedef struct { u8 addr; u8 pages; u8 ina260; } sensor_t;

#if defined(OE_BOARD_KV260)
static const sensor_t sensors[] = {{0x40, 0, 1}};
#elif defined(OE_BOARD_ZCU104)
static const sensor_t sensors[] = {{0x43, 5, 0}, {0x44, 5, 0}};
#elif defined(OE_BOARD_TE0865)
static const sensor_t sensors[] = {{0x4E, 2, 0}};
#else
#error "oe_board.h must define OE_BOARD_KV260, OE_BOARD_ZCU104 or OE_BOARD_TE0865"
#endif
#define N_SENSORS ((int)(sizeof sensors / sizeof sensors[0]))
static u8 page_mask[N_SENSORS];  // PMBus pages that answer, found by oe_power_init

static int wr(u8 a, u8 *b, int n) {
    int s = XIicPs_MasterSendPolled(&iic, b, n, a);
    while (XIicPs_BusIsBusy(&iic));
    return s;
}

static int rreg(u8 a, u8 reg, u8 *b, int n) {
    XIicPs_SetOptions(&iic, XIICPS_REP_START_OPTION);
    int s = XIicPs_MasterSendPolled(&iic, &reg, 1, a);
    XIicPs_ClearOptions(&iic, XIICPS_REP_START_OPTION);
    if (s != XST_SUCCESS) { while (XIicPs_BusIsBusy(&iic)); return s; }
    s = XIicPs_MasterRecvPolled(&iic, b, n, a);
    while (XIicPs_BusIsBusy(&iic));
    return s;
}

// PMBus LINEAR11 in milliwatts (or milliamps etc.)
static s32 l11_milli(u16 v) {
    int e = (s16)v >> 11;
    s32 m = v & 0x7ff;
    if (m & 0x400) m -= 0x800;
    s64 x = (s64)m * 1000;
    return (s32)(e >= 0 ? x << e : x >> -e);
}

int oe_power_init(void) {
    XIicPs_Config *c = XIicPs_LookupConfig(XPAR_XIICPS_0_BASEADDR);
    if (!c || XIicPs_CfgInitialize(&iic, c, c->BaseAddress) != XST_SUCCESS) FAIL(0, 0);
    XIicPs_SetSClk(&iic, I2C_HZ);
    // PMBus pages that do not answer (e.g. PAGE 3 of the ZCU104 IRPS5401 at 0x43 NACKs) are left out
    for (int i = 0; i < N_SENSORS; i++) {
        const sensor_t *s = &sensors[i];
        page_mask[i] = 0;
        if (s->ina260) continue;
        u8 page0 = 0, b[2];
        if (rreg(s->addr, 0x00, &page0, 1) != XST_SUCCESS) FAIL(s->addr, 2);
        for (int p = 0; p < s->pages; p++) {
            u8 pg[2] = {0x00, (u8)p};
            if (wr(s->addr, pg, 2) == XST_SUCCESS && rreg(s->addr, 0x96, b, 2) == XST_SUCCESS) page_mask[i] |= 1u << p;
        }
        u8 restore[2] = {0x00, page0};
        wr(s->addr, restore, 2);
        if (!page_mask[i]) FAIL(s->addr, 3);
    }
    u32 mw;
    return oe_power_read_mw(&mw);
}

int oe_power_rails(void) {
    int n = 0;
    for (int i = 0; i < N_SENSORS; i++)
        if (sensors[i].ina260) n++;
        else for (int p = 0; p < sensors[i].pages; p++) n += (page_mask[i] >> p) & 1;
    return n;
}

int oe_power_read_mw(u32 *mw) {
    s64 total = 0;
    for (int i = 0; i < N_SENSORS; i++) {
        const sensor_t *s = &sensors[i];
        u8 b[2];
        if (s->ina260) {
            if (rreg(s->addr, 0x03, b, 2) != XST_SUCCESS) FAIL(s->addr, 1);
            total += (s64)((b[0] << 8) | b[1]) * 10;  // 10 mW per LSB
            continue;
        }
        u8 page0 = 0;
        if (rreg(s->addr, 0x00, &page0, 1) != XST_SUCCESS) FAIL(s->addr, 2);
        for (int p = 0; p < s->pages; p++) {
            if (!((page_mask[i] >> p) & 1)) continue;
            u8 pg[2] = {0x00, (u8)p};
            if (wr(s->addr, pg, 2) != XST_SUCCESS) FAIL(s->addr, 10 + p);
            if (rreg(s->addr, 0x96, b, 2) != XST_SUCCESS) FAIL(s->addr, 20 + p);  // READ_POUT
            s32 v = l11_milli(b[0] | (b[1] << 8));
            if (v > 0 && v < 100000) total += v;
        }
        u8 restore[2] = {0x00, page0};
        wr(s->addr, restore, 2);
    }
    *mw = (u32)total;
    return 0;
}
