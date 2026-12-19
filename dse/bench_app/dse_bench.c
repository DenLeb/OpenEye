// This file is part of the OpenEye project.
// SPDX-License-Identifier: SHL-2.1
// DSE benchmark: runs the stream blob at OE_BLOB_ADDR (loaded by xsdb), checks the results against
// the reference, measures time per inference and board power, and writes oe_result_t to
// OE_RESULT_ADDR (done is written last). xsdb only touches DDR, never PL addresses.
//
// Sequence: AXI timeout blocks on -> blob check -> DMA setup -> idle power -> correctness runs ->
// power loop (inferences back to back, a power sample at most every sample_ms between them).
// After a DMA timeout or AXI error the app makes no further PL access.
#include <stdio.h>
#include <string.h>

#include "platform.h"
#include "xaxidma.h"
#include "xil_cache.h"
#include "xparameters.h"

#include "oe_blob.h"
#include "oe_power.h"
#include "oe_result.h"
#include "oe_safety.h"

#ifndef OE_DMA_TIMEOUT_MS
#define OE_DMA_TIMEOUT_MS 200
#endif

static inline u64 timer_count(void) { u64 v; __asm__ volatile("isb; mrs %0, cntpct_el0" : "=r"(v)); return v; }
static inline u64 timer_freq(void) { u64 v; __asm__ volatile("mrs %0, cntfrq_el0" : "=r"(v)); return v; }

static volatile oe_result_t *const res = (oe_result_t *)OE_RESULT_ADDR;
static oe_power_sample_t *const samples = (oe_power_sample_t *)OE_POWER_ADDR;
static XAxiDma dma;
static const oe_blob_header_t *blob;
static const oe_blob_entry_t *table;
static u64 hz, t_start;
static int power_ok;
static u64 sum_idle, sum_busy;

// xsdb reads DDR directly, so every change it should see is flushed from the cache.
static void set_stage(int st) { res->stage = st; Xil_DCacheFlushRange((UINTPTR)res, sizeof *res); }

static u32 now_ms(void) { return (u32)((timer_count() - t_start) * 1000 / hz); }

static void finish(int status) {
    res->status = status;
    res->axi_timeouts = oe_axi_timeouts();
    Xil_DCacheFlushRange((UINTPTR)OE_POWER_ADDR, sizeof(oe_power_sample_t) * OE_POWER_MAX);
    res->done = 1;
    Xil_DCacheFlushRange((UINTPTR)res, sizeof *res);
    printf("DSE result: status %d stage %d runs %lu errors %lu t_avg %lu ns p_idle %lu mW p_busy %lu mW\n",
           status, (int)res->stage, (unsigned long)res->runs, (unsigned long)res->errors,
           (unsigned long)res->t_avg_ns, (unsigned long)res->p_idle_mw, (unsigned long)res->p_busy_mw);
    puts("--- DSE bench end ---");
}

static void sample(int phase) {
    u32 mw;
    if (!power_ok || res->n_power >= OE_POWER_MAX || oe_power_read_mw(&mw) != 0) return;
    oe_power_sample_t *s = &samples[res->n_power++];
    s->t_ms = now_ms(); s->mw = mw; s->phase = phase; s->reserved = 0;
    if (phase == OE_PH_IDLE) { sum_idle += mw; res->n_idle++; res->p_idle_mw = (u32)(sum_idle / res->n_idle); }
    else { sum_busy += mw; res->n_busy++; res->p_busy_mw = (u32)(sum_busy / res->n_busy); }
}

static int dma_wait(int dir) {
    u64 until = timer_count() + hz * OE_DMA_TIMEOUT_MS / 1000;
    while (XAxiDma_Busy(&dma, dir)) {
        if (timer_count() > until) {
            printf("DMA timeout (%s)\n", dir == XAXIDMA_DMA_TO_DEVICE ? "MM2S" : "S2MM");
            return -1;
        }
    }
    return oe_axi_timeouts() ? -2 : 0;
}

// One inference: all transfers, reading back where out_len > 0 (into OE_OUT_ADDR, one after the other).
// Returns 0 ok, -1 timeout, -2 AXI error.
static int infer(u64 *out_bytes) {
    u8 *out = (u8 *)OE_OUT_ADDR;
    u64 got = 0;
    for (u32 i = 0; i < blob->n_transfers; i++) {
        const oe_blob_entry_t *e = &table[i];
        UINTPTR src = (UINTPTR)blob + e->offset;
        if (e->out_len) {
            Xil_DCacheInvalidateRange((UINTPTR)(out + got), e->out_len);
            if (XAxiDma_SimpleTransfer(&dma, (UINTPTR)(out + got), e->out_len, XAXIDMA_DEVICE_TO_DMA) != XST_SUCCESS)
                return -1;
        }
        if (XAxiDma_SimpleTransfer(&dma, src, e->length, XAXIDMA_DMA_TO_DEVICE) != XST_SUCCESS) return -1;
        int r = dma_wait(XAXIDMA_DMA_TO_DEVICE);
        if (r) return r;
        if (e->out_len) {
            if ((r = dma_wait(XAXIDMA_DEVICE_TO_DMA))) return r;
            Xil_DCacheInvalidateRange((UINTPTR)(out + got), e->out_len);
            got += e->out_len;
        }
    }
    *out_bytes = got;
    return 0;
}

static void timing(u64 ns, u64 *sum, u64 *count) {
    if (!res->t_min_ns || ns < res->t_min_ns) res->t_min_ns = ns;
    if (ns > res->t_max_ns) res->t_max_ns = ns;
    *sum += ns; (*count)++;
    res->t_avg_ns = *sum / *count;
}

int main(void) {
    init_platform();
    oe_enable_axi_timeout();
    setvbuf(stdout, NULL, _IONBF, 0);
    hz = timer_freq();
    t_start = timer_count();

    const oe_ctrl_t *ctrl = (const oe_ctrl_t *)OE_CTRL_ADDR;
    Xil_DCacheInvalidateRange((UINTPTR)ctrl, sizeof *ctrl);
    u32 runs_req = 10, loop_ms = 10000, idle_ms = 5000, sample_ms = 50;
    if (ctrl->magic == OE_CTRL_MAGIC) {
        runs_req = ctrl->correctness_runs; loop_ms = ctrl->loop_ms; idle_ms = ctrl->idle_ms;
        if (ctrl->sample_ms) sample_ms = ctrl->sample_ms;
    }
    memset((void *)res, 0, sizeof *res);
    res->magic = OE_RESULT_MAGIC; res->version = 1; set_stage(1); res->timer_hz = (u32)hz;
    res->correctness_runs = runs_req; res->loop_ms = loop_ms; res->idle_ms = idle_ms; res->sample_ms = sample_ms;
    puts("--- DSE bench start ---");

    // blob (written by xsdb with the caches off for this range: invalidate before reading)
    blob = (const oe_blob_header_t *)OE_BLOB_ADDR;
    Xil_DCacheInvalidateRange((UINTPTR)blob, sizeof *blob);
    if (blob->magic != OE_BLOB_MAGIC || blob->version != OE_BLOB_VERSION || !blob->n_transfers) {
        printf("bad blob: magic 0x%08lx version %lu\n", (unsigned long)blob->magic, (unsigned long)blob->version);
        set_stage(-4); finish(OE_ST_BLOB); return 1;
    }
    Xil_DCacheInvalidateRange((UINTPTR)blob, blob->total_bytes);
    table = (const oe_blob_entry_t *)((const u8 *)blob + sizeof *blob);
    const u8 *ref = (const u8 *)blob + blob->ref_offset;
    const u8 *mask = (const u8 *)blob + blob->mask_offset;
    printf("blob: %lu transfers, %lu bytes, reference %lu bytes\n", (unsigned long)blob->n_transfers,
           (unsigned long)blob->total_bytes, (unsigned long)blob->ref_bytes);
    set_stage(2);

    XAxiDma_Config *dc = XAxiDma_LookupConfig(XPAR_XAXIDMA_0_BASEADDR);
    if (!dc || XAxiDma_CfgInitialize(&dma, dc) != XST_SUCCESS || XAxiDma_HasSg(&dma) || oe_axi_timeouts()) {
        set_stage(-3); finish(OE_ST_SETUP); return 1;
    }
    XAxiDma_IntrDisable(&dma, XAXIDMA_IRQ_ALL_MASK, XAXIDMA_DEVICE_TO_DMA);
    XAxiDma_IntrDisable(&dma, XAXIDMA_IRQ_ALL_MASK, XAXIDMA_DMA_TO_DEVICE);
    set_stage(3);

    power_ok = oe_power_init() == 0;
    res->power_rails = power_ok ? (u32)oe_power_rails() : 0;
    if (!power_ok) printf("no power sensor (addr 0x%02x step %d)\n", oe_power_err_addr, oe_power_err_step);
    else printf("power: %d rails\n", oe_power_rails());

    // idle power
    set_stage(4);
    u64 until = timer_count() + hz * idle_ms / 1000, next = 0;
    while (timer_count() < until) {
        if (timer_count() >= next) { sample(OE_PH_IDLE); next = timer_count() + hz * sample_ms / 1000; }
    }

    // correctness
    set_stage(5);
    u64 sum = 0, count = 0, out_bytes = 0;
    for (u32 r = 0; r < runs_req; r++) {
        memset((void *)OE_OUT_ADDR, 0xcc, blob->ref_bytes);
        Xil_DCacheFlushRange((UINTPTR)OE_OUT_ADDR, blob->ref_bytes);
        u64 t0 = timer_count();
        int st = infer(&out_bytes);
        u64 t1 = timer_count();
        if (st) {
            set_stage(st == -1 ? -1 : -2);
            finish(st == -1 ? OE_ST_TIMEOUT : OE_ST_AXI); return 1;
        }
        timing((t1 - t0) * 1000000000ULL / hz, &sum, &count);
        const u8 *out = (const u8 *)OE_OUT_ADDR;
        u32 errs = 0;
        for (u64 i = 0; i + 8 <= blob->ref_bytes; i += 8) {
            u64 g, x, m;
            memcpy(&g, out + i, 8); memcpy(&x, ref + i, 8); memcpy(&m, mask + i, 8);
            if ((g ^ x) & m) {
                if (!res->errors && !errs) { res->first_err_index = (u32)(i / 8); res->first_err_got = g; res->first_err_exp = x; }
                errs++;
            }
        }
        if (out_bytes != blob->ref_bytes) errs++;
        res->errors += errs;
        res->runs = r + 1;
        printf("run %lu: %lu ns, %lu errors\n", (unsigned long)r, (unsigned long)((t1 - t0) * 1000000000ULL / hz),
               (unsigned long)errs);
    }

    // power loop
    set_stage(6);
    u64 busy = 0, n = 0;
    u64 l0 = timer_count();
    until = l0 + hz * loop_ms / 1000;
    next = 0;
    while (timer_count() < until) {
        u64 t0 = timer_count();
        int st = infer(&out_bytes);
        u64 t1 = timer_count();
        if (st) { set_stage(st == -1 ? -1 : -2); finish(st == -1 ? OE_ST_TIMEOUT : OE_ST_AXI); return 1; }
        busy += t1 - t0; n++;
        timing((t1 - t0) * 1000000000ULL / hz, &sum, &count);
        if (t1 >= next) { sample(OE_PH_BUSY); next = timer_count() + hz * sample_ms / 1000; }
    }
    u64 l1 = timer_count();
    res->loop_inferences = n;
    res->loop_ns = (l1 - l0) * 1000000000ULL / hz;
    res->loop_busy_ns = busy * 1000000000ULL / hz;
    set_stage(7);
    finish(res->errors ? OE_ST_WRONG : OE_ST_OK);
    cleanup_platform();
    return 0;
}
