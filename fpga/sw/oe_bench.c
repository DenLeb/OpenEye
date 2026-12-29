// This file is part of the OpenEye project.
// SPDX-License-Identifier: SHL-2.1
// For more details, see the LICENSE file in the root directory of this project.
//
// Board benchmark of a whole net (bare metal, Zynq UltraScale+). The DMA streams of all layers
// come as one blob (oe_blob.h, make_stream_blob.py) that the debugger loads into DDR at
// OE_BLOB_ADDR, or compressed with lz4 at OE_BLOBZ_ADDR (unpacked to OE_BLOB_ADDR first). The app plays every transfer in order; transfers with results for the host receive
// them into their own place of the receive area, which is compared with the reference after each
// inference (outside the timing). Then it measures the power (KV260, oe_power.h) while the net
// runs in a loop.
//
// Results for the debugger (DDR only, never read PL addresses over JTAG): oe_stage, oe_runs_done,
// oe_total_errors, oe_t_*_us, oe_p_*_mw; progress: oe_cur_transfer.
#include <stdio.h>
#include <string.h>

#include "platform.h"
#include "xaxidma.h"
#include "xil_cache.h"
#include "xparameters.h"

#include "oe_safety.h"
#include "oe_blob.h"
#include "oe_lz4.h"

#ifndef OE_BLOB_ADDR
#define OE_BLOB_ADDR 0x10000000UL
#endif
#ifndef OE_BLOBZ_ADDR
#define OE_BLOBZ_ADDR 0x50000000UL  // compressed blob (lz4 frame), up to the end of DDR 0x7ff00000
#endif
#define OE_BLOB_MAX (OE_BLOBZ_ADDR - OE_BLOB_ADDR)
#ifndef OE_RX_ADDR
#define OE_RX_ADDR 0x04000000UL   // receive area, up to the blob
#endif
#ifndef OE_RUNS
#define OE_RUNS 5                 // checked and timed inferences
#endif
#ifndef OE_DMA_TIMEOUT_MS
#define OE_DMA_TIMEOUT_MS 10000   // a layer of a large net may keep the input stalled for long
#endif
#ifndef OE_MAX_LAYERS
#define OE_MAX_LAYERS 256
#endif

static inline u64 timer_count(void) { u64 v; __asm__ volatile("isb; mrs %0, cntpct_el0" : "=r"(v)); return v; }
static inline u64 timer_freq(void) { u64 v; __asm__ volatile("mrs %0, cntfrq_el0" : "=r"(v)); return v; }

#include "oe_power.h"

// 1 started, 2 DMA configured, 3 running, 5 power loop, 4 done;
// -1/-2 DMA timeout MM2S/S2MM, -3 DMA setup, -4 bad blob, -5 receive area too small, -6 transfer error
volatile int oe_stage = 0;
volatile int oe_runs_done = 0;
volatile int oe_total_errors = 0;
volatile int oe_cur_transfer = -1;
volatile u64 oe_t_min_us = 0, oe_t_max_us = 0, oe_t_avg_us = 0;

static XAxiDma dma;
static u64 layer_ticks[OE_MAX_LAYERS];
static u64 layer_tx[OE_MAX_LAYERS];
static u32 layer_xfers[OE_MAX_LAYERS];

static int dma_wait(int dir) {
    u64 until = timer_count() + timer_freq() * OE_DMA_TIMEOUT_MS / 1000;
    while (XAxiDma_Busy(&dma, dir)) {
        power_poll();
        if (timer_count() > until) {
            printf("DMA timeout (%s) in transfer %d\n", dir == XAXIDMA_DMA_TO_DEVICE ? "MM2S" : "S2MM", oe_cur_transfer);
            oe_stage = dir == XAXIDMA_DMA_TO_DEVICE ? -1 : -2;
            return XST_FAILURE;
        }
    }
    return XST_SUCCESS;
}

// One transfer of the blob: receive first (if any), then send the stream in pieces of at most the
// DMA length register (the accelerator ignores tlast on its input).
static int play_transfer(const u8 *blob, const oe_blob_transfer *t, u8 *rx, u32 max_len) {
    if (t->rx_len) {
        Xil_DCacheInvalidateRange((UINTPTR)rx, t->rx_len);
        if (XAxiDma_SimpleTransfer(&dma, (UINTPTR)rx, t->rx_len, XAXIDMA_DEVICE_TO_DMA) != XST_SUCCESS) {
            printf("RX start failed (transfer %d, %u bytes)\n", oe_cur_transfer, (unsigned)t->rx_len);
            oe_stage = -6;
            return XST_FAILURE;
        }
    }
    const u8 *p = blob + t->tx_off;
    for (u32 left = t->tx_len; left;) {
        u32 n = left < max_len ? left : max_len;
        if (XAxiDma_SimpleTransfer(&dma, (UINTPTR)p, n, XAXIDMA_DMA_TO_DEVICE) != XST_SUCCESS) {
            printf("TX start failed (transfer %d)\n", oe_cur_transfer);
            oe_stage = -6;
            return XST_FAILURE;
        }
        if (dma_wait(XAXIDMA_DMA_TO_DEVICE) != XST_SUCCESS) return XST_FAILURE;
        p += n;
        left -= n;
    }
    if (t->rx_len && dma_wait(XAXIDMA_DEVICE_TO_DMA) != XST_SUCCESS) return XST_FAILURE;
    return XST_SUCCESS;
}

static int inference(const u8 *blob, const oe_blob_header *h, u32 max_len, int per_layer) {
    const oe_blob_transfer *tab = (const oe_blob_transfer *)(blob + h->table_off);
    u8 *rx = (u8 *)OE_RX_ADDR;
    u64 t_layer = timer_count();
    for (u32 i = 0; i < h->n_transfers; i++) {
        oe_cur_transfer = i;
        if (play_transfer(blob, &tab[i], rx, max_len) != XST_SUCCESS) return XST_FAILURE;
        rx += tab[i].rx_len;
        if (per_layer && (tab[i].flags & 1) && tab[i].layer < OE_MAX_LAYERS) {
            u64 now = timer_count();
            layer_ticks[tab[i].layer] += now - t_layer;
            t_layer = now;
        }
    }
    return XST_SUCCESS;
}

static int compare(const u8 *blob, const oe_blob_header *h, int verbose) {
    const oe_blob_transfer *tab = (const oe_blob_transfer *)(blob + h->table_off);
    const u8 *rx = (const u8 *)OE_RX_ADDR;
    int errors = 0;
    Xil_DCacheInvalidateRange((UINTPTR)rx, h->total_rx);
    for (u32 i = 0; i < h->n_transfers; i++) {
        const oe_blob_transfer *t = &tab[i];
        const u8 *ref = blob + t->ref_off, *mask = ref + t->rx_len;
        int e = 0;
        for (u32 k = 0; k < t->rx_len; k++) {
            if ((rx[k] ^ ref[k]) & mask[k]) {
                if (verbose && e < 4) printf("  layer %u part %u byte %u: %02x / %02x\n", t->layer, t->part, (unsigned)k, rx[k], ref[k]);
                e++;
            }
        }
        if (verbose && e) printf("  layer %u part %u: %d of %u bytes wrong\n", t->layer, t->part, e, (unsigned)t->rx_len);
        errors += e;
        rx += t->rx_len;
    }
    return errors;
}

int main(void) {
    init_platform();
    oe_enable_axi_timeout();
    setvbuf(stdout, NULL, _IONBF, 0);
    oe_stage = 1;
    puts("--- OpenEye bench start ---");

    const u8 *z = (const u8 *)OE_BLOBZ_ADDR;
    if (oe_lz4_u32(z) == OE_LZ4_MAGIC) {
        // The frame ends with its end mark, so the decoder needs only an upper bound of its size.
        u64 t0 = timer_count();
        long n = oe_lz4_frame(z, 0x7ff00000UL - OE_BLOBZ_ADDR, (u8 *)OE_BLOB_ADDR, OE_BLOB_MAX);
        if (n < 0) {
            puts("lz4: bad frame");
            oe_stage = -4;
            return 1;
        }
        printf("lz4: %ld bytes unpacked in %lu ms\n", n, (unsigned long)((timer_count() - t0) * 1000 / timer_freq()));
        *(volatile u32 *)z = 0;  // not again after a restart without a new download
    }
    const u8 *blob = (const u8 *)OE_BLOB_ADDR;
    const oe_blob_header *h = (const oe_blob_header *)blob;
    if (h->magic != OE_BLOB_MAGIC || h->version != OE_BLOB_VERSION) {
        printf("no blob at 0x%lx (magic 0x%08x version %u)\n", (unsigned long)OE_BLOB_ADDR, (unsigned)h->magic, (unsigned)h->version);
        oe_stage = -4;
        return 1;
    }
    if (OE_RX_ADDR + h->total_rx > OE_BLOB_ADDR) {
        printf("receive area too small: %lu bytes\n", (unsigned long)h->total_rx);
        oe_stage = -5;
        return 1;
    }
    printf("blob: %.63s\n%u layers, %u transfers, %lu bytes in, %lu bytes back, %lu bytes\n", h->net,
           (unsigned)h->n_layers, (unsigned)h->n_transfers, (unsigned long)h->total_tx, (unsigned long)h->total_rx,
           (unsigned long)h->blob_size);
    // The debugger wrote the blob to DDR past the caches; the app never writes it, so no flush per transfer.
    Xil_DCacheFlush();

    XAxiDma_Config *cfg = XAxiDma_LookupConfig(XPAR_XAXIDMA_0_BASEADDR);
    if (!cfg || XAxiDma_CfgInitialize(&dma, cfg) != XST_SUCCESS || XAxiDma_HasSg(&dma) || oe_axi_timeouts()) {
        printf("DMA setup failed (AXI timeouts 0x%lx)\n", (unsigned long)oe_axi_timeouts());
        oe_stage = -3;
        return 1;
    }
    XAxiDma_IntrDisable(&dma, XAXIDMA_IRQ_ALL_MASK, XAXIDMA_DEVICE_TO_DMA);
    XAxiDma_IntrDisable(&dma, XAXIDMA_IRQ_ALL_MASK, XAXIDMA_DMA_TO_DEVICE);
    u32 max_len = dma.TxBdRing.MaxTransferLen & ~63u;
    const oe_blob_transfer *tab = (const oe_blob_transfer *)(blob + h->table_off);
    for (u32 i = 0; i < h->n_transfers; i++) {
        if (tab[i].rx_len > (dma.RxBdRing[0].MaxTransferLen & ~7u)) {
            printf("transfer %u returns %u bytes, more than the DMA length register allows\n", (unsigned)i, (unsigned)tab[i].rx_len);
            oe_stage = -5;
            return 1;
        }
        if (tab[i].layer < OE_MAX_LAYERS) { layer_tx[tab[i].layer] += tab[i].tx_len; layer_xfers[tab[i].layer]++; }
    }
    oe_stage = 2;

    oe_stage = 3;
    u64 sum = 0, tmin = ~0ULL, tmax = 0;
    for (int r = 0; r < OE_RUNS; r++) {
        memset((void *)OE_RX_ADDR, 0xcc, h->total_rx);
        Xil_DCacheFlushRange((UINTPTR)OE_RX_ADDR, h->total_rx);
        u64 t0 = timer_count();
        if (inference(blob, h, max_len, 1) != XST_SUCCESS) return 1;
        u64 t = timer_count() - t0;
        int e = compare(blob, h, r == 0 || oe_total_errors == 0);
        oe_total_errors += e;
        oe_runs_done = r + 1;
        sum += t; if (t < tmin) tmin = t; if (t > tmax) tmax = t;
        printf("run %d: %lu us, %d errors\n", r, (unsigned long)(t * 1000000 / timer_freq()), e);
    }
    u64 f = timer_freq();
    oe_t_min_us = tmin * 1000000 / f; oe_t_max_us = tmax * 1000000 / f; oe_t_avg_us = sum * 1000000 / f / OE_RUNS;
    printf("RUNTIME min %lu avg %lu max %lu us\n", (unsigned long)oe_t_min_us, (unsigned long)oe_t_avg_us, (unsigned long)oe_t_max_us);
    puts("LAYERS layer transfers bytes_in avg_us");
    for (u32 l = 0; l < h->n_layers && l < OE_MAX_LAYERS; l++)
        printf("LAYER %u %u %lu %lu\n", (unsigned)l, (unsigned)layer_xfers[l], (unsigned long)layer_tx[l],
               (unsigned long)(layer_ticks[l] * 1000000 / f / OE_RUNS));

    // energy: idle power, the net in a loop (at least 3 inferences), idle power again
    power_init();
    if (power_ok && oe_total_errors == 0) {
        oe_stage = 5;
        oe_p_idle_mw = power_idle_rails(OE_POWER_IDLE_MS, oe_rail_idle_mw);
        power_start();
        u64 t0 = timer_count(), until = t0 + f * OE_POWER_LOOP_MS / 1000;
        int runs = 0, errs = 0;
        while (timer_count() < until || runs < 3) {
            if (inference(blob, h, max_len, 0) != XST_SUCCESS) return 1;
            runs++;
            if ((runs & 15) == 1) errs += compare(blob, h, 0) != 0;
        }
        u64 t1 = timer_count();
        int busy = power_stop_rails(oe_rail_busy_mw);
        u32 ns = power_n;
        oe_loop_runs = runs; oe_loop_errors = errs; oe_p_busy_mw = busy;
        oe_loop_us = (t1 - t0) * 1000000 / f;
        oe_p_idle2_mw = power_idle_rails(OE_POWER_IDLE_MS, oe_rail_idle2_mw);
        double t_inf = (double)oe_loop_us / runs;
        double p_idle = 0.5 * (oe_p_idle_mw + oe_p_idle2_mw);
        printf("POWER idle %d mW idle2 %d mW busy %d mW (%lu samples) loop %d runs %d checked-bad in %lu us: %.1f us/inf\n",
               oe_p_idle_mw, oe_p_idle2_mw, busy, (unsigned long)ns, runs, errs, (unsigned long)oe_loop_us, t_inf);
        printf("ENERGY total %.1f uJ/inf dynamic %.1f uJ/inf (busy-idle %.0f mW)\n",
               busy * t_inf * 1e-3, (busy - p_idle) * t_inf * 1e-3, busy - p_idle);
        if (pmbus_ok)   // ZCU104: every regulator rail (VOUT x IOUT)
            for (int i = 0; i < OE_RAILS; i++)
                printf("RAIL 0x%02x/%d %d mV: idle %d busy %d idle2 %d mW\n", rail_addr[i], rail_page[i], oe_rail_mv[i],
                       oe_rail_idle_mw[i], oe_rail_busy_mw[i], oe_rail_idle2_mw[i]);
    }
#ifdef XPAR_XIICPS_0_BASEADDR
    pmbus_restore();
#endif

    oe_stage = 4;
    printf("AXI timeouts HPM0/1: 0x%lx\n", (unsigned long)oe_axi_timeouts());
    puts("--- OpenEye bench end ---");
    cleanup_platform();
    return 0;
}
