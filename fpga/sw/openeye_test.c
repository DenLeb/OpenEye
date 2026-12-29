#include <stdio.h>
#include <stdlib.h>

#include "platform.h"
#include "xaxidma.h"
#include "xparameters.h"
#include "xbasic_types.h"

#include "oe_safety.h"
#include "dma_stream.h"
#include "dma_stream_out.h"

// Headers from generate_dma_header.py --plan read back every transmission of the last layer
// (tiles) and mark undefined bytes; older headers have one output transfer and no mask.
#ifdef DMA_OUTPUT_PARTS
#define OUT_PARTS DMA_OUTPUT_PARTS
#define OUT_PART_LEN(k) dma_output_part_lengths[k]
#define OUT_MASK(i) dma_output_mask[i]
#else
#define OUT_PARTS 1
#define OUT_PART_LEN(k) dma_output_length
#define OUT_MASK(i) 0xff
#endif

void memdump(u8 *ptr, u16 length) {
    printf("mem @ %08lx:", (u64) ptr);
    for (int i = 0; i < length; i++) {
        if (i % 16 == 0) {
            puts("");
            printf("%08lx ", (u64) ptr+i);
        }

        if (ptr[i] == 0) {
            printf("\033[38;5;247m%02x \033[0m", ptr[i]);
        } else {
            printf("%02x ", ptr[i]);
        }
    }
    puts("");
    puts("#########################");
}

int configure_dma(UINTPTR axi_dma_id, XAxiDma *axi_dma) {
    XAxiDma_Config *axi_dma_cfg;
    axi_dma_cfg = XAxiDma_LookupConfig(axi_dma_id);
    if (!axi_dma_cfg) {
        printf("No config found for %lx\n", axi_dma_id);
        return 1;
    }

    int status = XAxiDma_CfgInitialize(axi_dma, axi_dma_cfg);
    if (status != XST_SUCCESS) {
        printf("Initialization failed for %lx with status %d \n", axi_dma_id, status);
        return 1;
    }

    if(XAxiDma_HasSg(axi_dma)){
        printf("Device configured as SG mode\n");
        return 1;
    }

    // disable interrupts -> using polling mode
    XAxiDma_IntrDisable(axi_dma, XAXIDMA_IRQ_ALL_MASK, XAXIDMA_DEVICE_TO_DMA);
    XAxiDma_IntrDisable(axi_dma, XAXIDMA_IRQ_ALL_MASK, XAXIDMA_DMA_TO_DEVICE);

    return 0;
}

// ARM generic timer (xtime_l.h is missing in the SDT BSP)
static inline u64 timer_count(void) { u64 v; __asm__ volatile("isb; mrs %0, cntpct_el0" : "=r"(v)); return v; }
static inline u64 timer_freq(void) { u64 v; __asm__ volatile("mrs %0, cntfrq_el0" : "=r"(v)); return v; }

// Progress for the debugger (xsdb reads it from DDR, never from the PL):
// 1 started, 2 DMA configured, 3 running, 4 done, negative: DMA timeout
volatile int oe_stage = 0;

// Wait for the DMA with a timeout, so a dead PL does not keep the CPU in a
// loop of register reads. After a timeout the app makes no PL access anymore.
#ifndef OE_DMA_TIMEOUT_MS
#define OE_DMA_TIMEOUT_MS 200
#endif
static int dma_wait(XAxiDma *axi_dma, int dir) {
    u64 until = timer_count() + timer_freq() * OE_DMA_TIMEOUT_MS / 1000;
    while (XAxiDma_Busy(axi_dma, dir)) {
        if (timer_count() > until) {
            printf("DMA timeout (%s)\n", dir == XAXIDMA_DMA_TO_DEVICE ? "MM2S" : "S2MM");
            oe_stage = dir == XAXIDMA_DMA_TO_DEVICE ? -1 : -2;
            return XST_FAILURE;
        }
    }
    return XST_SUCCESS;
}

int axi_dma_w_transfer(XAxiDma *axi_dma, u8 *tx_data, u32 length) {
    int status;
    Xil_DCacheFlushRange((UINTPTR)tx_data, length);

    // start DMA write transfer
    status = XAxiDma_SimpleTransfer(axi_dma,(UINTPTR) tx_data, length, XAXIDMA_DMA_TO_DEVICE);
    if (status != XST_SUCCESS) {
        printf("Failed TX\r\n");
        return XST_FAILURE;
    }

    // wait for write transfer
    return dma_wait(axi_dma, XAXIDMA_DMA_TO_DEVICE);
}

int axi_dma_rw_transfer(XAxiDma *axi_dma, u8 *tx_data, u8 *rx_data, u32 length, u32 rx_length) {
    int status;
    Xil_DCacheFlushRange((UINTPTR)tx_data, length);
    Xil_DCacheFlushRange((UINTPTR)rx_data, rx_length);

    // start DMA read transfer
    status = XAxiDma_SimpleTransfer(axi_dma,(UINTPTR) rx_data, rx_length, XAXIDMA_DEVICE_TO_DMA);
    if (status != XST_SUCCESS) {
        printf("Failed RX %d\r\n", status);
        return XST_FAILURE;
    }

    // start DMA write transfer
    status = XAxiDma_SimpleTransfer(axi_dma,(UINTPTR) tx_data, length, XAXIDMA_DMA_TO_DEVICE);
    if (status != XST_SUCCESS) {
        printf("Failed TX\r\n");
        return XST_FAILURE;
    }

    // wait for write and read transfer
    if (dma_wait(axi_dma, XAXIDMA_DMA_TO_DEVICE) != XST_SUCCESS) return XST_FAILURE;
    if (dma_wait(axi_dma, XAXIDMA_DEVICE_TO_DMA) != XST_SUCCESS) return XST_FAILURE;

    Xil_DCacheFlushRange((UINTPTR)rx_data, length);

    return XST_SUCCESS;
}

// Results for the debugger (xsdb: mrd &oe_runs_done) when no UART is connected
volatile int oe_runs_done = 0;
volatile int oe_total_errors = 0;

// Receive buffer of the DMA, aligned to the cache lines
static u8 dma_output_buffer[0x100000] __attribute__((aligned(64)));

// Pause after each layer but the last (0: none). Only needed for bitstreams
// before the DMA handshake fix of OpenEye_FPGA (IP 1.1): they lose or repeat a
// word when the next stream arrives while ready_dma_o changes (2000 is enough).
#ifndef OE_LAYER_GAP_US
#define OE_LAYER_GAP_US 0
#endif

int main() {
    int status;
    int error;
    XAxiDma axi_dma_rw;

    init_platform();
    oe_enable_axi_timeout();
    oe_stage = 1;

    // disable stdout buffering
    setvbuf(stdout, NULL, _IONBF, 0);

    // initialize DMA device
#ifdef SDT
    status = configure_dma(XPAR_XAXIDMA_0_BASEADDR, &axi_dma_rw);
#else
    status = configure_dma(XPAR_AXIDMA_0_DEVICE_ID, &axi_dma_rw);
#endif
    if (status || oe_axi_timeouts()) {
        printf("DMA setup failed (status %d, AXI timeouts 0x%lx)\n", status, (unsigned long)oe_axi_timeouts());
        oe_stage = -3;
        return 1;
    }
    oe_stage = 2;

    // output buffer: static, the heap of the linker script (0x2000) is too small
    u8 *data_dma_o = dma_output_buffer;

    puts("--- OpenEye Test Start ---");
    oe_stage = 3;
    for (int i = 0; i < 10; i++) {
        printf("started run %d\n", i);

        // overwrite output buffer, when testing multiple runs
        memset(data_dma_o, 0xcc, dma_output_length);

        // write the streams of all transfers without output
        u64 t0 = timer_count();
        int idx = 0;
        for (int j = 0; j < n_layers - OUT_PARTS; j++) {
            status = axi_dma_w_transfer(&axi_dma_rw, &dma_input_stream[idx], dma_input_stream_lengths[j]);
            if (status != XST_SUCCESS) {
                printf("failed write of layer %d\n", j);
                return status;
            }
            idx += dma_input_stream_lengths[j];
            if (OE_LAYER_GAP_US) {
                u64 until = timer_count() + timer_freq() * OE_LAYER_GAP_US / 1000000;
                while (timer_count() < until);
            }
        }

        // write the transfers of the last layer and retrieve their results
        int out = 0;
        for (int k = 0; k < OUT_PARTS; k++) {
            int j = n_layers - OUT_PARTS + k;
            status = axi_dma_rw_transfer(&axi_dma_rw, &dma_input_stream[idx], data_dma_o + out,
                                         dma_input_stream_lengths[j], OUT_PART_LEN(k));
            if (status != XST_SUCCESS) {
                printf("failed read/write of output transfer %d\n", k);
                return status;
            }
            idx += dma_input_stream_lengths[j];
            out += OUT_PART_LEN(k);
        }
        u64 t1 = timer_count();
        printf("run time %lu us (%d transfers)\n", (unsigned long)((t1 - t0) * 1000000 / timer_freq()), n_layers);

        // compare results with reference stream (bytes outside the mask are undefined)
        Xil_DCacheInvalidateRange((UINTPTR)data_dma_o, dma_output_length);
        printf("checking %d bytes in %d transfers\n", dma_output_length, OUT_PARTS);
        error = 0;
        for (int i = 0; i < dma_output_length; i++) {
            if ((data_dma_o[i] ^ dma_output_reference[i]) & OUT_MASK(i)) {
                error += 1;
                if (error < 10) {
                    printf("error at byte %d: %02x / %02x\n", i, data_dma_o[i], dma_output_reference[i]);
                }
            }
        }
        oe_total_errors += error;
        oe_runs_done = i + 1;
        if (error == 0) {
            puts("\033[38;5;10mOK\033[0m");
        } else {
            printf("\033[38;5;9mBAD - %d errors\033[0m\n", error);
        }
    }

    oe_stage = 4;
    printf("AXI timeouts HPM0/1: 0x%lx\n", (unsigned long)oe_axi_timeouts());
    puts("--- OpenEye Test End ---");
    cleanup_platform();
    return 0;
}
