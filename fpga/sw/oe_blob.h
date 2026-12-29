// This file is part of the OpenEye project.
// SPDX-License-Identifier: SHL-2.1
// For more details, see the LICENSE file in the root directory of this project.
//
// Stream blob of a whole net for the board bench app (oe_bench.c), written by make_stream_blob.py.
// Little endian, all offsets from the start of the blob, data aligned to 64 bytes.
//
//   oe_blob_header | oe_blob_transfer[n_transfers] | input streams | references and masks
//
// Every transmission of every layer is one transfer. A transfer with rx_len > 0 returns rx_len
// bytes (quantized results for the host: an intermediate layer whose results do not fit on the
// chip, or the last layer); ref_off points to rx_len reference bytes followed by rx_len mask bytes
// (0xff: compare, 0x00: undefined byte). The host-side conversion of these results into the input
// stream of the next layer is not done on the board: the blob holds that stream, built from the
// reference, which is identical if the results are correct (the FPGA testbench checks this).
#ifndef OE_BLOB_H
#define OE_BLOB_H

#include "xil_types.h"

#define OE_BLOB_MAGIC 0x4c42454fu  // "OEBL"
#define OE_BLOB_VERSION 1u

typedef struct {
    u32 magic;
    u32 version;
    u32 n_transfers;
    u32 n_layers;
    u64 total_tx;        // bytes sent per inference
    u64 total_rx;        // bytes received per inference
    u64 table_off;       // oe_blob_transfer[n_transfers]
    u64 blob_size;
    char net[64];        // description, zero terminated
} oe_blob_header;

typedef struct {
    u64 tx_off;
    u64 ref_off;         // reference, then mask (rx_len bytes each); 0 if rx_len == 0
    u32 tx_len;
    u32 rx_len;
    u16 layer;           // index in the net (hardware layers)
    u16 part;            // transmission of the layer
    u32 flags;           // bit 0: last transfer of the layer
} oe_blob_transfer;

#endif
