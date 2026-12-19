// This file is part of the OpenEye project.
// SPDX-License-Identifier: SHL-2.1
// Stream blob written by dse/openeye_dse/streams.py (build_blob), loaded by xsdb to OE_BLOB_ADDR.
#ifndef OE_BLOB_H
#define OE_BLOB_H
#include "xil_types.h"

#define OE_BLOB_MAGIC   0x4C42454FU   // 'OEBL'
#define OE_BLOB_VERSION 1U

typedef struct {
    u32 magic, version, n_transfers, flags;
    u64 total_bytes, ref_offset, ref_bytes, mask_offset;   // mask: 0xFF = byte defined
    u8  reserved[64 - 48];
} oe_blob_header_t;

typedef struct {
    u64 offset;    // from the start of the blob
    u64 length;    // bytes sent to OpenEye
    u64 out_len;   // bytes read back while this transfer runs (0: none)
    u64 reserved;
} oe_blob_entry_t;

#endif
