// This file is part of the OpenEye project.
// SPDX-License-Identifier: SHL-2.1
// For more details, see the LICENSE file in the root directory of this project.
//
// LZ4 frame decoder for the board bench app (bare metal, no allocation). Loading a stream blob over
// JTAG takes about 3 s per MB, the streams compress about 10x (lz4 -9), so the debugger loads the
// compressed file and the app unpacks it in DDR. Reads frames of the lz4 command line tool:
// linked or independent blocks, optional content size, block and content checksums (not checked).
#ifndef OE_LZ4_H
#define OE_LZ4_H

#include <string.h>
#include "xil_types.h"

#define OE_LZ4_MAGIC 0x184D2204u

static inline u32 oe_lz4_u32(const u8 *p) { return p[0] | (p[1] << 8) | (p[2] << 16) | ((u32)p[3] << 24); }

// Decode one block into dst (the output so far lies in front of dst, matches may reach into it).
// Returns the end of the output, or 0 on an error.
static u8 *oe_lz4_block(const u8 *src, u32 len, u8 *dst, u8 *dst_end) {
    const u8 *end = src + len;
    while (src < end) {
        u32 token = *src++;
        u32 lit = token >> 4;
        if (lit == 15) { u32 b; do { b = *src++; lit += b; } while (b == 255 && src < end); }
        if (src + lit > end || dst + lit > dst_end) return 0;
        memcpy(dst, src, lit);
        src += lit;
        dst += lit;
        if (src >= end) break;  // the last sequence has no match
        u32 offset = src[0] | (src[1] << 8);
        src += 2;
        if (offset == 0) return 0;
        u32 mlen = (token & 15) + 4;
        if ((token & 15) == 15) { u32 b; do { b = *src++; mlen += b; } while (b == 255 && src < end); }
        if (dst + mlen > dst_end) return 0;
        const u8 *m = dst - offset;
        if (offset >= 8) {
            u8 *stop = dst + mlen;
            while (dst + 8 <= stop) { memcpy(dst, m, 8); dst += 8; m += 8; }
            while (dst < stop) *dst++ = *m++;
        } else {
            for (u32 i = 0; i < mlen; i++) *dst++ = *m++;
        }
    }
    return dst;
}

// Decode a whole frame. Returns the number of bytes written, or -1 on an error.
static long oe_lz4_frame(const u8 *src, u32 src_len, u8 *dst, u64 dst_cap) {
    const u8 *end = src + src_len;
    if (src_len < 7 || oe_lz4_u32(src) != OE_LZ4_MAGIC) return -1;
    u8 flg = src[4];
    if ((flg >> 6) != 1 || (flg & 1)) return -1;  // version 01, no dictionary
    int block_checksum = flg & 0x10, content_size = flg & 0x08, content_checksum = flg & 0x04;
    src += 6 + (content_size ? 8 : 0) + 1;         // magic, FLG, BD, [content size], HC
    u8 *out = dst, *out_end = dst + dst_cap;
    while (src + 4 <= end) {
        u32 size = oe_lz4_u32(src);
        src += 4;
        if (size == 0) break;                      // end mark
        u32 n = size & 0x7fffffffu;
        if (src + n > end) return -1;
        if (size & 0x80000000u) {                  // stored without compression
            if (out + n > out_end) return -1;
            memcpy(out, src, n);
            out += n;
        } else if (!(out = oe_lz4_block(src, n, out, out_end))) {
            return -1;
        }
        src += n + (block_checksum ? 4 : 0);
    }
    (void)content_checksum;
    return (long)(out - dst);
}

#endif
