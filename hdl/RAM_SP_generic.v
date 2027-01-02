// This file is part of the OpenEye project.
// © Fachhochschule Dortmund – University of Applied Sciences and Arts (until 2025), Universität Duisburg-Essen (since 2025).
// SPDX-License-Identifier: SHL-2.1
// For more details, see the LICENSE file in the root directory of this project.

`timescale 1ns / 1ps

/// Module: RAM_SP_generic
///
/// Generic implementation of RAM_SP (registers, or what the synthesis tool infers). cen = 0
/// activates the memory: rdwen = 0 writes, rdwen = 1 reads. The read is registered (memout) and
/// kept until the next read; Pipelined = 1 adds an output register, so q follows a read after one
/// or two cycles. With WriteMaskWidth > 1 a word is split into WriteMaskWidth equal lanes and only
/// the lanes with wm = 1 are written. No reset.
///
/// Parameters:
///    AddrWidth      - Address width, 2^AddrWidth words
///    DataWidth      - Width of a word, a multiple of WriteMaskWidth
///    Pipelined      - 1: one more output register
///    WriteMaskWidth - Number of write lanes; 1: wm is ignored
///    CascadeHeight  - UltraRAM only: at most this many URAMs per cascade chain (0: tool default)
///    UltraRam       - 1: ram_style "ultra" (Xilinx UltraRAM, also for memories deeper than one
///                     URAM, which synthesis would otherwise put into block RAM because the cascade
///                     has no pipeline register); 0: the tool decides
///
/// Ports:
///    clk   - Clock
///    cen   - Enable, active low
///    rdwen - 1: read, 0: write
///    a     - Address
///    d     - Write data
///    q     - Read data
///    wm    - Write mask, one bit per lane
///

module RAM_SP_generic #(
    parameter AddrWidth = 12,
    parameter DataWidth = 8,
    parameter Pipelined = 0,
    parameter WriteMaskWidth = 1,
    parameter UltraRam = 0,
    parameter CascadeHeight = 0   // UltraRAM only: URAMs per cascade (0: the tool decides)
) (
    input  wire                 clk,
    input  wire                 cen,
    input  wire                 rdwen,
    input  wire [AddrWidth-1:0] a,
    input  wire [DataWidth-1:0] d,
    output reg  [DataWidth-1:0] q,
    input  wire [WriteMaskWidth-1:0] wm
);
  localparam Depth = 2 ** AddrWidth;
  localparam MaskWordWidth = DataWidth / WriteMaskWidth;

  (* ram_style = UltraRam ? "ultra" : "auto" *) reg [DataWidth-1:0] mem [0:Depth-1];
  reg [DataWidth-1:0] memout;

  generate
    if (Pipelined) begin : gen_pipelined
      always @(posedge clk) q <= memout;
    end else begin : gen_not_pipelined
      always @* q = memout;
    end
  endgenerate

  // Keep a single memory array. The lanes share address and clock; only the
  // write enables differ. Technology-specific implementations need matching
  // write-mask support to map this to one physical memory macro.
  // With CascadeHeight > 0 the UltraRAM cascade is split into chains of at most
  // CascadeHeight URAMs (Vivado attribute cascade_height): a long cascade limits
  // the clock, the chains are joined by LUT multiplexers. Both branches hold the
  // same memory, only the attribute differs; the simulation and the testbench use
  // the memory mem of the module (CascadeHeight 0).
  genvar lane;
  generate
    if ((UltraRam != 0) && (CascadeHeight > 0)) begin : gen_uram_cascade
      (* ram_style = "ultra", cascade_height = CascadeHeight *) reg [DataWidth-1:0] mem_c [0:Depth-1];
      for (lane = 0; lane < WriteMaskWidth; lane = lane + 1) begin : gen_write_lane
        always @(posedge clk) begin
          if (!cen && !rdwen && ((WriteMaskWidth == 1) || wm[lane])) begin
            mem_c[a][lane*MaskWordWidth+:MaskWordWidth] <= d[lane*MaskWordWidth+:MaskWordWidth];
          end
        end
      end
      always @(posedge clk) begin
        if (!cen && rdwen) begin
          memout <= mem_c[a];
        end
      end
    end else begin : gen_mem
      for (lane = 0; lane < WriteMaskWidth; lane = lane + 1) begin : gen_write_lane
        always @(posedge clk) begin
          if (!cen && !rdwen && ((WriteMaskWidth == 1) || wm[lane])) begin
            mem[a][lane*MaskWordWidth+:MaskWordWidth] <= d[lane*MaskWordWidth+:MaskWordWidth];
          end
        end
      end
      always @(posedge clk) begin
        if (!cen && rdwen) begin
          memout <= mem[a];
        end
      end
    end
  endgenerate

endmodule
