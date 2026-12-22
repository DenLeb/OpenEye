// This file is part of the OpenEye project.
// © Fachhochschule Dortmund – University of Applied Sciences and Arts (until 2025), Universität Duisburg-Essen (since 2025).
// SPDX-License-Identifier: SHL-2.1
// For more details, see the LICENSE file in the root directory of this project.

`timescale 1ns / 1ps

/// Module: global_pooling_unit
///
/// Global average pooling of the quantized results of a layer, behind the residual add and in front
/// of the activation buffer / DMA output (OpenEye_FPGA.v).
///
/// The input has the layout of the activation buffer: filter pair, y, x, filter within the pair,
/// without gaps. One word holds two pixels (PIXEL_WIDTH: two filters each), so all pixels of a filter
/// pair arrive one after the other and two sums (one per filter) are enough. A filter pair may end in
/// the middle of a word, then the next one starts there. Per filter:
///   result = sat((sum * mult_i + 2^(shift_i - 1)) >>> shift_i)   (rounded, signed DATA_WIDTH)
/// The host chooses mult_i / 2^shift_i close to 1 / pixels (TFLite MEAN with the same scale in and out).
///   Stage 1: sums of the filter pair; at its last pixel the sums go to stage 2
///   Stage 2: product with mult_i plus the rounding constant
///   Stage 3: shift and saturation
///   Stage 4: two results (two filter pairs) are joined to one output word
/// The output has the layout of a 1x1 feature map. flush_i = 1 (no more input) sends a single
/// remaining result, filled with zeros. en_i = 0 holds all stages.
///
/// Parameters:
///    DATA_WIDTH   - Width of one value
///    PIXELS_WIDTH - Width of pixels_last_i
///    MULT_WIDTH   - Width of mult_i (unsigned)
///    SHIFT_WIDTH  - Width of shift_i
///
/// Ports:
///    clk_i         - Clock
///    rst_n         - Asynchronous reset, active low
///    clear_i       - New layer or tile
///    en_i          - 0: hold all stages
///    pixels_last_i - Pixels of a filter map (x * y) - 1, at least 1
///    mult_i        - Factor of the sums (unsigned)
///    shift_i       - Arithmetic right shift after the multiplication
///    valid_i       - data_i is valid
///    data_i        - Two pixels of two filters each
///    flush_i       - No more input: send a remaining single result
///    valid_o       - data_o is valid
///    data_o        - The results of two filter pairs
///    busy_o        - Results are still on their way
///
module global_pooling_unit #(
    parameter DATA_WIDTH   = 8,
    parameter PIXELS_WIDTH = 20,
    parameter MULT_WIDTH   = 16,
    parameter SHIFT_WIDTH  = 6
) (
    input  wire                    clk_i,
    input  wire                    rst_n,    // asynchronous, active-low reset
    input  wire                    clear_i,  // new layer or tile
    input  wire                    en_i,     // 0: hold all stages

    input  wire [PIXELS_WIDTH-1:0] pixels_last_i,
    input  wire [  MULT_WIDTH-1:0] mult_i,
    input  wire [ SHIFT_WIDTH-1:0] shift_i,

    input  wire                    valid_i,
    input  wire [4*DATA_WIDTH-1:0] data_i,
    input  wire                    flush_i,

    output reg                     valid_o,
    output reg  [4*DATA_WIDTH-1:0] data_o,
    output wire                    busy_o    // results are still on their way
);
  localparam PIXEL_WIDTH = 2 * DATA_WIDTH;
  localparam SUM_WIDTH   = DATA_WIDTH + PIXELS_WIDTH;    // sum of up to 2^PIXELS_WIDTH values
  localparam PROD_WIDTH  = SUM_WIDTH + MULT_WIDTH + 1;   // mult_i is unsigned: one bit more

  // Value i (0 to 3) of the input word, sign-extended to the width of the sums
  function signed [SUM_WIDTH-1:0] value(input [4*DATA_WIDTH-1:0] word, input integer i);
    value = $signed({{(SUM_WIDTH-DATA_WIDTH){word[i*DATA_WIDTH+DATA_WIDTH-1]}}, word[i*DATA_WIDTH+:DATA_WIDTH]});
  endfunction

  // -----------------------------------------------------------------------
  // Stage 1: pixel 0 of the word is pixel pos of the filter pair, pixel 1 follows (maybe in the next pair)
  // -----------------------------------------------------------------------
  localparam [PIXELS_WIDTH-1:0] PIXELS_TWO = 2;         // two pixels per word
  reg  [PIXELS_WIDTH-1:0] pos;
  reg  signed [SUM_WIDTH-1:0] sum_0, sum_1;               // sums of the filters of the current pair
  reg                         done_valid;
  reg  signed [SUM_WIDTH-1:0] done_0, done_1;             // sums of a complete pair

  wire end_0 = pos == pixels_last_i;                      // pixel 0 ends the pair
  wire end_1 = pos == pixels_last_i - 1'b1;               // pixel 1 ends the pair
  wire signed [SUM_WIDTH-1:0] with_0_0 = sum_0 + value(data_i, 0);
  wire signed [SUM_WIDTH-1:0] with_0_1 = sum_1 + value(data_i, 1);

  always @(posedge clk_i or negedge rst_n) begin
    if (!rst_n) begin
      pos        <= 0;
      sum_0      <= 0;
      sum_1      <= 0;
      done_valid <= 0;
      done_0     <= 0;
      done_1     <= 0;
    end else if (clear_i) begin
      pos        <= 0;
      sum_0      <= 0;
      sum_1      <= 0;
      done_valid <= 0;
    end else if (en_i) begin
      done_valid <= valid_i & (end_0 | end_1);
      if (valid_i) begin
        if (end_0) begin
          done_0 <= with_0_0;
          done_1 <= with_0_1;
          sum_0  <= value(data_i, 2);
          sum_1  <= value(data_i, 3);
          pos    <= 1;
        end else if (end_1) begin
          done_0 <= with_0_0 + value(data_i, 2);
          done_1 <= with_0_1 + value(data_i, 3);
          sum_0  <= 0;
          sum_1  <= 0;
          pos    <= 0;
        end else begin
          sum_0  <= with_0_0 + value(data_i, 2);
          sum_1  <= with_0_1 + value(data_i, 3);
          pos    <= pos + PIXELS_TWO;
        end
      end
    end
  end

  // -----------------------------------------------------------------------
  // Stage 2: product plus the rounding constant 2^(shift_i - 1)
  // -----------------------------------------------------------------------
  wire signed [MULT_WIDTH:0]   mult_signed = $signed({1'b0, mult_i});
  wire signed [PROD_WIDTH-1:0] round = $signed({{(PROD_WIDTH-1){1'b0}}, 1'b1} << shift_i) >>> 1;
  reg                          prod_valid;
  reg  signed [PROD_WIDTH-1:0] prod_0, prod_1;

  always @(posedge clk_i or negedge rst_n) begin
    if (!rst_n) begin
      prod_valid <= 0;
      prod_0     <= 0;
      prod_1     <= 0;
    end else if (clear_i) begin
      prod_valid <= 0;
    end else if (en_i) begin
      prod_valid <= done_valid;
      prod_0     <= done_0 * mult_signed + round;
      prod_1     <= done_1 * mult_signed + round;
    end
  end

  // -----------------------------------------------------------------------
  // Stage 3: shift and saturation
  // -----------------------------------------------------------------------
  function [DATA_WIDTH-1:0] saturate(input signed [PROD_WIDTH-1:0] shifted);
    // The value fits if all bits above the output sign bit equal the sign.
    if (shifted[PROD_WIDTH-1:DATA_WIDTH-1] == {(PROD_WIDTH-DATA_WIDTH+1){shifted[PROD_WIDTH-1]}})
      saturate = shifted[DATA_WIDTH-1:0];
    else
      saturate = {shifted[PROD_WIDTH-1], {(DATA_WIDTH-1){!shifted[PROD_WIDTH-1]}}};
  endfunction

  reg                    result_valid;
  reg  [PIXEL_WIDTH-1:0] result;

  always @(posedge clk_i or negedge rst_n) begin
    if (!rst_n) begin
      result_valid <= 0;
      result       <= 0;
    end else if (clear_i) begin
      result_valid <= 0;
    end else if (en_i) begin
      result_valid <= prod_valid;
      result       <= {saturate(prod_1 >>> shift_i), saturate(prod_0 >>> shift_i)};
    end
  end

  // -----------------------------------------------------------------------
  // Stage 4: join two results
  // -----------------------------------------------------------------------
  reg                    half_valid;  // one result waits for a second one
  reg  [PIXEL_WIDTH-1:0] half;

  assign busy_o = done_valid | prod_valid | result_valid | half_valid | valid_o;

  always @(posedge clk_i or negedge rst_n) begin
    if (!rst_n) begin
      half_valid <= 0;
      half       <= 0;
      valid_o    <= 0;
      data_o     <= 0;
    end else if (clear_i) begin
      half_valid <= 0;
      valid_o    <= 0;
    end else if (en_i) begin
      valid_o <= 0;
      if (result_valid) begin
        half_valid <= !half_valid;
        half       <= result;
        valid_o    <= half_valid;
        data_o     <= {result, half};
      end else if (flush_i & !done_valid & !prod_valid & half_valid) begin
        half_valid <= 0;
        valid_o    <= 1;
        data_o     <= {{PIXEL_WIDTH{1'b0}}, half};
      end
    end
  end
endmodule
