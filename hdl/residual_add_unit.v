// This file is part of the OpenEye project.
// © Fachhochschule Dortmund – University of Applied Sciences and Arts (until 2025), Universität Duisburg-Essen (since 2025).
// SPDX-License-Identifier: SHL-2.1
// For more details, see the LICENSE file in the root directory of this project.

`timescale 1ns / 1ps

/// Module: residual_add_unit
///
/// Residual add (ResNet) of two quantized activations per lane (used in OpenEye_FPGA.v, behind the
/// packer of RECEIVE_PSUMS_TO_IACT):
///   sum = clamp((a * mult_a + b * mult_b) >>> shift), negative sums become 0 with relu = 1
/// a are the results of the layer, b the skip activations. Two register stages: 1. products,
/// 2. sum, arithmetic shift and saturation to DATA_WIDTH bits. en_i = 0 holds both stages.
module residual_add_unit #(
    parameter LANES       = 2,    // activations per cycle
    parameter DATA_WIDTH  = 8,    // width of one activation (signed)
    parameter MULT_WIDTH  = 16,   // width of mult_a and mult_b (signed)
    parameter SHIFT_WIDTH = 5     // width of shift
) (
    input  wire                         clk_i,
    input  wire                         rst_n,          // asynchronous, active-low reset
    input  wire                         en_i,           // 0: hold all pipeline stages

    input  wire [LANES*DATA_WIDTH-1:0]  a_i,            // results of the layer, lane 0 in the lowest bits
    input  wire [LANES*DATA_WIDTH-1:0]  b_i,            // skip activations, same lanes
    input  wire signed [MULT_WIDTH-1:0] mult_a,
    input  wire signed [MULT_WIDTH-1:0] mult_b,
    input  wire [SHIFT_WIDTH-1:0]       shift,
    input  wire                         relu,           // 1: ReLU behind the add

    output wire [LANES*DATA_WIDTH-1:0]  sum_o           // two enabled cycles after the inputs
);

    localparam PROD_WIDTH = DATA_WIDTH + MULT_WIDTH;
    localparam SUM_WIDTH  = PROD_WIDTH + 1;

    reg [SHIFT_WIDTH-1:0] shift_s1;
    reg                   relu_s1;
    always @(posedge clk_i or negedge rst_n) begin
        if (!rst_n) begin
            shift_s1 <= {SHIFT_WIDTH{1'b0}};
            relu_s1  <= 1'b0;
        end else if (en_i) begin
            shift_s1 <= shift;
            relu_s1  <= relu;
        end
    end

    genvar g;
    for (g = 0; g < LANES; g = g + 1) begin : g_lane
        reg signed [PROD_WIDTH-1:0] prod_a;
        reg signed [PROD_WIDTH-1:0] prod_b;
        reg        [DATA_WIDTH-1:0] sum_r;
        wire signed [SUM_WIDTH-1:0] total = {prod_a[PROD_WIDTH-1], prod_a} + {prod_b[PROD_WIDTH-1], prod_b};
        wire signed [SUM_WIDTH-1:0] shifted = total >>> shift_s1;
        wire fits = (shifted[SUM_WIDTH-1:DATA_WIDTH-1] == {(SUM_WIDTH-DATA_WIDTH+1){shifted[SUM_WIDTH-1]}});
        always @(posedge clk_i or negedge rst_n) begin
            if (!rst_n) begin
                prod_a <= {PROD_WIDTH{1'b0}};
                prod_b <= {PROD_WIDTH{1'b0}};
                sum_r  <= {DATA_WIDTH{1'b0}};
            end else if (en_i) begin
                prod_a <= $signed(a_i[g*DATA_WIDTH+:DATA_WIDTH]) * mult_a;
                prod_b <= $signed(b_i[g*DATA_WIDTH+:DATA_WIDTH]) * mult_b;
                if (relu_s1 & shifted[SUM_WIDTH-1]) sum_r <= {DATA_WIDTH{1'b0}};
                else sum_r <= fits ? shifted[DATA_WIDTH-1:0] : {shifted[SUM_WIDTH-1], {(DATA_WIDTH-1){!shifted[SUM_WIDTH-1]}}};
            end
        end
        assign sum_o[g*DATA_WIDTH+:DATA_WIDTH] = sum_r;
    end

endmodule
