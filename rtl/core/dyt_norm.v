// =============================================================================
// dyt_norm.v  –  DyT LayerNorm（Dynamic Tanh Normalization）
//
// 公式：y = gamma * tanh(alpha * x) + beta
//
// 修复要点（防止综合裁剪）：
//   1. y_reg 改用单一 always 块一次性赋值（消除 generate 内多 always 块写同一 reg）
//   2. tanh_valid_vec 取 |归约确保信号被用到
//   3. gamma/beta 延迟链用同一 always 块
//
// 流水线（4拍）：
//   Stage 1（1拍）：alpha*x → ax_flat_r
//   Stage 2-3（2拍）：lut_engine tanh → tanh_flat
//   Stage 4（1拍）：gamma*tanh+beta → y_flat
// =============================================================================
`timescale 1ns/1ps

module dyt_norm #(
    parameter C_PARALLEL = 64
)(
    input  wire                     clk,
    input  wire                     rst_n,
    input  wire [C_PARALLEL*8-1:0] x_flat,
    input  wire                     x_valid,
    input  wire [C_PARALLEL*8-1:0] alpha_flat,
    input  wire [C_PARALLEL*8-1:0] gamma_flat,
    input  wire [C_PARALLEL*8-1:0] beta_flat,
    output reg  [C_PARALLEL*8-1:0] y_flat,
    output reg                      y_valid
);

    // ---- Stage 1: alpha * x ----
    wire [7:0] ax_w [0:C_PARALLEL-1];
    genvar i;
    generate
        for (i = 0; i < C_PARALLEL; i = i + 1) begin : GEN_AX
            wire signed [15:0] prod = $signed(alpha_flat[i*8+:8]) * $signed(x_flat[i*8+:8]);
            wire signed [8:0]  rnd  = prod[15:7] + prod[6];
            assign ax_w[i] = (rnd > 9'sd127) ? 8'd127 : (rnd < -9'sd128) ? 8'hff : rnd[7:0];
        end
    endgenerate

    reg [C_PARALLEL*8-1:0] ax_flat_r;
    reg                     s1_valid;
    integer k;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin ax_flat_r <= 0; s1_valid <= 0; end
        else begin
            for (k = 0; k < C_PARALLEL; k = k + 1) ax_flat_r[k*8+:8] <= ax_w[k];
            s1_valid <= x_valid;
        end
    end

    // ---- Stage 2-3: tanh LUT ----
    wire [C_PARALLEL*8-1:0] tanh_flat;
    wire [C_PARALLEL-1:0]   tanh_vld_vec;
    generate
        for (i = 0; i < C_PARALLEL; i = i + 1) begin : GEN_TANH
            lut_engine u_lut (
                .clk(clk), .rst_n(rst_n), .func_sel(2'b00),
                .x_in(ax_flat_r[i*8+:8]), .x_valid(s1_valid),
                .y_out(tanh_flat[i*8+:8]), .y_valid(tanh_vld_vec[i])
            );
        end
    endgenerate
    wire s3_valid = |tanh_vld_vec;

    // ---- gamma/beta delay 3 cycles ----
    reg [C_PARALLEL*8-1:0] gamma_d0, gamma_d1, gamma_d2;
    reg [C_PARALLEL*8-1:0] beta_d0,  beta_d1,  beta_d2;
    always @(posedge clk) begin
        gamma_d0<=gamma_flat; gamma_d1<=gamma_d0; gamma_d2<=gamma_d1;
        beta_d0 <=beta_flat;  beta_d1 <=beta_d0;  beta_d2 <=beta_d1;
    end

    // ---- Stage 4: gamma*tanh + beta ----
    wire [7:0] y_w [0:C_PARALLEL-1];
    generate
        for (i = 0; i < C_PARALLEL; i = i + 1) begin : GEN_Y
            wire signed [15:0] prod_g = $signed(gamma_d2[i*8+:8]) * $signed(tanh_flat[i*8+:8]);
            wire signed [8:0]  sum_gb = {prod_g[15], prod_g[15:8]}
                                       + {beta_d2[i*8+7], beta_d2[i*8+:8]};
            assign y_w[i] = (sum_gb > 9'sd127) ? 8'd127 : (sum_gb < -9'sd128) ? 8'hff : sum_gb[7:0];
        end
    endgenerate

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin y_flat <= 0; y_valid <= 0; end
        else begin
            for (k = 0; k < C_PARALLEL; k = k + 1) y_flat[k*8+:8] <= y_w[k];
            y_valid <= s3_valid;
        end
    end
endmodule
