// =============================================================================
// lut_engine.v  –  分段线性查表（Tanh / GELU / Exp2）
//
// 输入：INT8（量化激活），输出：INT8（量化结果）
// 共用一个BRAM存三个函数的分段参数：
//   func_sel=0: Tanh
//   func_sel=1: GELU
//   func_sel=2: Exp2（attention softmax用）
//
// 每个函数 256个线段（覆盖INT8全范围 -128..127）
// 每个线段存储：{slope[15:0], intercept[15:0]}（INT16，Q8.8定点）
//
// 流水线（2拍）：
//   Cycle 1: BRAM读（段参数）
//   Cycle 2: y = slope*frac + intercept，截断到INT8
//
// 单通道版本，dyt_norm模块并行实例化C个lut_engine
// （也可时分复用，此处选并行以满足吞吐率）
//
// 端口：
//   x_in  [7:0]   INT8 输入
//   y_out [7:0]   INT8 输出
//   2拍流水延迟
// =============================================================================
`timescale 1ns/1ps

module lut_engine (
    input  wire       clk,
    input  wire       rst_n,
    input  wire [1:0] func_sel,   // 00=Tanh, 01=GELU, 10=Exp2
    input  wire [7:0] x_in,       // INT8（有符号）
    input  wire       x_valid,
    output reg  [7:0] y_out,      // INT8（有符号）
    output reg        y_valid
);
    // ---- BRAM：3×256 × 32bit ----
    // 地址 = {func_sel[1:0], x_in[7:0]}（10位）
    // 内容 = {slope[15:0], intercept[15:0]}（Q8.8格式）
    localparam LUT_DEPTH = 1024;  // 4×256

    (* ram_style = "block" *)
    reg [31:0] lut_mem [0:LUT_DEPTH-1];

    initial begin
        $readmemh("lut_params_i8.hex", lut_mem);
    end

    // ---- Stage 0：地址生成 ----
    wire [9:0] lut_addr = {func_sel, x_in};  // 直接用INT8作为段索引

    // ---- Stage 1：BRAM读（1拍延迟）----
    reg [31:0] lut_data;
    reg        s1_valid;
    reg [7:0]  s1_x;         // 延迟的x（用于插值小数部分）

    always @(posedge clk) begin
        lut_data <= lut_mem[lut_addr];
        s1_valid <= x_valid;
        s1_x     <= x_in;
    end

    wire signed [15:0] slope     = $signed(lut_data[31:16]);
    wire signed [15:0] intercept = $signed(lut_data[15:0]);

    // ---- Stage 2：线性插值 y = slope*x + intercept（Q8.8）----
    // slope*x：INT16×INT8 -> INT24，取高8位作为INT8输出
    wire signed [23:0] prod = slope * $signed(s1_x);
    wire signed [15:0] y16  = prod[23:8] + intercept;  // Q8.8加法，取整数部分

    // 饱和截断到INT8
    wire signed [7:0] y8 = (y16 > 16'sd127)  ?  8'sd127 :
                           (y16 < -16'sd128)  ? -8'sd128 :
                            y16[7:0];

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            y_out   <= 8'd0;
            y_valid <= 1'b0;
        end else begin
            y_out   <= y8;
            y_valid <= s1_valid;
        end
    end
endmodule
