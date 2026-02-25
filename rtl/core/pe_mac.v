// =============================================================================
// pe_mac.v  –  单个MAC单元（对应一个DSP48E2）
//
// 操作：acc += a_in × b_in  (INT8 × INT8 → INT32累加)
// 脉动：a_in 向右传递（流过所有列），b_in 向下传递（流过所有行）
// clear：开始新tile时清零累加器
//
// 端口说明（无数组，纯标量）：
//   a_in/a_out  : INT8 激活，水平流动
//   b_in/b_out  : INT8 权重，垂直流动
//   acc_out     : INT32 累加结果（always输出，tile结束时外部锁存）
// =============================================================================
`timescale 1ns/1ps

module pe_mac (
    input  wire        clk,
    input  wire        rst_n,
    // 数据输入（来自左/上）
    input  wire signed [7:0]  a_in,
    input  wire signed [7:0]  b_in,
    input  wire               valid_in,
    input  wire               clear,    // 高电平：清零并装入新乘积
    // 脉动输出（传给右/下）
    output reg  signed [7:0]  a_out,
    output reg  signed [7:0]  b_out,
    output reg                valid_out,
    // 累加结果
    output reg  signed [31:0] acc_out
);
    // 一级流水：先寄存输入（支持500MHz脉动时序）
    always @(posedge clk) begin
        a_out     <= a_in;
        b_out     <= b_in;
        valid_out <= valid_in;
    end

    // MAC（使用有符号乘法，Vivado自动映射到DSP48E2的MREG+PREG模式）
    // wire signed [15:0] product = a_in * b_in;  // INT8×INT8=INT16，扩展到32位加
    wire signed [15:0] product;
    mult_8x8     mult_8b_inst(
            .CLK        (clk),
            .A          (a_in),
            .B          (b_in),
            .CE         (valid_in),
            .P          (product)
        );
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            acc_out <= 32'sd0;
        end else if (clear) begin
            acc_out <= {{16{product[15]}}, product};  // 符号扩展后直接装入
        end else if (valid_in) begin
            acc_out <= acc_out + {{16{product[15]}}, product};
        end
    end
endmodule
