// =============================================================================
// sat_cast_i32_i8.v  –  INT32 → INT8 饱和截断
// 支持可配置的右移量（量化 scale）
// 端口：纯平坦位宽，无数组
// =============================================================================
`timescale 1ns/1ps

module sat_cast_i32_i8 #(
    parameter SHIFT = 8   // 右移位数（对应量化scale = 2^SHIFT）
)(
    input  wire signed [31:0] din,
    output wire signed  [7:0] dout
);
    wire signed [31:0] rounded = din + (32'd1 << (SHIFT - 1));  // 四舍五入
    wire signed [31:0] shifted = rounded >>> SHIFT;

    assign dout = (shifted > 32'sd127)  ?  8'sd127 :
                  (shifted < -32'sd128) ? -8'sd128  :
                   shifted[7:0];
endmodule
