// =============================================================================
// bitmap_bram.v  –  剪枝位图 BRAM
//
// 每个 patch 对应 128-bit 位图（1=interior voxel，剪枝跳过）
// 深度 512 个 patch -> 512×128bit = 8KB -> 2×BRAM18
//
// 写端口：bitmap_builder 在CPE阶段写入
// 读端口：attention_core 在ATTN阶段读取
// =============================================================================
`timescale 1ns/1ps

module bitmap_bram #(
    parameter DEPTH   = 512,    // 最多512个patch
    parameter ADDR_W  = 9
)(
    input  wire              clk,

    // 写
    input  wire [ADDR_W-1:0] wr_addr,
    input  wire [127:0]      wr_data,
    input  wire              wr_en,

    // 读（1拍延迟）
    input  wire [ADDR_W-1:0] rd_addr,
    input  wire              rd_en,
    output reg  [127:0]      rd_data,
    output reg               rd_valid
);
    (* ram_style = "block" *)
    reg [127:0] mem [0:DEPTH-1];

    always @(posedge clk) begin
        if (wr_en)
            mem[wr_addr] <= wr_data;
    end

    always @(posedge clk) begin
        if (rd_en)
            rd_data <= mem[rd_addr];
        rd_valid <= rd_en;
    end
endmodule
