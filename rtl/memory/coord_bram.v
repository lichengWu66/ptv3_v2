// =============================================================================
// coord_bram.v  –  Voxel 坐标 BRAM
//
// 存储每个 voxel 的 {x[3:0], y[3:0], z[3:0]}（12-bit per entry）
// 深度：128（一个 patch 最多 128 个 voxel）
// 内容由 DDR DMA 在 patch 加载时写入
//
// 读延迟：1拍（BRAM registered output）
// =============================================================================
`timescale 1ns/1ps

module coord_bram #(
    parameter DEPTH = 128,
    parameter ADDR_W = 7
)(
    input  wire              clk,
    input  wire [ADDR_W-1:0] wr_addr,
    input  wire [11:0]       wr_data,   // {x[3:0], y[3:0], z[3:0]}
    input  wire              wr_en,
    input  wire [ADDR_W-1:0] rd_addr,
    input  wire              rd_en,
    output reg  [11:0]       rd_data,
    output reg               rd_valid
);
    (* ram_style = "block" *)
    reg [11:0] mem [0:DEPTH-1];

    always @(posedge clk) begin
        if (wr_en) mem[wr_addr] <= wr_data;
    end
    always @(posedge clk) begin
        if (rd_en) rd_data <= mem[rd_addr];
        rd_valid <= rd_en;
    end
endmodule
