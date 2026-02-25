// =============================================================================
// qkv_bram.v  –  QKV 中间结果 BRAM（16-bank 并行）
//
// 用途：存储 Attention 阶段的 Q、K、V 投影结果 和 Attn Output
// 容量：4段 × 128 voxels × 16-bank = 4×128×16 = 8192 entries
//   段0：Q  （head循环时覆写）
//   段1：K
//   段2：V
//   段3：attn_out（FGA 输出暂存）
//
// 地址：{seg[1:0], vox_id[6:0], tile[3:0]} = 13-bit
// 16-bank 并行读写，与 feat_bank_mem 接口一致
// =============================================================================
`timescale 1ns/1ps

module qkv_bram #(
    parameter DEPTH  = 8192,
    parameter ADDR_W = 13
)(
    input  wire              clk,
    input  wire [ADDR_W-1:0] wr_addr,
    input  wire [127:0]      wr_data_flat,
    input  wire [15:0]       wr_en_banks,
    input  wire [ADDR_W-1:0] rd_addr,
    input  wire              rd_en,
    output reg  [127:0]      rd_data_flat,
    output reg               rd_valid
);
    (* ram_style = "block" *) reg [7:0] b0 [0:DEPTH-1];
    (* ram_style = "block" *) reg [7:0] b1 [0:DEPTH-1];
    (* ram_style = "block" *) reg [7:0] b2 [0:DEPTH-1];
    (* ram_style = "block" *) reg [7:0] b3 [0:DEPTH-1];
    (* ram_style = "block" *) reg [7:0] b4 [0:DEPTH-1];
    (* ram_style = "block" *) reg [7:0] b5 [0:DEPTH-1];
    (* ram_style = "block" *) reg [7:0] b6 [0:DEPTH-1];
    (* ram_style = "block" *) reg [7:0] b7 [0:DEPTH-1];
    (* ram_style = "block" *) reg [7:0] b8 [0:DEPTH-1];
    (* ram_style = "block" *) reg [7:0] b9 [0:DEPTH-1];
    (* ram_style = "block" *) reg [7:0] b10[0:DEPTH-1];
    (* ram_style = "block" *) reg [7:0] b11[0:DEPTH-1];
    (* ram_style = "block" *) reg [7:0] b12[0:DEPTH-1];
    (* ram_style = "block" *) reg [7:0] b13[0:DEPTH-1];
    (* ram_style = "block" *) reg [7:0] b14[0:DEPTH-1];
    (* ram_style = "block" *) reg [7:0] b15[0:DEPTH-1];

    always @(posedge clk) begin
        if (wr_en_banks[ 0]) b0 [wr_addr] <= wr_data_flat[  7:  0];
        if (wr_en_banks[ 1]) b1 [wr_addr] <= wr_data_flat[ 15:  8];
        if (wr_en_banks[ 2]) b2 [wr_addr] <= wr_data_flat[ 23: 16];
        if (wr_en_banks[ 3]) b3 [wr_addr] <= wr_data_flat[ 31: 24];
        if (wr_en_banks[ 4]) b4 [wr_addr] <= wr_data_flat[ 39: 32];
        if (wr_en_banks[ 5]) b5 [wr_addr] <= wr_data_flat[ 47: 40];
        if (wr_en_banks[ 6]) b6 [wr_addr] <= wr_data_flat[ 55: 48];
        if (wr_en_banks[ 7]) b7 [wr_addr] <= wr_data_flat[ 63: 56];
        if (wr_en_banks[ 8]) b8 [wr_addr] <= wr_data_flat[ 71: 64];
        if (wr_en_banks[ 9]) b9 [wr_addr] <= wr_data_flat[ 79: 72];
        if (wr_en_banks[10]) b10[wr_addr] <= wr_data_flat[ 87: 80];
        if (wr_en_banks[11]) b11[wr_addr] <= wr_data_flat[ 95: 88];
        if (wr_en_banks[12]) b12[wr_addr] <= wr_data_flat[103: 96];
        if (wr_en_banks[13]) b13[wr_addr] <= wr_data_flat[111:104];
        if (wr_en_banks[14]) b14[wr_addr] <= wr_data_flat[119:112];
        if (wr_en_banks[15]) b15[wr_addr] <= wr_data_flat[127:120];
    end

    always @(posedge clk) begin
        if (rd_en) begin
            rd_data_flat[  7:  0] <= b0 [rd_addr];
            rd_data_flat[ 15:  8] <= b1 [rd_addr];
            rd_data_flat[ 23: 16] <= b2 [rd_addr];
            rd_data_flat[ 31: 24] <= b3 [rd_addr];
            rd_data_flat[ 39: 32] <= b4 [rd_addr];
            rd_data_flat[ 47: 40] <= b5 [rd_addr];
            rd_data_flat[ 55: 48] <= b6 [rd_addr];
            rd_data_flat[ 63: 56] <= b7 [rd_addr];
            rd_data_flat[ 71: 64] <= b8 [rd_addr];
            rd_data_flat[ 79: 72] <= b9 [rd_addr];
            rd_data_flat[ 87: 80] <= b10[rd_addr];
            rd_data_flat[ 95: 88] <= b11[rd_addr];
            rd_data_flat[103: 96] <= b12[rd_addr];
            rd_data_flat[111:104] <= b13[rd_addr];
            rd_data_flat[119:112] <= b14[rd_addr];
            rd_data_flat[127:120] <= b15[rd_addr];
        end
        rd_valid <= rd_en;
    end
endmodule
