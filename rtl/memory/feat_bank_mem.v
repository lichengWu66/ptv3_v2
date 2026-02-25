// =============================================================================
// feat_bank_mem.v  –  特征存储：16-bank 并行 BRAM
//
// 设计原则：
//   PE阵列每个tile需要 PE_COLS=16 个INT8激活同时送入。
//   为此将特征沿通道方向组织成 16 个 BRAM bank：
//     bank[k] 存储 channel = k, k+16, k+32, ...
//   地址：addr = {voxel_id[6:0], tile_col[?:0]}
//     voxel_id : 0..127 (128个voxel)
//     tile_col  : 0..C/16-1 (每个tile读16通道)
//   单次读出：16个bank同时输出 -> 128-bit 总线 (16×INT8)
//   单次写入：16个bank同时写入（来自PE输出或DDR填充）
//
// 端口：
//   rd_data_flat [127:0]  = {bank15_data, ..., bank0_data}
//   wr_data_flat [127:0]  = {bank15_data, ..., bank0_data}
//
// BRAM资源：每个bank 1×BRAM18（512深度×8位宽）
//   共16个BRAM18 = 8个BRAM36等效
//   容量：128 voxels × 32 tiles × 16ch = 65536 × INT8 per bank context
//   实际深度：DEPTH = PATCH_N × (C_MAX/16) = 128 × 32 = 4096
//
// 支持 Ping-Pong 双 Bank（总线宽度翻倍或地址高位切换）
//   此处用地址最高位做Ping/Pong选择（DEPTH翻倍到8192）
// =============================================================================
`timescale 1ns/1ps

module feat_bank_mem #(
    parameter BANKS    = 16,          // = PE_COLS，并行bank数
    parameter DEPTH    = 8192,        // 每bank深度（含Ping/Pong: 4096×2）
    parameter ADDR_W   = 13           // log2(DEPTH) = 13
)(
    input  wire              clk,

    // ---- 写端口（来自DDR填充 或 PE结果写回）----
    input  wire [ADDR_W-1:0] wr_addr,
    input  wire [127:0]      wr_data_flat,   // 16×INT8，bank k = [8k+7:8k]
    input  wire [15:0]       wr_en_banks,    // 每bank独立写使能

    // ---- 读端口（送往PE阵列或读出到DDR）----
    input  wire [ADDR_W-1:0] rd_addr,
    input  wire              rd_en,
    output reg  [127:0]      rd_data_flat,   // 16×INT8，bank k = [8k+7:8k]
    output reg               rd_valid
);
    // 16个独立BRAM，每个8位宽，DEPTH深
    (* ram_style = "block" *)
    reg [7:0] bank0  [0:DEPTH-1];
    (* ram_style = "block" *)
    reg [7:0] bank1  [0:DEPTH-1];
    (* ram_style = "block" *)
    reg [7:0] bank2  [0:DEPTH-1];
    (* ram_style = "block" *)
    reg [7:0] bank3  [0:DEPTH-1];
    (* ram_style = "block" *)
    reg [7:0] bank4  [0:DEPTH-1];
    (* ram_style = "block" *)
    reg [7:0] bank5  [0:DEPTH-1];
    (* ram_style = "block" *)
    reg [7:0] bank6  [0:DEPTH-1];
    (* ram_style = "block" *)
    reg [7:0] bank7  [0:DEPTH-1];
    (* ram_style = "block" *)
    reg [7:0] bank8  [0:DEPTH-1];
    (* ram_style = "block" *)
    reg [7:0] bank9  [0:DEPTH-1];
    (* ram_style = "block" *)
    reg [7:0] bank10 [0:DEPTH-1];
    (* ram_style = "block" *)
    reg [7:0] bank11 [0:DEPTH-1];
    (* ram_style = "block" *)
    reg [7:0] bank12 [0:DEPTH-1];
    (* ram_style = "block" *)
    reg [7:0] bank13 [0:DEPTH-1];
    (* ram_style = "block" *)
    reg [7:0] bank14 [0:DEPTH-1];
    (* ram_style = "block" *)
    reg [7:0] bank15 [0:DEPTH-1];

    // ---- 写操作（16bank并行）----
    always @(posedge clk) begin
        if (wr_en_banks[ 0]) bank0 [wr_addr] <= wr_data_flat[  7:  0];
        if (wr_en_banks[ 1]) bank1 [wr_addr] <= wr_data_flat[ 15:  8];
        if (wr_en_banks[ 2]) bank2 [wr_addr] <= wr_data_flat[ 23: 16];
        if (wr_en_banks[ 3]) bank3 [wr_addr] <= wr_data_flat[ 31: 24];
        if (wr_en_banks[ 4]) bank4 [wr_addr] <= wr_data_flat[ 39: 32];
        if (wr_en_banks[ 5]) bank5 [wr_addr] <= wr_data_flat[ 47: 40];
        if (wr_en_banks[ 6]) bank6 [wr_addr] <= wr_data_flat[ 55: 48];
        if (wr_en_banks[ 7]) bank7 [wr_addr] <= wr_data_flat[ 63: 56];
        if (wr_en_banks[ 8]) bank8 [wr_addr] <= wr_data_flat[ 71: 64];
        if (wr_en_banks[ 9]) bank9 [wr_addr] <= wr_data_flat[ 79: 72];
        if (wr_en_banks[10]) bank10[wr_addr] <= wr_data_flat[ 87: 80];
        if (wr_en_banks[11]) bank11[wr_addr] <= wr_data_flat[ 95: 88];
        if (wr_en_banks[12]) bank12[wr_addr] <= wr_data_flat[103: 96];
        if (wr_en_banks[13]) bank13[wr_addr] <= wr_data_flat[111:104];
        if (wr_en_banks[14]) bank14[wr_addr] <= wr_data_flat[119:112];
        if (wr_en_banks[15]) bank15[wr_addr] <= wr_data_flat[127:120];
    end

    // ---- 读操作（16bank并行，1拍延迟）----
    always @(posedge clk) begin
        if (rd_en) begin
            rd_data_flat[  7:  0] <= bank0 [rd_addr];
            rd_data_flat[ 15:  8] <= bank1 [rd_addr];
            rd_data_flat[ 23: 16] <= bank2 [rd_addr];
            rd_data_flat[ 31: 24] <= bank3 [rd_addr];
            rd_data_flat[ 39: 32] <= bank4 [rd_addr];
            rd_data_flat[ 47: 40] <= bank5 [rd_addr];
            rd_data_flat[ 55: 48] <= bank6 [rd_addr];
            rd_data_flat[ 63: 56] <= bank7 [rd_addr];
            rd_data_flat[ 71: 64] <= bank8 [rd_addr];
            rd_data_flat[ 79: 72] <= bank9 [rd_addr];
            rd_data_flat[ 87: 80] <= bank10[rd_addr];
            rd_data_flat[ 95: 88] <= bank11[rd_addr];
            rd_data_flat[103: 96] <= bank12[rd_addr];
            rd_data_flat[111:104] <= bank13[rd_addr];
            rd_data_flat[119:112] <= bank14[rd_addr];
            rd_data_flat[127:120] <= bank15[rd_addr];
        end
        rd_valid <= rd_en;
    end

endmodule
