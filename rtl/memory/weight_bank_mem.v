// =============================================================================
// weight_bank_mem.v  –  权重+Bias 存储
//
// 权重组织：
//   对于一个 (C_out × C_in) 的线性层，按输出通道分组到64行（PE_ROWS=64），
//   输入通道按tile（16个为一组，PE_COLS=16）分bank。
//
//   weight_bank[k] 存储：每行对应一个C_out，列为C_in/16个tile，
//                        bank k = 第 k 个输入通道（0..15）
//   地址：{out_ch_idx[9:0], tile_idx[4:0]}  -> 最大512个输出ch × 32个tile
//
//   单次读出：16个bank同时出 -> 16个INT8权重（对应PE一列的PE_COLS输入）
//
// Bias存储：
//   独立 BRAM，每个输出通道对应一个 INT16 bias
//   地址：out_ch_idx
//   深度：512（最多512个输出通道）
//
// 资源：
//   权重BRAM: 16 × BRAM18 （每bank 32K×8bit=256KB，用实际需要的深度）
//   Bias BRAM: 1 × BRAM18  （512×16bit=8KB）
// =============================================================================
`timescale 1ns/1ps

module weight_bank_mem #(
    parameter BANKS    = 16,     // = PE_COLS
    parameter W_DEPTH  = 16384,  // 每bank深度：512 C_out × 32 tile_idx
    parameter W_ADDR_W = 14,     // log2(W_DEPTH)
    parameter B_DEPTH  = 512,    // bias深度：最大输出通道数
    parameter B_ADDR_W = 9       // log2(B_DEPTH)
)(
    input  wire                clk,

    // ---- 权重写端口（DDR预加载）----
    input  wire [W_ADDR_W-1:0] w_wr_addr,
    input  wire [127:0]        w_wr_data_flat,  // 16×INT8
    input  wire [15:0]         w_wr_en_banks,

    // ---- 权重读端口（送往PE）----
    input  wire [W_ADDR_W-1:0] w_rd_addr,
    input  wire                w_rd_en,
    output reg  [127:0]        w_rd_data_flat,  // 16×INT8
    output reg                 w_rd_valid,

    // ---- Bias 写端口（DDR预加载）----
    input  wire [B_ADDR_W-1:0] b_wr_addr,
    input  wire [15:0]         b_wr_data,       // INT16
    input  wire                b_wr_en,

    // ---- Bias 读端口（PE输出加bias时使用）----
    input  wire [B_ADDR_W-1:0] b_rd_addr,
    input  wire                b_rd_en,
    output reg  [15:0]         b_rd_data,       // INT16
    output reg                 b_rd_valid
);

    // ---- 16 个权重 Bank ----
    (* ram_style = "block" *)
    reg [7:0] wb0  [0:W_DEPTH-1];
    (* ram_style = "block" *)
    reg [7:0] wb1  [0:W_DEPTH-1];
    (* ram_style = "block" *)
    reg [7:0] wb2  [0:W_DEPTH-1];
    (* ram_style = "block" *)
    reg [7:0] wb3  [0:W_DEPTH-1];
    (* ram_style = "block" *)
    reg [7:0] wb4  [0:W_DEPTH-1];
    (* ram_style = "block" *)
    reg [7:0] wb5  [0:W_DEPTH-1];
    (* ram_style = "block" *)
    reg [7:0] wb6  [0:W_DEPTH-1];
    (* ram_style = "block" *)
    reg [7:0] wb7  [0:W_DEPTH-1];
    (* ram_style = "block" *)
    reg [7:0] wb8  [0:W_DEPTH-1];
    (* ram_style = "block" *)
    reg [7:0] wb9  [0:W_DEPTH-1];
    (* ram_style = "block" *)
    reg [7:0] wb10 [0:W_DEPTH-1];
    (* ram_style = "block" *)
    reg [7:0] wb11 [0:W_DEPTH-1];
    (* ram_style = "block" *)
    reg [7:0] wb12 [0:W_DEPTH-1];
    (* ram_style = "block" *)
    reg [7:0] wb13 [0:W_DEPTH-1];
    (* ram_style = "block" *)
    reg [7:0] wb14 [0:W_DEPTH-1];
    (* ram_style = "block" *)
    reg [7:0] wb15 [0:W_DEPTH-1];

    // ---- 权重写 ----
    always @(posedge clk) begin
        if (w_wr_en_banks[ 0]) wb0 [w_wr_addr] <= w_wr_data_flat[  7:  0];
        if (w_wr_en_banks[ 1]) wb1 [w_wr_addr] <= w_wr_data_flat[ 15:  8];
        if (w_wr_en_banks[ 2]) wb2 [w_wr_addr] <= w_wr_data_flat[ 23: 16];
        if (w_wr_en_banks[ 3]) wb3 [w_wr_addr] <= w_wr_data_flat[ 31: 24];
        if (w_wr_en_banks[ 4]) wb4 [w_wr_addr] <= w_wr_data_flat[ 39: 32];
        if (w_wr_en_banks[ 5]) wb5 [w_wr_addr] <= w_wr_data_flat[ 47: 40];
        if (w_wr_en_banks[ 6]) wb6 [w_wr_addr] <= w_wr_data_flat[ 55: 48];
        if (w_wr_en_banks[ 7]) wb7 [w_wr_addr] <= w_wr_data_flat[ 63: 56];
        if (w_wr_en_banks[ 8]) wb8 [w_wr_addr] <= w_wr_data_flat[ 71: 64];
        if (w_wr_en_banks[ 9]) wb9 [w_wr_addr] <= w_wr_data_flat[ 79: 72];
        if (w_wr_en_banks[10]) wb10[w_wr_addr] <= w_wr_data_flat[ 87: 80];
        if (w_wr_en_banks[11]) wb11[w_wr_addr] <= w_wr_data_flat[ 95: 88];
        if (w_wr_en_banks[12]) wb12[w_wr_addr] <= w_wr_data_flat[103: 96];
        if (w_wr_en_banks[13]) wb13[w_wr_addr] <= w_wr_data_flat[111:104];
        if (w_wr_en_banks[14]) wb14[w_wr_addr] <= w_wr_data_flat[119:112];
        if (w_wr_en_banks[15]) wb15[w_wr_addr] <= w_wr_data_flat[127:120];
    end

    // ---- 权重读（16bank并行，1拍延迟）----
    always @(posedge clk) begin
        if (w_rd_en) begin
            w_rd_data_flat[  7:  0] <= wb0 [w_rd_addr];
            w_rd_data_flat[ 15:  8] <= wb1 [w_rd_addr];
            w_rd_data_flat[ 23: 16] <= wb2 [w_rd_addr];
            w_rd_data_flat[ 31: 24] <= wb3 [w_rd_addr];
            w_rd_data_flat[ 39: 32] <= wb4 [w_rd_addr];
            w_rd_data_flat[ 47: 40] <= wb5 [w_rd_addr];
            w_rd_data_flat[ 55: 48] <= wb6 [w_rd_addr];
            w_rd_data_flat[ 63: 56] <= wb7 [w_rd_addr];
            w_rd_data_flat[ 71: 64] <= wb8 [w_rd_addr];
            w_rd_data_flat[ 79: 72] <= wb9 [w_rd_addr];
            w_rd_data_flat[ 87: 80] <= wb10[w_rd_addr];
            w_rd_data_flat[ 95: 88] <= wb11[w_rd_addr];
            w_rd_data_flat[103: 96] <= wb12[w_rd_addr];
            w_rd_data_flat[111:104] <= wb13[w_rd_addr];
            w_rd_data_flat[119:112] <= wb14[w_rd_addr];
            w_rd_data_flat[127:120] <= wb15[w_rd_addr];
        end
        w_rd_valid <= w_rd_en;
    end

    // ---- Bias BRAM（1×BRAM18，512×16bit）----
    (* ram_style = "block" *)
    reg [15:0] bias_mem [0:B_DEPTH-1];

    always @(posedge clk) begin
        if (b_wr_en)
            bias_mem[b_wr_addr] <= b_wr_data;
    end

    always @(posedge clk) begin
        if (b_rd_en)
            b_rd_data <= bias_mem[b_rd_addr];
        b_rd_valid <= b_rd_en;
    end

endmodule
