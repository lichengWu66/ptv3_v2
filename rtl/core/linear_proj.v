// =============================================================================
// linear_proj.v  –  线性投影控制器（管理PE阵列tile调度）
//
// 功能：执行 Y = X @ W^T + b
//   X: [N, C_in]  INT8
//   W: [C_out, C_in] INT8（按tile分组，每tile 16列）
//   b: [C_out] INT16 bias
//   Y: [N, C_out] INT8
//
// 时序：
//   对N个voxel顺序处理，每个voxel分 ceil(C_in/16) 个tile
//   每tile：
//     - 从feat_bank_mem读出16个INT8激活（1拍延迟）
//     - 从weight_bank_mem读出对应权重行（1拍延迟）
//     - 送PE阵列：COLS拍（实际只需1拍因为BRAM已提前流水读出）
//     - tile结束时读bias（1拍延迟，与PE输出对齐）
//     - PE输出64路INT8，写回feat_bank_mem
//
// 注意：PE阵列ROWS=64，一次处理64个输出通道
//   若C_out > 64，需外部循环 ceil(C_out/64) 次（由ctrl_fsm管理）
//
// 端口（全平坦）：
//   无数组端口，所有向量拼为宽总线
// =============================================================================
`timescale 1ns/1ps

module linear_proj #(
    parameter MAX_C_IN  = 512,
    parameter MAX_C_OUT = 512,
    parameter MAX_N     = 128,    // max voxels per patch
    parameter C_IN_W    = 10,     // log2(MAX_C_IN)+1
    parameter C_OUT_W   = 10,
    parameter N_W       = 7       // log2(MAX_N)
)(
    input  wire              clk,
    input  wire              rst_n,

    // ---- 配置（在 start 之前设定）----
    input  wire [C_IN_W-1:0]  cfg_c_in,    // 实际输入通道数（16的倍数）
    input  wire [C_OUT_W-1:0] cfg_c_out,   // 实际输出通道数（64的倍数）
    input  wire [N_W-1:0]     cfg_n,       // 实际voxel数
    input  wire [3:0]         cfg_shift,   // 量化右移位数（通常=8）

    // ---- 控制 ----
    input  wire              start,
    output reg               done,

    // ---- 特征BRAM读接口（feat_bank_mem rd端口）----
    output reg  [12:0]       feat_rd_addr,
    output reg               feat_rd_en,
    input  wire [127:0]      feat_rd_flat,   // 16×INT8，1拍延迟
    input  wire              feat_rd_valid,

    // ---- 权重BRAM读接口（weight_bank_mem wr端口）----
    output reg  [13:0]       w_rd_addr,
    output reg               w_rd_en,
    input  wire [127:0]      w_rd_flat,      // 16×INT8，1拍延迟
    input  wire              w_rd_valid,

    // ---- Bias BRAM读接口 ----
    output reg  [8:0]        b_rd_addr,
    output reg               b_rd_en,
    input  wire [15:0]       b_rd_data,      // INT16，1拍延迟
    input  wire              b_rd_valid,

    // ---- PE阵列接口（扁平总线）----
    output wire [512-1:0]    pe_a_flat,      // 64×INT8（送PE行）
    output wire [128-1:0]    pe_b_flat,      // 16×INT8（送PE列）
    output wire              pe_a_valid,
    output wire              pe_b_valid,
    output wire              pe_tile_start,
    output wire              pe_tile_done,
    input  wire [512-1:0]    pe_out_flat,    // 64×INT8（PE输出，含bias）
    input  wire              pe_out_valid,

    // ---- Bias输入到PE（ROWS=64个同时加）----
    output wire [64*16-1:0]  pe_bias_flat,   // 64×INT16

    // ---- 结果写回feat_bank_mem ----
    output reg  [12:0]       feat_wb_addr,
    output wire [127:0]      feat_wb_flat,   // 16×INT8（PE输出的低16ch）
    output wire [15:0]       feat_wb_en_banks,
    output reg               feat_wb_valid
);

    // =========================================================================
    // 内部计数器
    // =========================================================================
    reg [N_W-1:0]     vox_cnt;      // 当前处理的voxel索引
    reg [C_IN_W-1:0]  tile_cnt;     // 当前tile索引（0..C_in/16-1）
    reg [C_OUT_W-1:0] out_blk_cnt;  // 当前输出channel块（0..C_out/64-1）
    reg [2:0]         state;

    localparam S_IDLE    = 3'd0;
    localparam S_RD_FEAT = 3'd1;  // 发出BRAM读请求
    localparam S_COMPUTE = 3'd2;  // 等待BRAM数据，送PE
    localparam S_WAIT_PE = 3'd3;  // 等待PE输出
    localparam S_WB      = 3'd4;  // 写回结果
    localparam S_DONE    = 3'd5;

    wire [C_IN_W-1:0]  n_tiles    = cfg_c_in  >> 4;  // C_in/16
    wire [C_OUT_W-1:0] n_out_blks = cfg_c_out >> 6;  // C_out/64

    // =========================================================================
    // Bias 暂存：ROWS=64个bias，每次tile_done时同步读出
    // 这里简化：bias在 out_blk 开始时预读到64个寄存器
    // =========================================================================
    reg signed [15:0] bias_reg [0:63];
    reg [5:0]         bias_load_cnt;
    reg               bias_loading;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            bias_loading <= 1'b0;
            bias_load_cnt<= 6'd0;
        end else if (bias_loading) begin
            if (b_rd_valid) begin
                bias_reg[bias_load_cnt] <= $signed(b_rd_data);
                bias_load_cnt <= bias_load_cnt + 6'd1;
                if (bias_load_cnt == 6'd63) begin
                    bias_loading  <= 1'b0;
                    bias_load_cnt <= 6'd0;
                end
            end
        end else if (state == S_IDLE && start) begin
            bias_loading <= 1'b1;
        end
    end

    // =========================================================================
    // bias_flat：将64个INT16 bias拼到1024-bit总线（64×16）
    // =========================================================================
    genvar bi;
    generate
        for (bi = 0; bi < 64; bi = bi + 1) begin : BIAS_FLAT
            assign pe_bias_flat[bi*16+:16] = bias_reg[bi];
        end
    endgenerate

    // =========================================================================
    // 主状态机：遍历 voxel × out_blk × tile
    // =========================================================================
    reg pe_ts_r, pe_td_r;
    reg feat_rd_pipeline;  // 标记feat/weight读已发出，等数据

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state       <= S_IDLE;
            done        <= 1'b0;
            vox_cnt     <= 0;
            tile_cnt    <= 0;
            out_blk_cnt <= 0;
            feat_rd_en  <= 1'b0;
            w_rd_en     <= 1'b0;
            b_rd_en     <= 1'b0;
            pe_ts_r     <= 1'b0;
            pe_td_r     <= 1'b0;
            feat_wb_valid<= 1'b0;
        end else begin
            done        <= 1'b0;
            feat_rd_en  <= 1'b0;
            w_rd_en     <= 1'b0;
            b_rd_en     <= 1'b0;
            pe_ts_r     <= 1'b0;
            pe_td_r     <= 1'b0;
            feat_wb_valid<= 1'b0;

            case (state)
                S_IDLE: begin
                    if (start && !bias_loading) begin
                        state       <= S_RD_FEAT;
                        vox_cnt     <= 0;
                        tile_cnt    <= 0;
                        out_blk_cnt <= 0;
                    end
                end

                S_RD_FEAT: begin
                    // 发出特征读请求：addr = vox_cnt*n_tiles + tile_cnt
                    feat_rd_addr <= vox_cnt * (n_tiles[7:0]) + tile_cnt[7:0];
                    feat_rd_en   <= 1'b1;
                    // 发出权重读请求：addr = (out_blk_cnt*64 + row) * n_tiles + tile_cnt
                    // 简化：addr = out_blk_cnt*n_tiles*64 + tile_cnt
                    // 由于权重行序与PE行对应，一次读16个（一个tile列）
                    w_rd_addr <= ({out_blk_cnt, 6'd0} * n_tiles) + tile_cnt;
                    w_rd_en   <= 1'b1;
                    state     <= S_COMPUTE;
                end

                S_COMPUTE: begin
                    // 等BRAM 1拍延迟，数据在本拍有效（feat_rd_valid/w_rd_valid）
                    if (feat_rd_valid && w_rd_valid) begin
                        // tile_start：第一个tile时发出
                        pe_ts_r <= (tile_cnt == 0);
                        state   <= S_WAIT_PE;
                        // 提前发下一tile的读请求（如果还有）
                        if (tile_cnt < n_tiles - 1) begin
                            tile_cnt <= tile_cnt + 1;
                            // pre-issue next read（流水化）
                        end else begin
                            pe_td_r  <= 1'b1;  // 最后一个tile，发done信号
                        end
                    end
                end

                S_WAIT_PE: begin
                    if (pe_out_valid) begin
                        state <= S_WB;
                    end
                end

                S_WB: begin
                    // 写回PE输出到feat_bank_mem
                    // 一次写16个INT8（低16ch）
                    feat_wb_addr  <= vox_cnt * (n_out_blks[7:0]) + out_blk_cnt[7:0];
                    feat_wb_valid <= 1'b1;
                    // 更新计数器
                    if (out_blk_cnt < n_out_blks - 1) begin
                        out_blk_cnt <= out_blk_cnt + 1;
                        tile_cnt    <= 0;
                        state       <= S_RD_FEAT;
                    end else begin
                        out_blk_cnt <= 0;
                        tile_cnt    <= 0;
                        if (vox_cnt < cfg_n - 1) begin
                            vox_cnt <= vox_cnt + 1;
                            state   <= S_RD_FEAT;
                        end else begin
                            state <= S_DONE;
                        end
                    end
                end

                S_DONE: begin
                    done  <= 1'b1;
                    state <= S_IDLE;
                end

                default: state <= S_IDLE;
            endcase
        end
    end

    // =========================================================================
    // 连接到PE阵列
    // 激活：feat_rd_flat（16×INT8）广播到64行（每行相同的16个输入）
    // 权重：w_rd_flat（16×INT8）送PE列
    // =========================================================================
    // 激活广播：PE 64行的输入均相同（当前voxel的16ch tile）
    // 这是标准矩阵向量乘的向量输入广播
    // pe_a_flat[r*8+:8] = feat_rd_flat[(r%16)*8+:8]（各行输入相同）
    genvar ri;
    generate
        for (ri = 0; ri < 64; ri = ri + 1) begin : ACT_BROADCAST
            assign pe_a_flat[ri*8+:8] = feat_rd_flat[(ri%16)*8+:8];
        end
    endgenerate

    // 权重直接连接
    assign pe_b_flat    = w_rd_flat[127:0];
    assign pe_a_valid   = feat_rd_valid;
    assign pe_b_valid   = w_rd_valid;
    assign pe_tile_start = pe_ts_r;
    assign pe_tile_done  = pe_td_r;

    // 写回：PE输出的低64*8=512bit，每次写16路（16个INT8）
    // 轮流写4次（64/16=4）来完成64个输出channel的写回
    assign feat_wb_flat     = pe_out_flat[127:0];     // 低16ch
    assign feat_wb_en_banks = feat_wb_valid ? 16'hFFFF : 16'h0000;

    // Bias
    // pe_bias_flat 已在上面用 bias_reg 拼好

endmodule
