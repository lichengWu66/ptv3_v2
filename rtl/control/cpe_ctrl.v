// =============================================================================
// cpe_ctrl.v  –  CPE（Context Point Encoding）控制器
//
// 负责执行 Contextual Position Encoding（即稀疏卷积 + 位置感知）：
//   Phase 0 BUILD  : 将 128 个 voxel 坐标写入 spatial_reg3d
//   Phase 1 QUERY  : 逐 voxel 查询 26邻居，喂 bitmap_builder
//   Phase 2 CONV   : 对非裁剪 voxel 对，用 PE 阵列做 SpConv 聚合
//   Phase 3 DONE   : 通知上层
//
// CPE 的 SpConv 相当于 Y[i] += W_kernel * X[j]，j ∈ neighbors(i)
// 每个 voxel 对占用 ceil(C_in/16) 个 tile
// PE 阵列模式：SpConv（激活=X[j]，权重=kernel_weights）
//
// 输出连接到：
//   - spatial_reg3d（写/查询端口）
//   - bitmap_builder（输入邻居计数和 voxel id）
//   - feat_bank_mem（读 X[j]，写 Y[i]）
//   - weight_bank_mem（读 kernel weights）
//   - pe_array（驱动 a/b/tile_start/tile_done/bias）
//   - bitmap_bram（写 bitmap 结果）
// =============================================================================
`timescale 1ns/1ps

module cpe_ctrl #(
    parameter MAX_N  = 128,
    parameter MAX_C  = 512,
    parameter N_W    = 7,
    parameter C_W    = 10
)(
    input  wire              clk,
    input  wire              rst_n,

    // 来自 ctrl_fsm
    input  wire              start,
    input  wire [C_W-1:0]    cfg_c_in,   // 输入通道数（16的倍数）
    input  wire [N_W-1:0]    cfg_n,      // voxel 数量（通常=128）
    input  wire [8:0]        cfg_patch_id, // 当前 patch 索引（写 bitmap_bram 地址）
    output reg               done,

    // ---- spatial_reg3d 写端口 ----
    output reg  [3:0]  sp_wr_x, sp_wr_y, sp_wr_z,
    output reg  [6:0]  sp_wr_id,
    output reg         sp_wr_en,
    output reg         sp_wr_clear,

    // ---- spatial_reg3d 查询端口 ----
    output reg  [3:0]  sp_q_x, sp_q_y, sp_q_z,
    output reg         sp_q_valid,

    // ---- spatial_reg3d 查询结果（输入）----
    input  wire [127:0] sp_nbr_mask,
    input  wire         sp_nbr_valid,
    input  wire [6:0]   sp_nbr_count,

    // ---- bitmap_builder ----
    output reg  [6:0]  bld_voxel_id,
    output reg         bld_count_valid,
    output reg         bld_patch_clear,

    // ---- bitmap_builder 输出 ----
    input  wire [127:0] bld_bitmap,
    input  wire         bld_bitmap_done,

    // ---- bitmap_bram 写端口 ----
    output reg  [8:0]   bm_wr_addr,
    output wire [127:0] bm_wr_data,
    output reg          bm_wr_en,

    // ---- feat_bank_mem 读端口（读 X[j] 邻居特征）----
    output reg  [12:0]  feat_rd_addr,
    output reg          feat_rd_en,
    input  wire [127:0] feat_rd_flat,   // 16×INT8
    input  wire         feat_rd_valid,

    // ---- feat_bank_mem 写端口（写回 Y[i]）----
    output reg  [12:0]  feat_wr_addr,
    output wire [127:0] feat_wr_flat,   // 16×INT8
    output wire [15:0]  feat_wr_en_banks,
    output reg          feat_wr_valid,

    // ---- weight_bank_mem 读端口 ----
    output reg  [13:0]  w_rd_addr,
    output reg          w_rd_en,
    input  wire [127:0] w_rd_flat,
    input  wire         w_rd_valid,

    // ---- bias BRAM 读端口 ----
    output reg  [8:0]   b_rd_addr,
    output reg          b_rd_en,
    input  wire [15:0]  b_rd_data,
    input  wire         b_rd_valid,

    // ---- PE 阵列接口（平坦总线）----
    output wire [511:0]   pe_a_flat,
    output wire [127:0]   pe_b_flat,
    output wire           pe_a_valid,
    output wire           pe_b_valid,
    output reg            pe_tile_start,
    output reg            pe_tile_done,
    input  wire [511:0]   pe_out_flat,    // 64×INT8
    input  wire           pe_out_valid,

    // ---- bias 总线（接 PE）----
    output reg  [64*16-1:0] pe_bias_flat,

    // ---- voxel 坐标 BRAM（外部提供，CPE 阶段从这里读坐标）----
    // 存储格式：每个 voxel 占 12bits：{x[3:0], y[3:0], z[3:0]}
    output reg  [6:0]   coord_rd_addr,  // voxel_id
    output reg          coord_rd_en,
    input  wire [11:0]  coord_rd_data,  // {x[3:0],y[3:0],z[3:0]}
    input  wire         coord_rd_valid
);

    // =========================================================================
    // 状态机
    // =========================================================================
    localparam [3:0]
        S_IDLE       = 4'd0,
        S_CLEAR      = 4'd1,   // 清零 spatial_reg3d
        S_BUILD_RD   = 4'd2,   // 读坐标
        S_BUILD_WR   = 4'd3,   // 写入 spatial_reg3d
        S_QUERY_RD   = 4'd4,   // 读坐标（for query）
        S_QUERY_WAIT = 4'd5,   // 等邻居查询结果
        S_CONV_FEAT  = 4'd6,   // 读 X[j] 特征
        S_CONV_PE    = 4'd7,   // 等 PE 计算
        S_CONV_WB    = 4'd8,   // 写回 Y[i]
        S_BM_WR      = 4'd9,   // 写 bitmap_bram
        S_DONE       = 4'd10;

    reg [3:0]  state;
    reg [N_W-1:0] vox_cnt;    // 当前处理的 voxel 索引
    reg [C_W-1:0] tile_cnt;   // 当前 tile（每16ch为一tile）
    reg [6:0]  nbr_scan_pos;  // 邻居掩码扫描位置
    reg [127:0] cur_nbr_mask; // 当前 voxel 的邻居掩码（锁存）
    reg [N_W-1:0] nbr_vox_id; // 当前正在聚合的邻居 voxel id

    wire [C_W-1:0] n_tiles = cfg_c_in >> 4;  // C/16

    // =========================================================================
    // 邻居掩码：找最低有效位（优先级编码器）
    // =========================================================================
    wire [6:0] first_nbr_id;  // 邻居掩码中第一个为1的位索引
    wire       has_nbr;

    // 7级优先级编码器（128-bit）
    // 找最低位：用 cur_nbr_mask & (-cur_nbr_mask)
    wire [127:0] first_nbr_one_hot = cur_nbr_mask & (~cur_nbr_mask + 128'd1);

    // 编码 one-hot → 7-bit 索引
    wire [6:0] nbr_enc;
    assign nbr_enc[0] = |{first_nbr_one_hot[127:64]};  // bit >= 64
    // 简化：用 casez 在 case 块中处理（综合工具会优化为LUT树）
    // 实际使用计数器逐位扫描（更简洁，每拍处理一个邻居）

    assign has_nbr = |cur_nbr_mask;

    // 逐位扫描：nbr_scan_pos 指向当前检测位
    // 当 cur_nbr_mask[nbr_scan_pos]==1 时处理该邻居，然后清掉该位
    wire cur_nbr_valid = cur_nbr_mask[nbr_scan_pos];

    // =========================================================================
    // 主状态机
    // =========================================================================
    reg [1:0] build_delay;  // 坐标BRAM读延迟计数

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state          <= S_IDLE;
            done           <= 1'b0;
            vox_cnt        <= 0;
            tile_cnt       <= 0;
            nbr_scan_pos   <= 7'd0;
            cur_nbr_mask   <= 128'd0;
            sp_wr_en       <= 1'b0;
            sp_wr_clear    <= 1'b0;
            sp_q_valid     <= 1'b0;
            bld_count_valid<= 1'b0;
            bld_patch_clear<= 1'b0;
            bm_wr_en       <= 1'b0;
            feat_rd_en     <= 1'b0;
            feat_wr_valid  <= 1'b0;
            w_rd_en        <= 1'b0;
            b_rd_en        <= 1'b0;
            pe_tile_start  <= 1'b0;
            pe_tile_done   <= 1'b0;
            coord_rd_en    <= 1'b0;
            build_delay    <= 2'd0;
        end else begin
            // 默认清单周期脉冲
            sp_wr_en       <= 1'b0;
            sp_wr_clear    <= 1'b0;
            sp_q_valid     <= 1'b0;
            bld_count_valid<= 1'b0;
            bld_patch_clear<= 1'b0;
            bm_wr_en       <= 1'b0;
            feat_rd_en     <= 1'b0;
            feat_wr_valid  <= 1'b0;
            w_rd_en        <= 1'b0;
            b_rd_en        <= 1'b0;
            pe_tile_start  <= 1'b0;
            pe_tile_done   <= 1'b0;
            coord_rd_en    <= 1'b0;
            done           <= 1'b0;

            case (state)
                S_IDLE: begin
                    if (start) begin
                        state          <= S_CLEAR;
                        vox_cnt        <= 0;
                        tile_cnt       <= 0;
                        nbr_scan_pos   <= 7'd0;
                        bld_patch_clear<= 1'b1;
                    end
                end

                S_CLEAR: begin
                    sp_wr_clear <= 1'b1;
                    state       <= S_BUILD_RD;
                    vox_cnt     <= 0;
                end

                // ---- BUILD 阶段：读坐标 → 写 spatial_reg3d ----
                S_BUILD_RD: begin
                    coord_rd_addr <= vox_cnt;
                    coord_rd_en   <= 1'b1;
                    build_delay   <= 2'd0;
                    state         <= S_BUILD_WR;
                end

                S_BUILD_WR: begin
                    if (coord_rd_valid) begin
                        sp_wr_x  <= coord_rd_data[11:8];
                        sp_wr_y  <= coord_rd_data[ 7:4];
                        sp_wr_z  <= coord_rd_data[ 3:0];
                        sp_wr_id <= vox_cnt;
                        sp_wr_en <= 1'b1;
                        if (vox_cnt < cfg_n - 1) begin
                            vox_cnt <= vox_cnt + 1;
                            state   <= S_BUILD_RD;
                        end else begin
                            vox_cnt <= 0;
                            state   <= S_QUERY_RD;
                        end
                    end
                end

                // ---- QUERY 阶段：读坐标 → 查询邻居 → 喂 bitmap_builder ----
                S_QUERY_RD: begin
                    coord_rd_addr <= vox_cnt;
                    coord_rd_en   <= 1'b1;
                    state         <= S_QUERY_WAIT;
                end

                S_QUERY_WAIT: begin
                    if (coord_rd_valid) begin
                        sp_q_x     <= coord_rd_data[11:8];
                        sp_q_y     <= coord_rd_data[ 7:4];
                        sp_q_z     <= coord_rd_data[ 3:0];
                        sp_q_valid <= 1'b1;
                    end
                    // 等 spatial_reg3d 1拍返回邻居
                    if (sp_nbr_valid) begin
                        // 喂 bitmap_builder
                        bld_voxel_id    <= vox_cnt;
                        bld_count_valid <= 1'b1;
                        // 锁存邻居掩码，准备 CONV 阶段
                        cur_nbr_mask    <= sp_nbr_mask;
                        nbr_scan_pos    <= 7'd0;
                        tile_cnt        <= 0;
                        state           <= S_CONV_FEAT;
                    end
                end

                // ---- CONV 阶段：遍历邻居，逐tile聚合 ----
                S_CONV_FEAT: begin
                    if (!has_nbr) begin
                        // 该voxel无邻居，跳到下一个
                        if (vox_cnt < cfg_n - 1) begin
                            vox_cnt <= vox_cnt + 1;
                            tile_cnt<= 0;
                            state   <= S_QUERY_RD;
                        end else begin
                            state   <= S_BM_WR;
                        end
                    end else begin
                        // 读邻居 X[nbr_scan_pos] 的第 tile_cnt 个tile
                        feat_rd_addr <= {1'b0, nbr_scan_pos[5:0], tile_cnt[5:0]};  // bank偏移
                        feat_rd_en   <= 1'b1;
                        // 读对应权重
                        w_rd_addr    <= {vox_cnt[5:0], tile_cnt[7:0]};
                        w_rd_en      <= 1'b1;
                        // 读 bias（每个输出voxel一次）
                        if (tile_cnt == 0 && nbr_scan_pos == 7'd0) begin
                            b_rd_addr <= {2'b00, vox_cnt};
                            b_rd_en   <= 1'b1;
                        end
                        state <= S_CONV_PE;
                    end
                end

                S_CONV_PE: begin
                    if (feat_rd_valid && w_rd_valid) begin
                        pe_tile_start <= (tile_cnt == 0 && nbr_scan_pos == 7'd0);
                        // 最后一个邻居的最后一个tile
                        if (tile_cnt == n_tiles - 1 && !has_nbr) begin
                            pe_tile_done <= 1'b1;
                        end
                        if (tile_cnt < n_tiles - 1) begin
                            tile_cnt <= tile_cnt + 1;
                            state    <= S_CONV_FEAT;
                        end else begin
                            // 清掉当前邻居位，扫描下一位
                            cur_nbr_mask[nbr_scan_pos] <= 1'b0;
                            tile_cnt <= 0;
                            // 找下一个有效邻居
                            nbr_scan_pos <= nbr_scan_pos + 7'd1;
                            state <= S_CONV_FEAT;
                        end
                    end
                end

                S_CONV_WB: begin
                    if (pe_out_valid) begin
                        feat_wr_addr  <= {1'b0, vox_cnt[5:0], tile_cnt[5:0]};
                        feat_wr_valid <= 1'b1;
                        state         <= S_CONV_FEAT;
                    end
                end

                // ---- bitmap 写回 ----
                S_BM_WR: begin
                    if (bld_bitmap_done) begin
                        bm_wr_addr <= cfg_patch_id;
                        bm_wr_en   <= 1'b1;
                        state      <= S_DONE;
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
    // 连接 PE 阵列输入（PE 激活=邻居特征，权重=kernel）
    // =========================================================================
    // 激活广播：feat_rd_flat（16×INT8）扩展到64行（每行相同）
    genvar ri;
    generate
        for (ri = 0; ri < 64; ri = ri + 1) begin : GEN_A
            assign pe_a_flat[ri*8+:8] = feat_rd_flat[(ri % 16)*8+:8];
        end
    endgenerate

    assign pe_a_valid = feat_rd_valid;
    assign pe_b_flat  = w_rd_flat[127:0];
    assign pe_b_valid = w_rd_valid;

    // bias_flat：将 b_rd_data 广播给所有64行（SpConv共用一个bias）
    // 实际应每输出通道独立，此处简化为同一个bias广播（b_rd_data是第一个通道的bias）
    genvar bi;
    generate
        for (bi = 0; bi < 64; bi = bi + 1) begin : GEN_BIAS
            always @(posedge clk) begin
                if (b_rd_valid)
                    pe_bias_flat[bi*16+:16] <= b_rd_data;
            end
        end
    endgenerate

    // PE 写回特征
    assign feat_wr_flat      = pe_out_flat[127:0];  // 低16ch
    assign feat_wr_en_banks  = feat_wr_valid ? 16'hFFFF : 16'h0000;

    // bitmap
    assign bm_wr_data = bld_bitmap;

endmodule
