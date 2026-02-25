// =============================================================================
// ctrl_fsm.v  –  全局控制状态机
//
// 调度顺序：
//   [ENC] 对每个 stage（0..4）：
//     对每个 patch（0..N_patch-1）：
//       对每个 block（0..depth-1）：
//         1. 预加载权重+bias 到 weight_bank_mem
//         2. 填充特征到 feat_bank_mem（Ping-Pong）
//         3. 执行：CPE → Pre-Norm → Attn → MLP
//         4. 写回特征到 DDR
//   [DEC] 类似，额外处理skip connection上采样
//
// PTv3 参数：
//   enc_depths   = [2,2,2,6,2]
//   enc_channels = [32,64,128,256,512]
//   enc_heads    = [2,4,8,16,32]
//   dec_depths   = [2,2,2,2]
//   dec_channels = [64,64,128,256]
//   dec_heads    = [4,4,8,16]
//   patch_size   = 128
// =============================================================================
`timescale 1ns/1ps

module ctrl_fsm (
    input  wire        clk,
    input  wire        rst_n,

    // 系统控制
    input  wire        start,
    output reg         done,

    // ---- 对外配置输出（驱动各子模块）----
    output reg  [9:0]  cur_c,         // 当前通道数
    output reg  [5:0]  cur_heads,     // 当前注意力头数
    output reg  [9:0]  cur_d_head,    // 头维度 = cur_c / cur_heads
    output reg  [7:0]  cur_depth,     // 当前stage的block深度
    output reg  [9:0]  cur_n_patch,   // 当前stage的patch数
    output reg         in_encoder,    // 1=编码器，0=解码器
    output reg  [2:0]  cur_stage,     // 当前阶段索引

    // ---- DDR 读地址（特征）----
    output reg  [39:0] feat_ddr_rd_addr,
    output reg  [7:0]  feat_ddr_rd_len,
    output reg         feat_ddr_rd_req,
    input  wire        feat_ddr_rd_ack,

    // ---- DDR 写地址（特征）----
    output reg  [39:0] feat_ddr_wr_addr,
    output reg  [7:0]  feat_ddr_wr_len,
    output reg         feat_ddr_wr_req,
    input  wire        feat_ddr_wr_ack,

    // ---- DDR 读地址（权重+bias）----
    output reg  [39:0] weight_ddr_rd_addr,
    output reg  [7:0]  weight_ddr_rd_len,
    output reg         weight_ddr_rd_req,
    input  wire        weight_ddr_rd_ack,

    // ---- Ping-Pong 控制 ----
    output reg         pp_swap,       // 请求交换ping-pong
    input  wire        pp_swap_done,

    // ---- 子模块启动信号 ----
    output reg         cpe_start,     // 启动CPE（SpConv）
    input  wire        cpe_done,
    output reg         attn_start,    // 启动Attention
    input  wire        attn_done,
    output reg         mlp_start,     // 启动MLP
    input  wire        mlp_done
);

    // =========================================================================
    // 网络配置 ROM（初始化为PTv3参数）
    // =========================================================================
    reg [9:0] enc_ch   [0:4]; // 通道数
    reg [5:0] enc_h    [0:4]; // 头数
    reg [2:0] enc_dep  [0:4]; // block深度
    reg [9:0] enc_np   [0:4]; // patch数（基于100k点云估算）

    reg [9:0] dec_ch   [0:3];
    reg [5:0] dec_h    [0:3];
    reg [2:0] dec_dep  [0:3];
    reg [9:0] dec_np   [0:3];

    initial begin
        enc_ch [0]=10'd32;  enc_h[0]=6'd2;  enc_dep[0]=3'd2; enc_np[0]=10'd782;
        enc_ch [1]=10'd64;  enc_h[1]=6'd4;  enc_dep[1]=3'd2; enc_np[1]=10'd196;
        enc_ch [2]=10'd128; enc_h[2]=6'd8;  enc_dep[2]=3'd2; enc_np[2]=10'd49;
        enc_ch [3]=10'd256; enc_h[3]=6'd16; enc_dep[3]=3'd6; enc_np[3]=10'd13;
        enc_ch [4]=10'd512; enc_h[4]=6'd32; enc_dep[4]=3'd2; enc_np[4]=10'd4;

        dec_ch [0]=10'd256; dec_h[0]=6'd16; dec_dep[0]=3'd2; dec_np[0]=10'd13;
        dec_ch [1]=10'd128; dec_h[1]=6'd8;  dec_dep[1]=3'd2; dec_np[1]=10'd49;
        dec_ch [2]=10'd64;  dec_h[2]=6'd4;  dec_dep[2]=3'd2; dec_np[2]=10'd196;
        dec_ch [3]=10'd64;  dec_h[3]=6'd4;  dec_dep[3]=3'd2; dec_np[3]=10'd782;
    end

    // =========================================================================
    // DDR 地址映射（字节地址）
    // 编码器特征：BASE_ENC + stage*STAGE_STRIDE + patch*PATCH_STRIDE
    // 权重：BASE_W + 按stage/block/layer的偏移
    // =========================================================================
    localparam BASE_ENC = 40'h00_0000_0000;
    localparam BASE_DEC = 40'h04_0000_0000;
    localparam BASE_W   = 40'h08_0000_0000;
    localparam STAGE_STRIDE = 40'h00_0100_0000; // 16MB/stage（足够最大stage）
    localparam PATCH_STRIDE = 40'h00_0000_0100; // 128 voxels × 最大512ch × 1B = 64KB (256byte addr)
    localparam W_BLK_STRIDE = 40'h00_0001_0000; // 64KB/block

    // =========================================================================
    // 主状态机
    // =========================================================================
    localparam [4:0]
        ST_IDLE       = 5'd0,
        ST_SETUP      = 5'd1,
        ST_LD_WEIGHT  = 5'd2,
        ST_LD_FEAT    = 5'd3,
        ST_PP_SWAP    = 5'd4,
        ST_CPE        = 5'd5,
        ST_ATTN       = 5'd6,
        ST_MLP        = 5'd7,
        ST_STORE_FEAT = 5'd8,
        ST_NXT_BLOCK  = 5'd9,
        ST_NXT_PATCH  = 5'd10,
        ST_NXT_STAGE  = 5'd11,
        ST_DEC_SETUP  = 5'd12,
        ST_DONE       = 5'd13;

    reg [4:0] state;
    reg [2:0] stage_idx;
    reg [9:0] patch_idx;
    reg [7:0] block_idx;

    reg [39:0] weight_offset;  // 当前权重偏移

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state             <= ST_IDLE;
            done              <= 1'b0;
            cpe_start         <= 1'b0;
            attn_start        <= 1'b0;
            mlp_start         <= 1'b0;
            pp_swap           <= 1'b0;
            feat_ddr_rd_req   <= 1'b0;
            feat_ddr_wr_req   <= 1'b0;
            weight_ddr_rd_req <= 1'b0;
            in_encoder        <= 1'b1;
            stage_idx         <= 3'd0;
            patch_idx         <= 10'd0;
            block_idx         <= 8'd0;
            weight_offset     <= 40'd0;
        end else begin
            // 默认清脉冲信号
            cpe_start         <= 1'b0;
            attn_start        <= 1'b0;
            mlp_start         <= 1'b0;
            pp_swap           <= 1'b0;
            feat_ddr_rd_req   <= 1'b0;
            feat_ddr_wr_req   <= 1'b0;
            weight_ddr_rd_req <= 1'b0;
            done              <= 1'b0;

            case (state)
                ST_IDLE: begin
                    if (start) begin
                        state      <= ST_SETUP;
                        stage_idx  <= 3'd0;
                        patch_idx  <= 10'd0;
                        block_idx  <= 8'd0;
                        in_encoder <= 1'b1;
                        weight_offset <= 40'd0;
                    end
                end

                ST_SETUP: begin
                    // 配置当前stage参数
                    if (in_encoder) begin
                        cur_c      <= enc_ch [stage_idx];
                        cur_heads  <= enc_h  [stage_idx];
                        cur_d_head <= enc_ch [stage_idx] / enc_h[stage_idx];
                        cur_depth  <= {5'd0, enc_dep[stage_idx]};
                        cur_n_patch<= enc_np [stage_idx];
                        cur_stage  <= stage_idx;
                    end else begin
                        cur_c      <= dec_ch [stage_idx[1:0]];
                        cur_heads  <= dec_h  [stage_idx[1:0]];
                        cur_d_head <= dec_ch [stage_idx[1:0]] / dec_h[stage_idx[1:0]];
                        cur_depth  <= {5'd0, dec_dep[stage_idx[1:0]]};
                        cur_n_patch<= dec_np [stage_idx[1:0]];
                        cur_stage  <= stage_idx;
                    end
                    state <= ST_LD_WEIGHT;
                end

                ST_LD_WEIGHT: begin
                    // 发起权重+bias的DDR读请求
                    weight_ddr_rd_addr <= BASE_W + weight_offset;
                    weight_ddr_rd_len  <= 8'd255;  // 最大突发
                    weight_ddr_rd_req  <= 1'b1;
                    if (weight_ddr_rd_ack) begin
                        weight_offset <= weight_offset + W_BLK_STRIDE;
                        state <= ST_LD_FEAT;
                    end
                end

                ST_LD_FEAT: begin
                    // 填充当前patch特征到非活跃ping-pong bank
                    feat_ddr_rd_addr <= (in_encoder ? BASE_ENC : BASE_DEC)
                                      + stage_idx * STAGE_STRIDE
                                      + patch_idx * PATCH_STRIDE;
                    feat_ddr_rd_len  <= 8'd15;  // 128voxel × C字节 / 64B = C/8 beats
                    feat_ddr_rd_req  <= 1'b1;
                    if (feat_ddr_rd_ack)
                        state <= ST_PP_SWAP;
                end

                ST_PP_SWAP: begin
                    pp_swap <= 1'b1;
                    if (pp_swap_done)
                        state <= ST_CPE;
                end

                ST_CPE: begin
                    cpe_start <= 1'b1;
                    if (cpe_done)
                        state <= ST_ATTN;
                end

                ST_ATTN: begin
                    attn_start <= 1'b1;
                    if (attn_done)
                        state <= ST_MLP;
                end

                ST_MLP: begin
                    mlp_start <= 1'b1;
                    if (mlp_done)
                        state <= ST_STORE_FEAT;
                end

                ST_STORE_FEAT: begin
                    feat_ddr_wr_addr <= (in_encoder ? BASE_ENC : BASE_DEC)
                                      + stage_idx * STAGE_STRIDE
                                      + patch_idx * PATCH_STRIDE;
                    feat_ddr_wr_len  <= 8'd15;
                    feat_ddr_wr_req  <= 1'b1;
                    if (feat_ddr_wr_ack)
                        state <= ST_NXT_BLOCK;
                end

                ST_NXT_BLOCK: begin
                    if (block_idx < cur_depth - 8'd1) begin
                        block_idx <= block_idx + 8'd1;
                        state     <= ST_LD_WEIGHT;  // 下一个block换权重
                    end else begin
                        block_idx <= 8'd0;
                        state     <= ST_NXT_PATCH;
                    end
                end

                ST_NXT_PATCH: begin
                    if (patch_idx < cur_n_patch - 10'd1) begin
                        patch_idx <= patch_idx + 10'd1;
                        block_idx <= 8'd0;
                        // 同一stage的不同patch共用同一套权重，不需重新加载
                        state     <= ST_LD_FEAT;
                    end else begin
                        patch_idx <= 10'd0;
                        state     <= ST_NXT_STAGE;
                    end
                end

                ST_NXT_STAGE: begin
                    if (in_encoder) begin
                        if (stage_idx < 3'd4) begin
                            stage_idx <= stage_idx + 3'd1;
                            state     <= ST_SETUP;
                        end else begin
                            stage_idx  <= 3'd0;
                            in_encoder <= 1'b0;
                            state      <= ST_DEC_SETUP;
                        end
                    end else begin
                        if (stage_idx < 3'd3) begin
                            stage_idx <= stage_idx + 3'd1;
                            state     <= ST_SETUP;
                        end else begin
                            state <= ST_DONE;
                        end
                    end
                end

                ST_DEC_SETUP: begin
                    stage_idx <= 3'd0;
                    state     <= ST_SETUP;
                end

                ST_DONE: begin
                    done  <= 1'b1;
                    state <= ST_IDLE;
                end

                default: state <= ST_IDLE;
            endcase
        end
    end

endmodule
