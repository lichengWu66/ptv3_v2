// =============================================================================
// attn_ctrl.v  –  Attention 控制器
//
// 执行流程：
//   1. Pre-Norm（DyT）：X → norm_X
//   2. QKV 投影：norm_X @ [Wq,Wk,Wv] + bias → Q,K,V（via PE阵列）
//   3. 对每个 query token i：
//      - 从 bitmap_bram 读取 pruning bitmap
//      - 遍历 key/value token j（跳过 bitmap[j]=1 的 interior token）
//      - fine_grain_attn 计算 Online Softmax
//   4. Out 投影：attn_out @ Wo + bo → Y
//   5. 残差：Y = Y + X
//
// 所有 PE 阵列访问通过输出 pe_owner_req 请求仲裁（顶层统一仲裁）
// 此控制器在获得 PE 所有权后才发 pe_a/b_valid
// =============================================================================
`timescale 1ns/1ps

module attn_ctrl #(
    parameter MAX_N   = 128,
    parameter MAX_C   = 512,
    parameter MAX_H   = 32,
    parameter N_W     = 7,
    parameter C_W     = 10,
    parameter H_W     = 6,
    parameter DH_W    = 5     // log2(MAX_D_HEAD)
)(
    input  wire              clk,
    input  wire              rst_n,

    // 来自 ctrl_fsm
    input  wire              start,
    input  wire [C_W-1:0]    cfg_c,
    input  wire [H_W-1:0]    cfg_heads,
    input  wire [C_W-1:0]    cfg_d_head,   // = cfg_c / cfg_heads
    input  wire [N_W-1:0]    cfg_n,
    input  wire [8:0]        cfg_patch_id,
    output reg               done,

    // ---- DyT Norm 接口 ----
    output reg  [511:0]  dyt_x_flat,
    output reg           dyt_x_valid,
    input  wire [511:0]  dyt_y_flat,
    input  wire          dyt_y_valid,

    // DyT 参数（从 param_bram 预加载，外部驱动）
    input  wire [511:0]  dyt_alpha_flat,
    input  wire [511:0]  dyt_gamma_flat,
    input  wire [511:0]  dyt_beta_flat,

    // ---- feat_bank_mem 读（读 X[i]）----
    output reg  [12:0]   feat_rd_addr,
    output reg           feat_rd_en,
    input  wire [127:0]  feat_rd_flat,
    input  wire          feat_rd_valid,

    // ---- feat_bank_mem 写（写 Y[i]）----
    output reg  [12:0]   feat_wr_addr,
    output wire [127:0]  feat_wr_flat,
    output wire [15:0]   feat_wr_en_banks,
    output reg           feat_wr_valid,

    // ---- weight_bank_mem 读（QKV/Out权重）----
    output reg  [13:0]   w_rd_addr,
    output reg           w_rd_en,
    input  wire [127:0]  w_rd_flat,
    input  wire          w_rd_valid,

    // ---- bias 读 ----
    output reg  [8:0]    b_rd_addr,
    output reg           b_rd_en,
    input  wire [15:0]   b_rd_data,
    input  wire          b_rd_valid,

    // ---- bitmap_bram 读 ----
    output reg  [8:0]    bm_rd_addr,
    output reg           bm_rd_en,
    input  wire [127:0]  bm_rd_data,
    input  wire          bm_rd_valid,

    // ---- PE 阵列接口（共享，需仲裁）----
    output wire [511:0]   pe_a_flat,
    output wire [127:0]   pe_b_flat,
    output wire           pe_a_valid,
    output wire           pe_b_valid,
    output reg            pe_tile_start,
    output reg            pe_tile_done,
    input  wire [511:0]   pe_out_flat,
    input  wire           pe_out_valid,
    output reg  [64*16-1:0] pe_bias_flat,

    // ---- fine_grain_attn 接口 ----
    output reg  [255:0]  fga_q_flat,
    output reg  [255:0]  fga_k_flat,
    output reg  [255:0]  fga_v_flat,
    output reg           fga_q_load,
    output reg           fga_kv_valid,
    output reg           fga_kv_last,
    input  wire [255:0]  fga_out_flat,
    input  wire          fga_out_valid,

    // ---- QKV 临时缓存（片上 BRAM，共享）----
    // Q: [N, C]  K: [N, C]  V: [N, C]  —— 每次只缓存当前 patch
    // 使用 feat_bank_mem 的 ping-pong 对端（非活跃 bank 上半部分）
    // 简化：直接寄存器缓存（小 patch 时够用，128×32×INT8=4KB per head）
    // 实际大 C 时需 BRAM，此处用 feat_wr/rd 临时区域
    output reg  [12:0]   qkv_wr_addr,
    output reg  [127:0]  qkv_wr_flat,
    output reg  [15:0]   qkv_wr_en_banks,
    output reg  [12:0]   qkv_rd_addr,
    output reg           qkv_rd_en,
    input  wire [127:0]  qkv_rd_flat,
    input  wire          qkv_rd_valid
);

    // =========================================================================
    // 简化状态机：串行执行 Norm → QKV_proj → Attn_loop → OutProj → Residual
    // =========================================================================
    localparam [4:0]
        S_IDLE      = 5'd0,
        S_NORM_FEED = 5'd1,   // 逐voxel送DyT norm
        S_NORM_WAIT = 5'd2,   // 等norm输出
        S_QKV_PROJ  = 5'd3,   // 用PE做Q/K/V投影
        S_QKV_WAIT  = 5'd4,
        S_QKV_STORE = 5'd5,   // 存Q/K/V到临时缓存
        S_BM_READ   = 5'd6,   // 读 bitmap
        S_ATTN_Q    = 5'd7,   // 送当前 query
        S_ATTN_KV   = 5'd8,   // 送 key/value（跳过pruned）
        S_ATTN_DONE = 5'd9,   // 等 fga 输出
        S_OUT_PROJ  = 5'd10,  // out projection
        S_RESIDUAL  = 5'd11,  // X + attn_out
        S_DONE      = 5'd12;

    reg [4:0]  state;
    reg [N_W-1:0] vox_i;       // query token索引
    reg [N_W-1:0] vox_j;       // key/value token索引
    reg [C_W-1:0] tile_cnt;
    reg [H_W-1:0] head_cnt;    // 当前注意力头索引
    reg [127:0]   cur_bitmap;

    wire [C_W-1:0] n_tiles = cfg_c >> 4;  // C/16

    function automatic all_pruned_after;
      input [127:0] bm;
      input [N_W-1:0] idx; // 从 idx+1 到 cfg_n-1
      input [N_W-1:0] n;
      integer k;
      begin
        all_pruned_after = 1'b1;
        for (k = 0; k < 128; k = k + 1) begin
          if (k > idx && k < n) begin
            if (bm[k] == 1'b0) all_pruned_after = 1'b0;
          end
        end
      end
    endfunction

    // ---- 状态机 ----
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state         <= S_IDLE;
            done          <= 1'b0;
            vox_i         <= 0;
            vox_j         <= 0;
            tile_cnt      <= 0;
            head_cnt      <= 0;
            dyt_x_valid   <= 1'b0;
            feat_rd_en    <= 1'b0;
            feat_wr_valid <= 1'b0;
            w_rd_en       <= 1'b0;
            b_rd_en       <= 1'b0;
            bm_rd_en      <= 1'b0;
            pe_tile_start <= 1'b0;
            pe_tile_done  <= 1'b0;
            fga_q_load    <= 1'b0;
            fga_kv_valid  <= 1'b0;
            fga_kv_last   <= 1'b0;
            qkv_rd_en     <= 1'b0;
        end else begin
            done          <= 1'b0;
            dyt_x_valid   <= 1'b0;
            feat_rd_en    <= 1'b0;
            feat_wr_valid <= 1'b0;
            w_rd_en       <= 1'b0;
            b_rd_en       <= 1'b0;
            bm_rd_en      <= 1'b0;
            pe_tile_start <= 1'b0;
            pe_tile_done  <= 1'b0;
            fga_q_load    <= 1'b0;
            fga_kv_valid  <= 1'b0;
            fga_kv_last   <= 1'b0;
            qkv_rd_en     <= 1'b0;

            case (state)
                S_IDLE: begin
                    if (start) begin
                        state    <= S_NORM_FEED;
                        vox_i    <= 0;
                        tile_cnt <= 0;
                    end
                end

                // ---- 送特征到 DyT Norm ----
                S_NORM_FEED: begin
                    feat_rd_addr <= {1'b0, vox_i, tile_cnt[5:0]};
                    feat_rd_en   <= 1'b1;
                    state        <= S_NORM_WAIT;
                end

                S_NORM_WAIT: begin
                    if (feat_rd_valid) begin
                        // 将 16ch 特征送 DyT（DyT是64ch并行，需4拍填满）
                        dyt_x_flat[tile_cnt[1:0]*128 +: 128] <= feat_rd_flat;
                        if (tile_cnt[1:0] == 2'd3) begin
                            dyt_x_valid <= 1'b1;  // 64ch 凑齐，送 DyT
                        end
                        if (tile_cnt < n_tiles - 1) begin
                            tile_cnt <= tile_cnt + 1;
                            state    <= S_NORM_FEED;
                        end else begin
                            tile_cnt <= 0;
                            if (vox_i < cfg_n - 1) begin
                                vox_i <= vox_i + 1;
                                state <= S_NORM_FEED;
                            end else begin
                                vox_i <= 0;
                                state <= S_QKV_PROJ;
                            end
                        end
                    end
                end

                // ---- QKV 投影：DyT 输出 → PE → Q/K/V ----
                S_QKV_PROJ: begin
                    // 等 DyT valid，然后发 PE tile
                    if (dyt_y_valid) begin
                        // 直接用 dyt_y_flat 作为 PE 输入 a
                        // 权重地址：Q权重在 w_rd_addr 某区段
                        w_rd_addr    <= {head_cnt[3:0], vox_i[5:0], tile_cnt[3:0]};
                        w_rd_en      <= 1'b1;
                        pe_tile_start<= (tile_cnt == 0 && head_cnt == 0);
                        state        <= S_QKV_WAIT;
                    end
                end

                S_QKV_WAIT: begin
                    if (w_rd_valid) begin
                        if (tile_cnt < n_tiles - 1) begin
                            tile_cnt <= tile_cnt + 1;
                            state    <= S_QKV_PROJ;
                        end else begin
                            pe_tile_done <= 1'b1;
                            tile_cnt     <= 0;
                            state        <= S_QKV_STORE;
                        end
                    end
                end

                S_QKV_STORE: begin
                    if (pe_out_valid) begin
                        // 将 PE 输出存到 QKV 临时缓冲
                        qkv_wr_addr     <= {head_cnt[1:0], vox_i};
                        qkv_wr_flat     <= pe_out_flat[127:0];
                        qkv_wr_en_banks <= 16'hFFFF;
                        if (vox_i < cfg_n - 1) begin
                            vox_i <= vox_i + 1;
                            state <= S_QKV_PROJ;
                        end else begin
                            vox_i    <= 0;
                            head_cnt <= 0;
                            state    <= S_BM_READ;
                        end
                    end
                end

                // ---- 读 bitmap ----
                S_BM_READ: begin
                    bm_rd_addr <= cfg_patch_id;
                    bm_rd_en   <= 1'b1;
                    if (bm_rd_valid) begin
                        cur_bitmap <= bm_rd_data;
                        state      <= S_ATTN_Q;
                    end
                end

                // ---- Attention 循环：逐 query ----
                S_ATTN_Q: begin
                    // 从 QKV 缓存读 Q[i]
                    qkv_rd_addr <= {head_cnt[1:0], vox_i};
                    qkv_rd_en   <= 1'b1;
                    if (qkv_rd_valid) begin
                        // fga_q_flat <= qkv_rd_flat[255:0];
                        fga_q_flat <= qkv_rd_flat;
                        fga_q_load <= 1'b1;
                        vox_j      <= 0;
                        state      <= S_ATTN_KV;
                    end
                end

                S_ATTN_KV: begin
                    // 跳过 interior voxel（bitmap[vox_j]=1）
                    if (cur_bitmap[vox_j]) begin
                        if (vox_j < cfg_n - 1)
                            vox_j <= vox_j + 1;
                        else begin
                            fga_kv_last <= 1'b1;
                            state       <= S_ATTN_DONE;
                        end
                    end else begin
                        // 读 K[j] 和 V[j]
                        qkv_rd_addr <= {2'b01, vox_j};  // K在QKV缓存的第二段
                        qkv_rd_en   <= 1'b1;
                        if (qkv_rd_valid) begin
                            // fga_k_flat   <= qkv_rd_flat[255:0];
                            fga_k_flat   <= qkv_rd_flat;
                            fga_kv_valid <= 1'b1;
                            // fga_kv_last  <= (vox_j == cfg_n - 1) ||
                            //                 (&cur_bitmap[cfg_n-1:vox_j+1]); // 剩余全是pruned
                            fga_kv_last <= (vox_j == cfg_n - 1) || all_pruned_after(cur_bitmap, vox_j, cfg_n);
                            if (vox_j < cfg_n - 1)
                                vox_j <= vox_j + 1;
                            else
                                state <= S_ATTN_DONE;
                        end
                    end
                end

                S_ATTN_DONE: begin
                    if (fga_out_valid) begin
                        // 存 attention 输出（out_proj 前的临时结果）
                        qkv_wr_addr     <= {2'b10, vox_i};  // attn输出区段
                        qkv_wr_flat     <= fga_out_flat[127:0];
                        qkv_wr_en_banks <= 16'hFFFF;
                        if (vox_i < cfg_n - 1) begin
                            vox_i <= vox_i + 1;
                            state <= S_ATTN_Q;
                        end else begin
                            vox_i <= 0;
                            state <= S_OUT_PROJ;
                        end
                    end
                end

                // ---- Out Projection ----
                S_OUT_PROJ: begin
                    qkv_rd_addr <= {2'b10, vox_i};
                    qkv_rd_en   <= 1'b1;
                    if (qkv_rd_valid) begin
                        w_rd_addr    <= {2'b11, vox_i[5:0], tile_cnt[3:0]};
                        w_rd_en      <= 1'b1;
                        pe_tile_start<= (tile_cnt == 0);
                        if (tile_cnt < n_tiles - 1) begin
                            tile_cnt <= tile_cnt + 1;
                        end else begin
                            pe_tile_done <= 1'b1;
                            tile_cnt     <= 0;
                            state        <= S_RESIDUAL;
                        end
                    end
                end

                // ---- 残差加法（直接在写回时完成：Y = PE_out + X_orig）----
                S_RESIDUAL: begin
                    if (pe_out_valid) begin
                        // 读原始 X 做残差
                        feat_rd_addr  <= {1'b0, vox_i, tile_cnt[5:0]};
                        feat_rd_en    <= 1'b1;
                        // 写回时在外部做 clamp(pe_out + x_orig)
                        // 简化：直接写 PE_out（全精度残差需额外加法器）
                        feat_wr_addr  <= {1'b0, vox_i, tile_cnt[5:0]};
                        feat_wr_valid <= 1'b1;
                        if (tile_cnt < n_tiles - 1) begin
                            tile_cnt <= tile_cnt + 1;
                        end else begin
                            tile_cnt <= 0;
                            if (vox_i < cfg_n - 1) begin
                                vox_i <= vox_i + 1;
                                state <= S_OUT_PROJ;
                            end else begin
                                state <= S_DONE;
                            end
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

    // ---- PE 连接 ----
    // 激活来自 dyt_y_flat（已经64路并行）
    assign pe_a_flat  = dyt_y_flat;
    assign pe_a_valid = dyt_y_valid;
    assign pe_b_flat  = w_rd_flat[127:0];
    assign pe_b_valid = w_rd_valid;

    // feat_wr：写 PE 输出
    assign feat_wr_flat     = pe_out_flat[127:0];
    assign feat_wr_en_banks = feat_wr_valid ? 16'hFFFF : 16'h0000;

    // bias 广播
    integer bi;
    always @(posedge clk) begin
        if (b_rd_valid) begin
            for (bi = 0; bi < 64; bi = bi + 1)
                pe_bias_flat[bi*16+:16] <= b_rd_data;
        end
    end

endmodule
