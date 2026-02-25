// =============================================================================
// mlp_ctrl.v  –  MLP 控制器（FFN：Pre-Norm → FC1 → GELU → FC2 → Residual）
//
// FC1：[N, C] × [C, 4C]^T + b → [N, 4C]
// FC2：[N, 4C] × [4C, C]^T + b → [N, C]
//
// 这里 4C 是 expand 后的 hidden dim（PTv3 MLP ratio=4）
// GELU 通过 lut_engine 逐元素计算（时间复用同一个lut_engine流水）
// 残差：Y = FC2_out + X_orig
//
// 为控制资源，GELU 复用 DyT 的 lut_engine 实例，但func_sel改为 GELU（01）
// mlp_ctrl 输出 gelu_x_flat/valid，接收 dyt_y_flat/valid（func_sel 由顶层控制）
// =============================================================================
`timescale 1ns/1ps

module mlp_ctrl #(
    parameter MAX_N  = 128,
    parameter MAX_C  = 512,
    parameter N_W    = 7,
    parameter C_W    = 10
)(
    input  wire              clk,
    input  wire              rst_n,

    input  wire              start,
    input  wire [C_W-1:0]    cfg_c,
    input  wire [N_W-1:0]    cfg_n,
    output reg               done,

    // ---- DyT Norm（Pre-Norm，func_sel=Tanh）----
    output reg  [511:0]      dyt_x_flat,
    output reg               dyt_x_valid,
    input  wire [511:0]      dyt_y_flat,
    input  wire              dyt_y_valid,
    input  wire [511:0]      dyt_alpha_flat,
    input  wire [511:0]      dyt_gamma_flat,
    input  wire [511:0]      dyt_beta_flat,

    // ---- GELU LUT（复用 DyT 的 lut_engine，顶层切换 func_sel）----
    // MLP 在非 norm 阶段用相同的 lut_engine 做 GELU
    output reg  [511:0]      gelu_x_flat,    // FC1输出经裁剪后送GELU
    output reg               gelu_x_valid,
    input  wire [511:0]      gelu_y_flat,    // GELU输出
    input  wire              gelu_y_valid,

    // ---- feat_bank_mem 读写 ----
    output reg  [12:0]       feat_rd_addr,
    output reg               feat_rd_en,
    input  wire [127:0]      feat_rd_flat,
    input  wire              feat_rd_valid,

    output reg  [12:0]       feat_wr_addr,
    output wire [127:0]      feat_wr_flat,
    output wire [15:0]       feat_wr_en_banks,
    output reg               feat_wr_valid,

    // ---- weight_bank_mem 读 ----
    output reg  [13:0]       w_rd_addr,
    output reg               w_rd_en,
    input  wire [127:0]      w_rd_flat,
    input  wire              w_rd_valid,

    // ---- bias 读 ----
    output reg  [8:0]        b_rd_addr,
    output reg               b_rd_en,
    input  wire [15:0]       b_rd_data,
    input  wire              b_rd_valid,

    // ---- hidden BRAM（存储 FC1 → GELU 的中间结果）----
    // 使用 feat_bank_mem 的另一个地址段（高地址区）
    output reg  [12:0]       hid_wr_addr,
    output reg  [127:0]      hid_wr_flat,
    output reg  [15:0]       hid_wr_en,
    output reg  [12:0]       hid_rd_addr,
    output reg               hid_rd_en,
    input  wire [127:0]      hid_rd_flat,
    input  wire              hid_rd_valid,

    // ---- PE 阵列接口 ----
    output wire [511:0]      pe_a_flat,
    output wire [127:0]      pe_b_flat,
    output wire              pe_a_valid,
    output wire              pe_b_valid,
    output reg               pe_tile_start,
    output reg               pe_tile_done,
    input  wire [511:0]      pe_out_flat,
    input  wire              pe_out_valid,
    output reg  [64*16-1:0]  pe_bias_flat,

    // ---- 残差：原始 X（从 feat_bank_mem 读，在 S_RESIDUAL 时与 FC2 输出相加）----
    // 残差加法器：INT8 + INT8 → INT8（饱和）
    input  wire [127:0]      residual_x_flat  // FC2_out + X 在顶层 clamp 后写回
);

    localparam [3:0]
        S_IDLE      = 4'd0,
        S_NORM_FEED = 4'd1,
        S_NORM_WAIT = 4'd2,
        S_FC1       = 4'd3,
        S_FC1_WAIT  = 4'd4,
        S_GELU_FEED = 4'd5,
        S_GELU_WAIT = 4'd6,
        S_FC2       = 4'd7,
        S_FC2_WAIT  = 4'd8,
        S_RESIDUAL  = 4'd9,
        S_DONE      = 4'd10;

    reg [3:0]  state;
    reg [N_W-1:0] vox_cnt;
    reg [C_W-1:0] tile_cnt;

    wire [C_W-1:0] n_tiles    = cfg_c >> 4;       // C/16
    wire [C_W-1:0] n_tiles_h  = (cfg_c << 2) >> 4; // 4C/16 = C/4

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state         <= S_IDLE;
            done          <= 1'b0;
            vox_cnt       <= 0;
            tile_cnt      <= 0;
            dyt_x_valid   <= 1'b0;
            gelu_x_valid  <= 1'b0;
            feat_rd_en    <= 1'b0;
            feat_wr_valid <= 1'b0;
            w_rd_en       <= 1'b0;
            b_rd_en       <= 1'b0;
            pe_tile_start <= 1'b0;
            pe_tile_done  <= 1'b0;
            hid_rd_en     <= 1'b0;
            hid_wr_en     <= 16'd0;
        end else begin
            done          <= 1'b0;
            dyt_x_valid   <= 1'b0;
            gelu_x_valid  <= 1'b0;
            feat_rd_en    <= 1'b0;
            feat_wr_valid <= 1'b0;
            w_rd_en       <= 1'b0;
            b_rd_en       <= 1'b0;
            pe_tile_start <= 1'b0;
            pe_tile_done  <= 1'b0;
            hid_rd_en     <= 1'b0;
            hid_wr_en     <= 16'd0;

            case (state)
                S_IDLE: if (start) begin
                    state <= S_NORM_FEED; vox_cnt <= 0; tile_cnt <= 0;
                end

                // Pre-Norm
                S_NORM_FEED: begin
                    feat_rd_addr <= {1'b0, vox_cnt, tile_cnt[5:0]};
                    feat_rd_en   <= 1'b1;
                    state        <= S_NORM_WAIT;
                end

                S_NORM_WAIT: begin
                    if (feat_rd_valid) begin
                        dyt_x_flat[tile_cnt[1:0]*128+:128] <= feat_rd_flat;
                        if (tile_cnt[1:0] == 2'd3) dyt_x_valid <= 1'b1;
                        if (tile_cnt < n_tiles - 1) begin
                            tile_cnt <= tile_cnt + 1; state <= S_NORM_FEED;
                        end else begin
                            tile_cnt <= 0;
                            if (vox_cnt < cfg_n - 1) begin
                                vox_cnt <= vox_cnt + 1; state <= S_NORM_FEED;
                            end else begin
                                vox_cnt <= 0; state <= S_FC1;
                            end
                        end
                    end
                end

                // FC1：norm_X @ W1 + b1 → hidden（存 hid_wr）
                S_FC1: begin
                    if (dyt_y_valid) begin
                        w_rd_addr    <= {vox_cnt[5:0], tile_cnt[7:0]};
                        w_rd_en      <= 1'b1;
                        pe_tile_start<= (tile_cnt == 0);
                        state        <= S_FC1_WAIT;
                    end
                end

                S_FC1_WAIT: begin
                    if (w_rd_valid) begin
                        if (tile_cnt < n_tiles - 1) begin
                            tile_cnt <= tile_cnt + 1; state <= S_FC1;
                        end else begin
                            pe_tile_done <= 1'b1; tile_cnt <= 0;
                            state        <= S_GELU_FEED;
                        end
                    end
                end

                // GELU：PE 输出 → GELU LUT → 存 hid
                S_GELU_FEED: begin
                    if (pe_out_valid) begin
                        gelu_x_flat  <= pe_out_flat;
                        gelu_x_valid <= 1'b1;
                        state        <= S_GELU_WAIT;
                    end
                end

                S_GELU_WAIT: begin
                    if (gelu_y_valid) begin
                        hid_wr_addr <= {vox_cnt, tile_cnt[5:0]};
                        hid_wr_flat <= gelu_y_flat[127:0];
                        hid_wr_en   <= 16'hFFFF;
                        if (vox_cnt < cfg_n - 1) begin
                            vox_cnt <= vox_cnt + 1; state <= S_FC1;
                        end else begin
                            vox_cnt <= 0; state <= S_FC2;
                        end
                    end
                end

                // FC2：hid @ W2 + b2 → Y（送 feat_wr + 残差）
                S_FC2: begin
                    hid_rd_addr  <= {vox_cnt, tile_cnt[5:0]};
                    hid_rd_en    <= 1'b1;
                    state        <= S_FC2_WAIT;
                end

                S_FC2_WAIT: begin
                    if (hid_rd_valid && w_rd_valid) begin
                        pe_tile_start<= (tile_cnt == 0);
                        if (tile_cnt < n_tiles_h - 1) begin
                            tile_cnt <= tile_cnt + 1; state <= S_FC2;
                        end else begin
                            pe_tile_done <= 1'b1; tile_cnt <= 0;
                            state        <= S_RESIDUAL;
                        end
                    end
                    if (hid_rd_valid) begin
                        w_rd_addr <= {1'b1, vox_cnt[5:0], tile_cnt[6:0]};
                        w_rd_en   <= 1'b1;
                    end
                end

                // 残差写回
                S_RESIDUAL: begin
                    if (pe_out_valid) begin
                        feat_wr_addr  <= {1'b0, vox_cnt, tile_cnt[5:0]};
                        feat_wr_valid <= 1'b1;
                        if (vox_cnt < cfg_n - 1) begin
                            vox_cnt <= vox_cnt + 1; state <= S_FC2;
                        end else begin
                            state <= S_DONE;
                        end
                    end
                end

                S_DONE: begin done <= 1'b1; state <= S_IDLE; end
                default: state <= S_IDLE;
            endcase
        end
    end

    // PE 连接
    assign pe_a_flat  = dyt_y_flat;
    assign pe_a_valid = dyt_y_valid | hid_rd_valid;
    assign pe_b_flat  = w_rd_flat[127:0];
    assign pe_b_valid = w_rd_valid;

    assign feat_wr_flat     = pe_out_flat[127:0];
    assign feat_wr_en_banks = feat_wr_valid ? 16'hFFFF : 16'h0000;

    integer bi;
    always @(posedge clk) begin
        if (b_rd_valid)
            for (bi = 0; bi < 64; bi = bi + 1)
                pe_bias_flat[bi*16+:16] <= b_rd_data;
    end

endmodule
