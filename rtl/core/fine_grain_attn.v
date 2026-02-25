// =============================================================================
// fine_grain_attn.v  –  细粒度注意力（INT8，平坦端口）
//
// 基于 APTO Algorithm 1 的 Online Softmax（Flash Attention 变体）
//
// 数据流：
//   Q[n, d_head], K[m_valid, d_head], V[m_valid, d_head]
//   m_valid = n - popcount(bitmap)（非interior的voxel数）
//
// INT8计算路径：
//   s_ij = Q[i] · K[j]   INT8点积 → INT32 → 右移8 → INT16 QK score
//   m_i  = max(m_i, s_ij)                        动态最大值（INT16）
//   p_ij = 2^(s_ij - m_i)                        Base-2 softmax（Exp2 LUT）
//   o_i += p_ij * V[j]   INT8×INT8 → INT32 累加
//   l_i += p_ij                                   归一化因子
//   output[i] = o_i / l_i → INT8
//
// 每个注意力头独立调用（head loop在attention_core外部）
//
// 端口（全平坦）：
//   d_head 最大32，用 D_HEAD 参数化
//   q_flat [D_HEAD*8-1:0]  当前查询向量（INT8）
//   k_flat [D_HEAD*8-1:0]  当前键向量（INT8，stream）
//   v_flat [D_HEAD*8-1:0]  当前值向量（INT8，stream）
//   out_flat[D_HEAD*8-1:0] 输出（INT8）
// =============================================================================
`timescale 1ns/1ps

module fine_grain_attn #(
    parameter D_HEAD = 16    // 头维度（最大32，PTv3最大 512/16=32）
)(
    input  wire                  clk,
    input  wire                  rst_n,

    // 控制
    input  wire                  q_load,      // 加载新的Q向量（开始新query）
    input  wire                  kv_valid,    // K/V 数据有效（跳过interior的voxel）
    input  wire                  kv_last,     // 最后一个K/V token

    // 输入（INT8）
    input  wire [D_HEAD*8-1:0]  q_flat,
    input  wire [D_HEAD*8-1:0]  k_flat,
    input  wire [D_HEAD*8-1:0]  v_flat,

    // 输出
    output reg  [D_HEAD*8-1:0]  out_flat,    // INT8
    output reg                   out_valid
);

    localparam DLOG2 = (D_HEAD <= 16) ? 4 :
                       (D_HEAD <= 32) ? 5 : 6;  // log2(D_HEAD)用于缩放

    // =========================================================================
    // 寄存Q向量
    // =========================================================================
    reg signed [7:0] q_reg [0:D_HEAD-1];
    genvar i;
    generate
        for (i = 0; i < D_HEAD; i = i + 1) begin : Q_REG
            always @(posedge clk) begin
                if (q_load)
                    q_reg[i] <= $signed(q_flat[i*8+:8]);
            end
        end
    endgenerate

    // =========================================================================
    // Stage 1：点积 Q·K（D_HEAD个乘法 + 加法树）
    // =========================================================================
    wire signed [15:0] qk_prod [0:D_HEAD-1];
    generate
        for (i = 0; i < D_HEAD; i = i + 1) begin : QK_MUL
            assign qk_prod[i] = q_reg[i] * $signed(k_flat[i*8+:8]);
        end
    endgenerate

    // 加法树（D_HEAD最大32，5级）
    // 对 D_HEAD=16 展开：
    wire signed [16:0] s0_0 = {{1{qk_prod[0][15]}}, qk_prod[0]}
                             + {{1{qk_prod[1][15]}}, qk_prod[1]};
    wire signed [16:0] s0_1 = {{1{qk_prod[2][15]}}, qk_prod[2]}
                             + {{1{qk_prod[3][15]}}, qk_prod[3]};
    wire signed [16:0] s0_2 = {{1{qk_prod[4][15]}}, qk_prod[4]}
                             + {{1{qk_prod[5][15]}}, qk_prod[5]};
    wire signed [16:0] s0_3 = {{1{qk_prod[6][15]}}, qk_prod[6]}
                             + {{1{qk_prod[7][15]}}, qk_prod[7]};
    wire signed [16:0] s0_4 = (D_HEAD > 8)  ? ({{1{qk_prod[ 8][15]}},qk_prod[ 8]}
                                               +{{1{qk_prod[ 9][15]}},qk_prod[ 9]}) : 17'sd0;
    wire signed [16:0] s0_5 = (D_HEAD > 10) ? ({{1{qk_prod[10][15]}},qk_prod[10]}
                                               +{{1{qk_prod[11][15]}},qk_prod[11]}) : 17'sd0;
    wire signed [16:0] s0_6 = (D_HEAD > 12) ? ({{1{qk_prod[12][15]}},qk_prod[12]}
                                               +{{1{qk_prod[13][15]}},qk_prod[13]}) : 17'sd0;
    wire signed [16:0] s0_7 = (D_HEAD > 14) ? ({{1{qk_prod[14][15]}},qk_prod[14]}
                                               +{{1{qk_prod[15][15]}},qk_prod[15]}) : 17'sd0;

    wire signed [17:0] s1_0 = {{1{s0_0[16]}},s0_0}+{{1{s0_1[16]}},s0_1};
    wire signed [17:0] s1_1 = {{1{s0_2[16]}},s0_2}+{{1{s0_3[16]}},s0_3};
    wire signed [17:0] s1_2 = {{1{s0_4[16]}},s0_4}+{{1{s0_5[16]}},s0_5};
    wire signed [17:0] s1_3 = {{1{s0_6[16]}},s0_6}+{{1{s0_7[16]}},s0_7};

    wire signed [18:0] s2_0 = {{1{s1_0[17]}},s1_0}+{{1{s1_1[17]}},s1_1};
    wire signed [18:0] s2_1 = {{1{s1_2[17]}},s1_2}+{{1{s1_3[17]}},s1_3};

    wire signed [19:0] s_ij_raw = {{1{s2_0[18]}},s2_0}+{{1{s2_1[18]}},s2_1};

    // 缩放：右移 DLOG2 = log2(D_HEAD)（等效除以sqrt(D_HEAD)的INT近似）
    wire signed [7:0] s_ij = s_ij_raw[DLOG2+7 : DLOG2];  // 取8位作为缩放后score

    // 寄存（流水级1）
    reg signed [7:0]  s_ij_r;
    reg               s1_valid;
    reg [D_HEAD*8-1:0] v_s1;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin s1_valid <= 0; end
        else begin
            s_ij_r   <= s_ij;
            s1_valid <= kv_valid;
            v_s1     <= v_flat;
        end
    end

    // =========================================================================
    // Stage 2：动态最大值更新 + 计算 exp2(s - m_new)
    // =========================================================================
    reg signed [7:0] m_i;   // 当前最大值（INT8）
    wire signed [7:0] m_new = (s_ij_r > m_i) ? s_ij_r : m_i;
    wire signed [7:0] s_minus_m = s_ij_r - m_new;     // 总是 <= 0
    wire signed [7:0] m_delta   = m_i - m_new;         // 总是 <= 0（用于correction）

    // s_minus_m 和 m_delta 送 Exp2 LUT
    wire [7:0] exp2_s_raw, exp2_c_raw;
    wire       exp2_s_valid, exp2_c_valid;

    lut_engine u_exp2_s (
        .clk(clk), .rst_n(rst_n),
        .func_sel(2'b10),
        .x_in   (s_minus_m),
        .x_valid(s1_valid),
        .y_out  (exp2_s_raw),
        .y_valid(exp2_s_valid)
    );

    lut_engine u_exp2_c (
        .clk(clk), .rst_n(rst_n),
        .func_sel(2'b10),
        .x_in   (m_delta),
        .x_valid(s1_valid),
        .y_out  (exp2_c_raw),
        .y_valid(exp2_c_valid)
    );

    // 延迟 v、m_new、kv_last 2拍（与LUT输出对齐）
    reg [D_HEAD*8-1:0] v_s2, v_s3;
    reg signed [7:0]   m_new_s2, m_new_s3;
    reg                kv_last_s2, kv_last_s3;

    always @(posedge clk) begin
        v_s2      <= v_s1;       v_s3      <= v_s2;
        m_new_s2  <= m_new;      m_new_s3  <= m_new_s2;
        kv_last_s2<= (s1_valid && kv_last); kv_last_s3 <= kv_last_s2;
    end

    // =========================================================================
    // Stage 3：更新累加器 o_i, l_i
    //   o_i = exp2_c * o_i + exp2_s * v_j   (INT8×INT32 + INT8×INT8 → INT32)
    //   l_i = exp2_c * l_i + exp2_s          (INT8×INT16 + INT8 → INT16)
    // =========================================================================
    reg signed [31:0] o_i [0:D_HEAD-1];
    reg signed [15:0] l_i;

    wire [7:0] exp2_s = exp2_s_raw;
    wire [7:0] exp2_c = exp2_c_raw;

    integer j;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            l_i      <= 16'sd0;
            m_i      <= 8'sh80;  // -128（最小值，相当于-inf）
            out_valid<= 1'b0;
            for (j = 0; j < D_HEAD; j = j + 1)
                o_i[j] <= 32'sd0;
        end else if (q_load) begin
            // 新query：清零
            l_i   <= 16'sd0;
            m_i   <= 8'sh80;
            out_valid <= 1'b0;
            for (j = 0; j < D_HEAD; j = j + 1)
                o_i[j] <= 32'sd0;
        end else if (exp2_s_valid) begin
            // 更新m_i
            m_i <= m_new_s3;

            // 更新l_i：l = exp2_c * l + exp2_s
            l_i <= ($signed({{8{exp2_c[7]}},exp2_c}) * l_i) >>> 8
                  + {{8{1'b0}}, exp2_s};

            // 更新o_i：o = exp2_c * o + exp2_s * v
            for (j = 0; j < D_HEAD; j = j + 1) begin
                o_i[j] <= ($signed({{24{exp2_c[7]}},exp2_c}) * o_i[j]) >>> 8
                         + ($signed({{24{exp2_s[7]}},exp2_s})
                            * $signed(v_s3[j*8+:8]));
            end

            if (kv_last_s3) begin
                // 输出归一化：out = o_i / l_i
                // INT近似：out = o_i >> log2(l_i)
                // 用shift实现：找l_i的最高有效位
                out_valid <= 1'b1;
            end
        end else begin
            out_valid <= 1'b0;
        end
    end

    // 归一化输出（out_valid时l_i已稳定）
    // 简化：l_i作为右移量（log2近似），更精确实现需倒数LUT
    wire [3:0] l_shift = (l_i >= 16'd64)  ? 4'd6 :
                         (l_i >= 16'd32)  ? 4'd5 :
                         (l_i >= 16'd16)  ? 4'd4 :
                         (l_i >= 16'd8)   ? 4'd3 :
                         (l_i >= 16'd4)   ? 4'd2 :
                         (l_i >= 16'd2)   ? 4'd1 : 4'd0;

    generate
        for (i = 0; i < D_HEAD; i = i + 1) begin : OUT_NORM
            wire signed [31:0] o_normed = o_i[i] >>> l_shift;
            wire signed [7:0] o_clip = (o_normed > 32'sd127)  ?  8'sd127 :
                                       (o_normed < -32'sd128) ? -8'sd128 :
                                        o_normed[7:0];
            always @(posedge clk)
                if (out_valid) out_flat[i*8+:8] <= o_clip;
        end
    endgenerate

endmodule
