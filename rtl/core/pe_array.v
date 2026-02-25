// =============================================================================
// pe_array.v  –  64×16 脉动 MAC 阵列（含bias加法）
//
// 核心参数：
//   ROWS = 64  ：输出通道方向并行（每tile输出64个INT32累加）
//   COLS = 16  ：输入通道tile宽度（每周期处理16个输入通道）
//
// 接口设计（全部平坦化，无数组端口）：
//   a_flat  [ROWS*8-1:0]  = {a[63],a[62],...,a[0]}  每个8bit INT8
//   b_flat  [COLS*8-1:0]  = {b[15],b[14],...,b[0]}  每个8bit INT8
//   acc_flat[ROWS*32-1:0] = {acc[63],...,acc[0]}     每个32bit INT32
//   bias_flat[ROWS*16-1:0]= {bias[63],...,bias[0]}   每个16bit INT16
//
// Bias 加法：
//   tile_done 脉冲到来时，将 acc+bias 写入输出寄存器
//   bias 以INT16存储，符号扩展到32位后相加
//   最终结果做饱和截断 INT32→INT8（SHIFT=16，对应INT8×INT8×16累加的scale）
//
// 脉动流：
//   激活沿行方向（列索引增大）流动
//   权重沿列方向（行索引增大）流动
//   外部按tile喂数据：每个tile 16个时钟周期（COLS个）
//   tile完成后 PE 输出64个 INT32，加 bias，截断输出64个 INT8
// =============================================================================
`timescale 1ns/1ps

module pe_array #(
    parameter ROWS      = 64,
    parameter COLS      = 16,
    parameter ACC_SHIFT = 16   // 累加结果右移位数（量化scale）
)(
    input  wire                       clk,
    input  wire                       rst_n,

    // ---- 输入激活（每行一个INT8，共ROWS个）----
    input  wire [ROWS*8-1:0]          a_flat,    // {a[63],...,a[0]}
    input  wire                       a_valid,

    // ---- 输入权重（每列一个INT8，共COLS个）----
    input  wire [COLS*8-1:0]          b_flat,    // {b[15],...,b[0]}
    input  wire                       b_valid,

    // ---- 控制 ----
    input  wire                       tile_start, // 高电平持续1拍：清零并开始新tile
    input  wire                       tile_done,  // 高电平持续1拍：结束tile，锁存结果

    // ---- Bias（tile_done时读入，ROWS个INT16）----
    input  wire [ROWS*16-1:0]         bias_flat,  // {bias[63],...,bias[0]}

    // ---- 输出（INT8，ROWS个，tile_done+延迟后有效）----
    output wire [ROWS*8-1:0]          out_flat,   // {out[63],...,out[0]}
    output reg                        out_valid
);

    // =========================================================================
    // 内部线网：脉动格点间的激活/权重传递
    // a_sys[r][c]：行r、列c的激活（从左流向右）
    // b_sys[r][c]：行r、列c的权重（从上流向下）
    // acc[r][c]：行r、列c的PE累加结果
    // =========================================================================

    // 用宽总线模拟二维：a_sys_bus[(r*(COLS+1)+c)*8 +: 8]
    // 为简化布线，使用 generate 展开
    // a_line[r] 宽 (COLS+1)*8：行r所有列的激活串
    // b_col [c] 宽 (ROWS+1)*8：列c所有行的权重串

    // 激活水平连接：列方向串联
    // a_row_bus[r] = { pe_a_out[r][15], ..., pe_a_out[r][0], a_in[r] }
    // 位置 c 的激活 = a_row_bus[r][c*8+:8]
    wire [COLS*8-1:0] a_row_out [0:ROWS-1];   // 每行各PE的a_out拼起来（内部）
    wire [ROWS*8-1:0] a_col0;                  // 列0输入 = a_flat

    // 权重垂直连接
    wire [ROWS*8-1:0] b_col_out [0:COLS-1];   // 每列各PE的b_out
    wire [COLS*8-1:0] b_row0;                  // 行0输入 = b_flat

    // PE 累加输出
    wire signed [31:0] acc_out_w [0:ROWS-1][0:COLS-1];
    wire               valid_out_w[0:ROWS-1][0:COLS-1];

    // clear 信号
    wire clear_sig = tile_start & a_valid & b_valid;

    // =========================================================================
    // generate PE 阵列
    // =========================================================================
    genvar r, c;
    generate
        for (r = 0; r < ROWS; r = r + 1) begin : ROW
            for (c = 0; c < COLS; c = c + 1) begin : COL
                // 激活输入：列0来自外部，其余来自左侧PE的a_out
                wire signed [7:0] a_in_pe;
                wire signed [7:0] b_in_pe;
                wire signed [7:0] a_out_pe;
                wire signed [7:0] b_out_pe;
                wire              vld_pe_out;

                assign a_in_pe = (c == 0) ? $signed(a_flat[r*8+:8])
                                           : $signed(a_row_out[r][(c-1)*8+:8]);
                assign b_in_pe = (r == 0) ? $signed(b_flat[c*8+:8])
                                           : $signed(b_col_out[c][(r-1)*8+:8]);

                // 连回 row/col 总线
                assign a_row_out[r][c*8+:8] = a_out_pe;
                assign b_col_out[c][r*8+:8] = b_out_pe;

                pe_mac u_pe (
                    .clk      (clk),
                    .rst_n    (rst_n),
                    .a_in     (a_in_pe),
                    .b_in     (b_in_pe),
                    .valid_in (a_valid & b_valid),
                    .clear    (clear_sig),
                    .a_out    (a_out_pe),
                    .b_out    (b_out_pe),
                    .valid_out(vld_pe_out),
                    .acc_out  (acc_out_w[r][c])
                );

                // valid_out_w 仅取列0（脉动中所有PE同步）
                if (c == 0) begin : vld_cap
                    assign valid_out_w[r][0] = vld_pe_out;
                end else begin : vld_dummy
                    assign valid_out_w[r][c] = 1'b0;
                end
            end
        end
    endgenerate

    // =========================================================================
    // 列方向规约：COLS个PE的ACC求和 -> 每行一个INT32
    // 仅在 tile_done 时做规约（COLS=16，用4级加法树）
    // =========================================================================
    // 先声明规约结果寄存器
    reg signed [31:0] row_acc [0:ROWS-1];
    reg               acc_latched;

    generate
        for (r = 0; r < ROWS; r = r + 1) begin : ROW_REDUCE
            // 16个32-bit加法树（4级，时序宽裕时纯组合，否则流水）
            wire signed [32:0] s0_0  = {{1{acc_out_w[r][ 0][31]}}, acc_out_w[r][ 0]}
                                      +{{1{acc_out_w[r][ 1][31]}}, acc_out_w[r][ 1]};
            wire signed [32:0] s0_1  = {{1{acc_out_w[r][ 2][31]}}, acc_out_w[r][ 2]}
                                      +{{1{acc_out_w[r][ 3][31]}}, acc_out_w[r][ 3]};
            wire signed [32:0] s0_2  = {{1{acc_out_w[r][ 4][31]}}, acc_out_w[r][ 4]}
                                      +{{1{acc_out_w[r][ 5][31]}}, acc_out_w[r][ 5]};
            wire signed [32:0] s0_3  = {{1{acc_out_w[r][ 6][31]}}, acc_out_w[r][ 6]}
                                      +{{1{acc_out_w[r][ 7][31]}}, acc_out_w[r][ 7]};
            wire signed [32:0] s0_4  = {{1{acc_out_w[r][ 8][31]}}, acc_out_w[r][ 8]}
                                      +{{1{acc_out_w[r][ 9][31]}}, acc_out_w[r][ 9]};
            wire signed [32:0] s0_5  = {{1{acc_out_w[r][10][31]}}, acc_out_w[r][10]}
                                      +{{1{acc_out_w[r][11][31]}}, acc_out_w[r][11]};
            wire signed [32:0] s0_6  = {{1{acc_out_w[r][12][31]}}, acc_out_w[r][12]}
                                      +{{1{acc_out_w[r][13][31]}}, acc_out_w[r][13]};
            wire signed [32:0] s0_7  = {{1{acc_out_w[r][14][31]}}, acc_out_w[r][14]}
                                      +{{1{acc_out_w[r][15][31]}}, acc_out_w[r][15]};

            wire signed [33:0] s1_0  = {{1{s0_0[32]}},s0_0}+{{1{s0_1[32]}},s0_1};
            wire signed [33:0] s1_1  = {{1{s0_2[32]}},s0_2}+{{1{s0_3[32]}},s0_3};
            wire signed [33:0] s1_2  = {{1{s0_4[32]}},s0_4}+{{1{s0_5[32]}},s0_5};
            wire signed [33:0] s1_3  = {{1{s0_6[32]}},s0_6}+{{1{s0_7[32]}},s0_7};

            wire signed [34:0] s2_0  = {{1{s1_0[33]}},s1_0}+{{1{s1_1[33]}},s1_1};
            wire signed [34:0] s2_1  = {{1{s1_2[33]}},s1_2}+{{1{s1_3[33]}},s1_3};

            wire signed [35:0] row_sum = {{1{s2_0[34]}},s2_0}+{{1{s2_1[34]}},s2_1};

            always @(posedge clk) begin
                if (tile_done)
                    row_acc[r] <= row_sum[31:0];  // 截取INT32（最大溢出概率极低）
            end
        end
    endgenerate

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) acc_latched <= 1'b0;
        else        acc_latched <= tile_done;
    end

    // =========================================================================
    // Bias 加法 + 饱和截断 INT32→INT8
    // acc_latched 有效时 row_acc 已锁存
    // bias_flat 必须在 tile_done 时同步有效
    // =========================================================================
    wire signed [31:0] biased [0:ROWS-1];
    wire signed  [7:0] clipped[0:ROWS-1];

    generate
        for (r = 0; r < ROWS; r = r + 1) begin : BIAS_ADD
            // bias是INT16，符号扩展到32再加
            assign biased[r] = row_acc[r] + {{16{bias_flat[r*16+15]}}, bias_flat[r*16+:16]};

            // 饱和截断（右移 ACC_SHIFT）
            sat_cast_i32_i8 #(.SHIFT(ACC_SHIFT)) u_sat (
                .din (biased[r]),
                .dout(clipped[r])
            );

            // 输出拼接
            assign out_flat[r*8+:8] = clipped[r];
        end
    endgenerate

    // out_valid：acc_latched 再延1拍（sat_cast纯组合，但bias可能需1拍BRAM读）
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) out_valid <= 1'b0;
        else        out_valid <= acc_latched;
    end

endmodule
