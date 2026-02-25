// =============================================================================
// spatial_reg3d.v  –  3D 空间寄存器阵列（CPE邻居查询）
//
// 维护一个 16×16×16 的体素占用表（寄存器实现，支持组合读）
// 每个格点存储：{valid_bit(1), voxel_id(7)} = 8bits
//
// Build阶段：每周期写入1个voxel坐标+id（顺序写，共128周期）
// Query阶段：每周期输入1个体素坐标，组合输出128-bit邻居掩码（1周期查询）
//           掩码中第i位=1表示voxelid=i是当前体素的26邻居之一
//
// 端口（平坦，无数组）：
//   wr_x/y/z [3:0]  写坐标
//   q_x/y/z  [3:0]  查询坐标（Query阶段每拍一个）
//   nbr_mask [127:0] 邻居掩码（组合输出，1拍后寄存）
//
// 资源：16³×8bit = 32KB，综合为LUT RAM（约2K×6-LUT），可接受
// =============================================================================
`timescale 1ns/1ps

module spatial_reg3d_bk (
    input  wire        clk,
    input  wire        rst_n,

    // ---- Build 写端口 ----
    input  wire [3:0]  wr_x,
    input  wire [3:0]  wr_y,
    input  wire [3:0]  wr_z,
    input  wire [6:0]  wr_id,    // voxel index 0..127
    input  wire        wr_en,
    input  wire        wr_clear, // 清零整个网格（新patch开始）

    // ---- Query 读端口 ----
    input  wire [3:0]  q_x,
    input  wire [3:0]  q_y,
    input  wire [3:0]  q_z,
    input  wire        q_valid,

    // ---- 输出（寄存，q_valid后1拍有效）----
    output reg  [127:0] nbr_mask,   // 邻居位图
    output reg          nbr_valid,

    // ---- 邻居计数（用于bitmap_builder）----
    output wire [6:0]   nbr_count   // popcount128的输出
);
    // ---- 格点存储：4096个8-bit寄存器 ----
    // 地址 = {z[3:0], y[3:0], x[3:0]} = 12-bit
    reg [7:0] grid [0:4095];  // [7]=valid, [6:0]=voxel_id

    // ---- 清零（复位或patch切换）----
    integer k;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            for (k = 0; k < 4096; k = k + 1)
                grid[k] <= 8'h00;
        end else if (wr_clear) begin
            for (k = 0; k < 4096; k = k + 1)
                grid[k] <= 8'h00;
        end else if (wr_en) begin
            grid[{wr_z, wr_y, wr_x}] <= {1'b1, wr_id};
        end
    end

    // ---- 26邻居组合查询 ----
    // 对 dz,dy,dx 各 ∈ {-1,0,1} 枚举，去掉 (0,0,0)
    // 共26个方向，每个方向读一个格点，若有效则将其voxel_id对应bit置1
    // 使用generate展开（综合工具可并行处理）

    // 定义一个辅助函数来钳位坐标到 [0,15]
    // 边界外的格点永远是0（valid=0），直接用钳位地址读即可
    // 注意：钳位后读到的格点不会越界

    wire [127:0] nbr_mask_comb;

    // 展开26个方向（dz,dy,dx枚举，跳过(0,0,0)）
    // 用26个并行赋值语句
    // 为了简洁使用函数宏展开：
    // 方向编号 0..26（跳过13=(0,0,0)）

    // 计算钳位地址（若越界则返回全0的虚拟地址4095处，初始清零）
    // 实际上我们检查符号扩展后坐标是否 [0,15]

    function automatic [127:0] query_dir;
        input [3:0] qx, qy, qz;
        input signed [4:0] dx, dy, dz;
        reg [4:0] nx, ny, nz;
        reg [11:0] addr;
        reg [7:0] cell;
        reg [127:0] mask;
        begin
            nx = {1'b0, qx} + dx;
            ny = {1'b0, qy} + dy;
            nz = {1'b0, qz} + dz;
            mask = 128'd0;
            if (!nx[4] && !ny[4] && !nz[4]) begin  // in-bounds check (bit4=sign)
                addr = {nz[3:0], ny[3:0], nx[3:0]};
                cell = grid[addr];
                if (cell[7])
                    mask[cell[6:0]] = 1'b1;
            end
            query_dir = mask;
        end
    endfunction
 

    // 26个方向的或运算
    assign nbr_mask_comb =
        query_dir(q_x,q_y,q_z,-5'sd1,-5'sd1,-5'sd1) |
        query_dir(q_x,q_y,q_z, 5'sd0,-5'sd1,-5'sd1) |
        query_dir(q_x,q_y,q_z, 5'sd1,-5'sd1,-5'sd1) |
        query_dir(q_x,q_y,q_z,-5'sd1, 5'sd0,-5'sd1) |
        query_dir(q_x,q_y,q_z, 5'sd0, 5'sd0,-5'sd1) |
        query_dir(q_x,q_y,q_z, 5'sd1, 5'sd0,-5'sd1) |
        query_dir(q_x,q_y,q_z,-5'sd1, 5'sd1,-5'sd1) |
        query_dir(q_x,q_y,q_z, 5'sd0, 5'sd1,-5'sd1) |
        query_dir(q_x,q_y,q_z, 5'sd1, 5'sd1,-5'sd1) |
        query_dir(q_x,q_y,q_z,-5'sd1,-5'sd1, 5'sd0) |
        query_dir(q_x,q_y,q_z, 5'sd0,-5'sd1, 5'sd0) |
        query_dir(q_x,q_y,q_z, 5'sd1,-5'sd1, 5'sd0) |
        query_dir(q_x,q_y,q_z,-5'sd1, 5'sd0, 5'sd0) |
        // (0,0,0) 跳过
        query_dir(q_x,q_y,q_z, 5'sd1, 5'sd0, 5'sd0) |
        query_dir(q_x,q_y,q_z,-5'sd1, 5'sd1, 5'sd0) |
        query_dir(q_x,q_y,q_z, 5'sd0, 5'sd1, 5'sd0) |
        query_dir(q_x,q_y,q_z, 5'sd1, 5'sd1, 5'sd0) |
        query_dir(q_x,q_y,q_z,-5'sd1,-5'sd1, 5'sd1) |
        query_dir(q_x,q_y,q_z, 5'sd0,-5'sd1, 5'sd1) |
        query_dir(q_x,q_y,q_z, 5'sd1,-5'sd1, 5'sd1) |
        query_dir(q_x,q_y,q_z,-5'sd1, 5'sd0, 5'sd1) |
        query_dir(q_x,q_y,q_z, 5'sd0, 5'sd0, 5'sd1) |
        query_dir(q_x,q_y,q_z, 5'sd1, 5'sd0, 5'sd1) |
        query_dir(q_x,q_y,q_z,-5'sd1, 5'sd1, 5'sd1) |
        query_dir(q_x,q_y,q_z, 5'sd0, 5'sd1, 5'sd1) |
        query_dir(q_x,q_y,q_z, 5'sd1, 5'sd1, 5'sd1);

    // 寄存查询结果
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            nbr_mask  <= 128'd0;
            nbr_valid <= 1'b0;
        end else begin
            nbr_mask  <= q_valid ? nbr_mask_comb : nbr_mask;
            nbr_valid <= q_valid;
        end
    end

    // Popcount（计算邻居数量，用于interior voxel判断）
    popcount128 u_pop (
        .din  (nbr_mask),
        .count(nbr_count)
    );

endmodule
