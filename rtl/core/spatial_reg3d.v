// =============================================================================
// spatial_reg3d.v  –  3D 空间寄存器阵列 (稳定综合版)
// =============================================================================
`timescale 1ns/1ps

module spatial_reg3d (
    input  wire        clk,
    input  wire        rst_n,

    // ---- Build 写端口 ----
    input  wire [3:0]  wr_x,
    input  wire [3:0]  wr_y,
    input  wire [3:0]  wr_z,
    input  wire [6:0]  wr_id,
    input  wire        wr_en,
    input  wire        wr_clear,

    // ---- Query 读端口 ----
    input  wire [3:0]  q_x,
    input  wire [3:0]  q_y,
    input  wire [3:0]  q_z,
    input  wire        q_valid,

    // ---- 输出 ----
    output reg  [127:0] nbr_mask,
    output reg          nbr_valid,
    output wire [6:0]   nbr_count
);

    // ---- 格点存储 ----
    // 强制使用分布式逻辑实现，以支持 26 路并行组合读
    (* ram_style = "distributed" *) reg [7:0] grid [0:4095];

    integer k;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            for (k = 0; k < 4096; k = k + 1) grid[k] <= 8'h00;
        end else if (wr_clear) begin
            for (k = 0; k < 4096; k = k + 1) grid[k] <= 8'h00;
        end else if (wr_en) begin
            grid[{wr_z, wr_y, wr_x}] <= {1'b1, wr_id};
        end
    end

    // ---- 26邻居并行查询逻辑 ----
    wire [127:0] dir_masks [0:26]; // 27个槽位（含中心点占位）
    assign dir_masks[13] = 128'd0; // 中心点 (0,0,0) 不贡献掩码

    genvar dx, dy, dz;
    generate
        for (dz = -1; dz <= 1; dz = dz + 1) begin : GEN_Z
            for (dy = -1; dy <= 1; dy = dy + 1) begin : GEN_Y
                for (dx = -1; dx <= 1; dx = dx + 1) begin : GEN_X
                    localparam integer d_idx = (dz+1)*9 + (dy+1)*3 + (dx+1);
                    
                    if (d_idx != 13) begin : NBR_LOGIC
                        wire signed [5:0] nx = $signed({2'b0, q_x}) + $signed(dx);
                        wire signed [5:0] ny = $signed({2'b0, q_y}) + $signed(dy);
                        wire signed [5:0] nz = $signed({2'b0, q_z}) + $signed(dz);

                        wire in_bounds = (nx >= 0 && nx <= 15) && 
                                         (ny >= 0 && ny <= 15) && 
                                         (nz >= 0 && nz <= 15);

                        wire [11:0] addr = {nz[3:0], ny[3:0], nx[3:0]};
                        wire [7:0]  cell_data = in_bounds ? grid[addr] : 8'h00;
                        
                        // 生成当前方向的 128-bit 贡献位
                        wire [127:0] local_mask;
                        assign local_mask = (cell_data[7]) ? (128'b1 << cell_data[6:0]) : 128'd0;
                        assign dir_masks[d_idx] = local_mask;
                    end
                end
            end
        end
    endgenerate

    // 组合所有方向的掩码
    wire [127:0] comb_mask = dir_masks[0]  | dir_masks[1]  | dir_masks[2]  |
                             dir_masks[3]  | dir_masks[4]  | dir_masks[5]  |
                             dir_masks[6]  | dir_masks[7]  | dir_masks[8]  |
                             dir_masks[9]  | dir_masks[10] | dir_masks[11] |
                             dir_masks[12] | dir_masks[13] | dir_masks[14] |
                             dir_masks[15] | dir_masks[16] | dir_masks[17] |
                             dir_masks[18] | dir_masks[19] | dir_masks[20] |
                             dir_masks[21] | dir_masks[22] | dir_masks[23] |
                             dir_masks[24] | dir_masks[25] | dir_masks[26];

    // ---- 寄存输出 ----
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            nbr_mask  <= 128'd0;
            nbr_valid <= 1'b0;
        end else begin
            // 只有当查询有效时才更新，减小功耗
            if (q_valid) begin
                nbr_mask <= comb_mask;
            end
            nbr_valid <= q_valid;
        end
    end

    // Popcount 实例化
    popcount128 u_pop (
        .din  (nbr_mask),
        .count(nbr_count)
    );

endmodule