// =============================================================================
// bitmap_builder.v  –  邻居计数 → 剪枝位图
//
// 对每个voxel：nbr_count > PRUNE_THRESH → 标记为interior（bit=1，注意力跳过）
// 128个voxel全部处理完后产生 bitmap_done 脉冲
// =============================================================================
`timescale 1ns/1ps

module bitmap_builder #(
    parameter PRUNE_THRESH = 14   // >14邻居=interior（约35%的voxel被剪枝）
)(
    input  wire        clk,
    input  wire        rst_n,
    input  wire        patch_clear,   // 新patch时清零

    // 每周期输入一个voxel的邻居计数和ID
    input  wire [6:0]  nbr_count,
    input  wire [6:0]  voxel_id,
    input  wire        count_valid,

    // 输出
    output reg  [127:0] bitmap,       // 1=interior（剪枝）
    output reg          bitmap_done   // 所有128个voxel处理完毕
);
    reg [7:0] done_cnt;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            bitmap     <= 128'd0;
            bitmap_done<= 1'b0;
            done_cnt   <= 8'd0;
        end else if (patch_clear) begin
            bitmap     <= 128'd0;
            bitmap_done<= 1'b0;
            done_cnt   <= 8'd0;
        end else begin
            bitmap_done <= 1'b0;
            if (count_valid) begin
                // 设置对应bit
                bitmap[voxel_id] <= (nbr_count > PRUNE_THRESH[6:0]) ? 1'b1 : 1'b0;
                done_cnt <= done_cnt + 8'd1;
                if (done_cnt == 8'd127) begin
                    bitmap_done <= 1'b1;
                    done_cnt    <= 8'd0;
                end
            end
        end
    end
endmodule
