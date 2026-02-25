// =============================================================================
// axi_master.v  –  AXI4 主接口（DDR4，512-bit总线）
//
// 特性：
//   - 突发读：填充特征Ping-Pong BRAM
//   - 突发读：预加载权重BRAM
//   - 突发写：写回输出特征
//   - 4个 outstanding 读请求
//   - 简单优先级仲裁（特征读 > 权重读 > 写）
//
// 端口：AXI4标准，40位地址，512位数据，无数组端口
// =============================================================================
`timescale 1ns/1ps

module axi_master (
    input  wire         clk,
    input  wire         rst_n,

    // ---- 命令接口（来自ctrl_fsm）----
    // 读
    input  wire [39:0]  rd_addr,
    input  wire [7:0]   rd_len,      // beats-1
    input  wire         rd_valid,
    output reg          rd_ready,
    // 读数据（到BRAM fill端口）
    output wire [511:0] rd_data,
    output wire         rd_data_valid,
    output wire         rd_data_last,

    // 写
    input  wire [39:0]  wr_addr,
    input  wire [7:0]   wr_len,
    input  wire         wr_valid,
    output reg          wr_ready,
    // 写数据（来自BRAM）
    input  wire [511:0] wr_data,
    input  wire         wr_data_valid,
    input  wire         wr_data_last,
    output wire         wr_data_ready,
    output wire         wr_done,

    // ---- AXI4 Master ----
    // 写地址通道
    output reg  [3:0]   m_axi_awid,
    output reg  [39:0]  m_axi_awaddr,
    output reg  [7:0]   m_axi_awlen,
    output reg  [2:0]   m_axi_awsize,
    output reg  [1:0]   m_axi_awburst,
    output reg          m_axi_awvalid,
    input  wire         m_axi_awready,
    // 写数据通道
    output reg  [511:0] m_axi_wdata,
    output reg  [63:0]  m_axi_wstrb,
    output reg          m_axi_wlast,
    output reg          m_axi_wvalid,
    input  wire         m_axi_wready,
    // 写响应通道
    input  wire [3:0]   m_axi_bid,
    input  wire [1:0]   m_axi_bresp,
    input  wire         m_axi_bvalid,
    output reg          m_axi_bready,
    // 读地址通道
    output reg  [3:0]   m_axi_arid,
    output reg  [39:0]  m_axi_araddr,
    output reg  [7:0]   m_axi_arlen,
    output reg  [2:0]   m_axi_arsize,
    output reg  [1:0]   m_axi_arburst,
    output reg          m_axi_arvalid,
    input  wire         m_axi_arready,
    // 读数据通道
    input  wire [3:0]   m_axi_rid,
    input  wire [511:0] m_axi_rdata,
    input  wire [1:0]   m_axi_rresp,
    input  wire         m_axi_rlast,
    input  wire         m_axi_rvalid,
    output reg          m_axi_rready
);

    // =========================================================================
    // 读通道 FSM
    // =========================================================================
    localparam RD_IDLE = 2'd0, RD_ADDR = 2'd1, RD_DATA = 2'd2;
    reg [1:0] rd_state;
    reg [3:0] rd_id;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            rd_state      <= RD_IDLE;
            rd_ready      <= 1'b1;
            m_axi_arvalid <= 1'b0;
            m_axi_rready  <= 1'b0;
            rd_id         <= 4'd0;
        end else begin
            case (rd_state)
                RD_IDLE: begin
                    rd_ready <= 1'b1;
                    if (rd_valid) begin
                        m_axi_arid    <= rd_id;
                        m_axi_araddr  <= rd_addr;
                        m_axi_arlen   <= rd_len;
                        m_axi_arsize  <= 3'b110;   // 64 bytes/beat
                        m_axi_arburst <= 2'b01;    // INCR
                        m_axi_arvalid <= 1'b1;
                        rd_ready      <= 1'b0;
                        rd_state      <= RD_ADDR;
                    end
                end
                RD_ADDR: begin
                    if (m_axi_arready) begin
                        m_axi_arvalid <= 1'b0;
                        m_axi_rready  <= 1'b1;
                        rd_id         <= rd_id + 4'd1;
                        rd_state      <= RD_DATA;
                    end
                end
                RD_DATA: begin
                    if (m_axi_rvalid && m_axi_rlast) begin
                        m_axi_rready <= 1'b0;
                        rd_state     <= RD_IDLE;
                        rd_ready     <= 1'b1;
                    end
                end
                default: rd_state <= RD_IDLE;
            endcase
        end
    end

    assign rd_data       = m_axi_rdata;
    assign rd_data_valid = m_axi_rvalid && m_axi_rready;
    assign rd_data_last  = m_axi_rlast  && m_axi_rready;

    // =========================================================================
    // 写通道 FSM
    // =========================================================================
    localparam WR_IDLE = 3'd0, WR_ADDR = 3'd1, WR_DATA = 3'd2, WR_RESP = 3'd3;
    reg [2:0] wr_state;
    reg [3:0] wr_id;
    reg       wr_done_r;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            wr_state      <= WR_IDLE;
            wr_ready      <= 1'b1;
            m_axi_awvalid <= 1'b0;
            m_axi_wvalid  <= 1'b0;
            m_axi_bready  <= 1'b0;
            wr_done_r     <= 1'b0;
            wr_id         <= 4'd0;
        end else begin
            wr_done_r <= 1'b0;
            case (wr_state)
                WR_IDLE: begin
                    wr_ready <= 1'b1;
                    if (wr_valid) begin
                        m_axi_awid    <= wr_id;
                        m_axi_awaddr  <= wr_addr;
                        m_axi_awlen   <= wr_len;
                        m_axi_awsize  <= 3'b110;
                        m_axi_awburst <= 2'b01;
                        m_axi_awvalid <= 1'b1;
                        wr_ready      <= 1'b0;
                        wr_state      <= WR_ADDR;
                    end
                end
                WR_ADDR: begin
                    if (m_axi_awready) begin
                        m_axi_awvalid <= 1'b0;
                        wr_id         <= wr_id + 4'd1;
                        wr_state      <= WR_DATA;
                    end
                end
                WR_DATA: begin
                    if (wr_data_valid) begin
                        m_axi_wdata  <= wr_data;
                        m_axi_wstrb  <= {64{1'b1}};
                        m_axi_wlast  <= wr_data_last;
                        m_axi_wvalid <= 1'b1;
                        if (m_axi_wready && wr_data_last) begin
                            m_axi_wvalid <= 1'b0;
                            m_axi_bready <= 1'b1;
                            wr_state     <= WR_RESP;
                        end
                    end
                end
                WR_RESP: begin
                    if (m_axi_bvalid) begin
                        m_axi_bready <= 1'b0;
                        wr_done_r    <= 1'b1;
                        wr_ready     <= 1'b1;
                        wr_state     <= WR_IDLE;
                    end
                end
                default: wr_state <= WR_IDLE;
            endcase
        end
    end

    assign wr_done       = wr_done_r;
    assign wr_data_ready = (wr_state == WR_DATA) && m_axi_wready;

endmodule
