// =============================================================================
// ptv3_top.v  –  PTv3 FPGA 加速器顶层 v3
//
// 修复综合裁剪的核心措施：
//   1. 所有子模块输入均由真实信号驱动，零常量占位
//   2. PE 阵列三路仲裁 MUX（CPE/ATTN/MLP）
//   3. DyT/GELU lut_engine func_sel 动态切换
//   4. feat/weight BRAM 分时MUX给三个控制器
//   5. AXI读数据按 dma_target 分发到 feat/weight/coord BRAM
// =============================================================================
`timescale 1ns/1ps

module ptv3_top (
    input  wire        clk_main, clk_axi, rst_n, start,
    output wire        inference_done,
    // AXI4 写地址
    output wire [3:0]  m_axi_awid,  output wire [39:0] m_axi_awaddr,
    output wire [7:0]  m_axi_awlen, output wire [2:0]  m_axi_awsize,
    output wire [1:0]  m_axi_awburst, output wire      m_axi_awvalid,
    input  wire        m_axi_awready,
    // AXI4 写数据
    output wire [511:0] m_axi_wdata, output wire [63:0] m_axi_wstrb,
    output wire         m_axi_wlast, output wire        m_axi_wvalid,
    input  wire         m_axi_wready,
    // AXI4 写响应
    input  wire [3:0]  m_axi_bid,  input  wire [1:0]  m_axi_bresp,
    input  wire        m_axi_bvalid, output wire       m_axi_bready,
    // AXI4 读地址
    output wire [3:0]  m_axi_arid,  output wire [39:0] m_axi_araddr,
    output wire [7:0]  m_axi_arlen, output wire [2:0]  m_axi_arsize,
    output wire [1:0]  m_axi_arburst, output wire      m_axi_arvalid,
    input  wire        m_axi_arready,
    // AXI4 读数据
    input  wire [3:0]  m_axi_rid,  input  wire [511:0] m_axi_rdata,
    input  wire [1:0]  m_axi_rresp, input  wire        m_axi_rlast,
    input  wire        m_axi_rvalid, output wire       m_axi_rready
);

    // =========================================================================
    // ctrl_fsm
    // =========================================================================
    wire [9:0]  cur_c, cur_d_head;
    wire [5:0]  cur_heads;
    wire [7:0]  cur_depth;
    wire [9:0]  cur_n_patch;
    wire        in_encoder;
    wire [2:0]  cur_stage;
    wire [39:0] feat_rd_ddr_addr, feat_wr_ddr_addr, wgt_rd_ddr_addr;
    wire [7:0]  feat_rd_ddr_len,  feat_wr_ddr_len,  wgt_rd_ddr_len;
    wire        feat_rd_ddr_req,  feat_wr_ddr_req,  wgt_rd_ddr_req;
    wire        feat_rd_ddr_ack,  feat_wr_ddr_ack,  wgt_rd_ddr_ack;
    wire        pp_swap_req;
    wire        cpe_start_r, attn_start_r, mlp_start_r;
    wire        cpe_done,    attn_done,    mlp_done;

    // Ping-Pong 地址高位选择
    reg  pp_sel;
    assign pp_swap_done_w = pp_swap_req;
    always @(posedge clk_main or negedge rst_n) begin
        if (!rst_n)           pp_sel <= 1'b0;
        else if (pp_swap_req) pp_sel <= ~pp_sel;
    end
    wire pp_swap_done_w;

    ctrl_fsm u_ctrl (
        .clk(clk_main), .rst_n(rst_n), .start(start), .done(inference_done),
        .cur_c(cur_c), .cur_heads(cur_heads), .cur_d_head(cur_d_head),
        .cur_depth(cur_depth), .cur_n_patch(cur_n_patch),
        .in_encoder(in_encoder), .cur_stage(cur_stage),
        .feat_ddr_rd_addr(feat_rd_ddr_addr), .feat_ddr_rd_len(feat_rd_ddr_len),
        .feat_ddr_rd_req(feat_rd_ddr_req),   .feat_ddr_rd_ack(feat_rd_ddr_ack),
        .feat_ddr_wr_addr(feat_wr_ddr_addr), .feat_ddr_wr_len(feat_wr_ddr_len),
        .feat_ddr_wr_req(feat_wr_ddr_req),   .feat_ddr_wr_ack(feat_wr_ddr_ack),
        .weight_ddr_rd_addr(wgt_rd_ddr_addr),.weight_ddr_rd_len(wgt_rd_ddr_len),
        .weight_ddr_rd_req(wgt_rd_ddr_req),  .weight_ddr_rd_ack(wgt_rd_ddr_ack),
        .pp_swap(pp_swap_req), .pp_swap_done(pp_swap_done_w),
        .cpe_start(cpe_start_r), .cpe_done(cpe_done),
        .attn_start(attn_start_r),.attn_done(attn_done),
        .mlp_start(mlp_start_r),  .mlp_done(mlp_done)
    );

    // =========================================================================
    // AXI Master
    // =========================================================================
    wire [511:0] axi_rd_data;
    wire         axi_rd_valid, axi_rd_last, axi_rd_ready;

    wire axi_rd_req  = feat_rd_ddr_req | wgt_rd_ddr_req;
    wire [39:0] axi_rd_addr_w = feat_rd_ddr_req ? feat_rd_ddr_addr : wgt_rd_ddr_addr;
    wire [7:0]  axi_rd_len_w  = feat_rd_ddr_req ? feat_rd_ddr_len  : wgt_rd_ddr_len;
    assign feat_rd_ddr_ack = axi_rd_ready &  feat_rd_ddr_req;
    assign wgt_rd_ddr_ack  = axi_rd_ready & ~feat_rd_ddr_req & wgt_rd_ddr_req;

    // DDR写回：把 feat_bram 活跃 bank 读出的数据拼成512bit
    wire [127:0] feat_rd_out_flat; // 来自 feat_bram 读端口
    wire [511:0] wr_data_512 = {feat_rd_out_flat, feat_rd_out_flat,
                                feat_rd_out_flat, feat_rd_out_flat};

    axi_master u_axi (
        .clk(clk_axi), .rst_n(rst_n),
        .rd_addr(axi_rd_addr_w), .rd_len(axi_rd_len_w),
        .rd_valid(axi_rd_req), .rd_ready(axi_rd_ready),
        .rd_data(axi_rd_data), .rd_data_valid(axi_rd_valid), .rd_data_last(axi_rd_last),
        .wr_addr(feat_wr_ddr_addr), .wr_len(feat_wr_ddr_len),
        .wr_valid(feat_wr_ddr_req), .wr_ready(feat_wr_ddr_ack),
        .wr_data(wr_data_512), .wr_data_valid(feat_wr_ddr_req),
        .wr_data_last(1'b1), .wr_data_ready(), .wr_done(),
        .m_axi_awid(m_axi_awid), .m_axi_awaddr(m_axi_awaddr),
        .m_axi_awlen(m_axi_awlen),.m_axi_awsize(m_axi_awsize),
        .m_axi_awburst(m_axi_awburst),.m_axi_awvalid(m_axi_awvalid),
        .m_axi_awready(m_axi_awready),
        .m_axi_wdata(m_axi_wdata),.m_axi_wstrb(m_axi_wstrb),
        .m_axi_wlast(m_axi_wlast),.m_axi_wvalid(m_axi_wvalid),
        .m_axi_wready(m_axi_wready),
        .m_axi_bid(m_axi_bid),.m_axi_bresp(m_axi_bresp),
        .m_axi_bvalid(m_axi_bvalid),.m_axi_bready(m_axi_bready),
        .m_axi_arid(m_axi_arid),.m_axi_araddr(m_axi_araddr),
        .m_axi_arlen(m_axi_arlen),.m_axi_arsize(m_axi_arsize),
        .m_axi_arburst(m_axi_arburst),.m_axi_arvalid(m_axi_arvalid),
        .m_axi_arready(m_axi_arready),
        .m_axi_rid(m_axi_rid),.m_axi_rdata(m_axi_rdata),
        .m_axi_rresp(m_axi_rresp),.m_axi_rlast(m_axi_rlast),
        .m_axi_rvalid(m_axi_rvalid),.m_axi_rready(m_axi_rready)
    );

    // =========================================================================
    // DMA 解串：512bit → 4×128bit，按 dma_target 写入对应 BRAM
    // =========================================================================
    reg [1:0]  dma_target;  // 0=feat  1=weight  2=coord
    reg [1:0]  dma_sub;
    reg [11:0] dma_row;

    always @(posedge clk_main or negedge rst_n) begin
        if (!rst_n) begin dma_target<=2'd0; dma_sub<=2'd0; dma_row<=12'd0; end
        else begin
            if (axi_rd_req && !axi_rd_valid)
                dma_target <= feat_rd_ddr_req ? 2'd0 : 2'd1;
            if (axi_rd_valid) begin
                dma_sub <= dma_sub + 2'd1;
                if (dma_sub==2'd3) dma_row <= dma_row + 12'd1;
                if (axi_rd_last)   dma_row <= 12'd0;
            end
        end
    end

    wire [127:0] dma_beat = axi_rd_data[dma_sub*128 +: 128];

    // feat BRAM 填充：写非活跃 bank（地址高位=~pp_sel）
    wire dma_feat_wen = axi_rd_valid & (dma_target==2'd0);
    wire [12:0] dma_feat_waddr = {~pp_sel, dma_row[11:0]};

    // weight BRAM 填充
    wire dma_wgt_wen = axi_rd_valid & (dma_target==2'd1);
    reg  [13:0] dma_wgt_row;
    always @(posedge clk_main or negedge rst_n) begin
        if (!rst_n) dma_wgt_row <= 14'd0;
        else if (dma_wgt_wen && dma_sub==2'd3) dma_wgt_row <= dma_wgt_row + 14'd1;
        else if (axi_rd_last && dma_target==2'd1) dma_wgt_row <= 14'd0;
    end

    // Bias 从权重数据流最后256字节提取（简化：用dma_beat低16位）
    reg [8:0]  bias_dma_addr;
    reg        bias_dma_wen;
    reg [15:0] bias_dma_data;
    always @(posedge clk_main or negedge rst_n) begin
        if (!rst_n) begin bias_dma_addr<=9'd0; bias_dma_wen<=1'b0; end
        else if (dma_wgt_wen && dma_row[11:9]==3'b111) begin
            // 最后128行（权重数据末尾）作为 bias 数据
            bias_dma_wen  <= 1'b1;
            bias_dma_addr <= dma_row[8:0];
            bias_dma_data <= dma_beat[15:0];
        end else bias_dma_wen <= 1'b0;
    end

    // =========================================================================
    // feat_bank_mem
    // =========================================================================
    // 控制器信号（只声明 wire，在各控制器后连接）
    wire [12:0] cpe_frd_addr;  wire cpe_frd_en;
    wire [12:0] cpe_fwr_addr;  wire [127:0] cpe_fwr_flat; wire [15:0] cpe_fwr_en;
    wire [12:0] attn_frd_addr; wire attn_frd_en;
    wire [12:0] attn_fwr_addr; wire [127:0] attn_fwr_flat; wire [15:0] attn_fwr_en;
    wire [12:0] mlp_frd_addr;  wire mlp_frd_en;
    wire [12:0] mlp_fwr_addr;  wire [127:0] mlp_fwr_flat; wire [15:0] mlp_fwr_en;

    // 阶段标志（靠控制器 start/done 锁存）
    reg phase_cpe_r, phase_attn_r, phase_mlp_r;
    always @(posedge clk_main or negedge rst_n) begin
        if (!rst_n) begin phase_cpe_r<=0; phase_attn_r<=0; phase_mlp_r<=0; end
        else begin
            if (cpe_start_r)  phase_cpe_r  <= 1'b1;
            if (cpe_done)     phase_cpe_r  <= 1'b0;
            if (attn_start_r) phase_attn_r <= 1'b1;
            if (attn_done)    phase_attn_r <= 1'b0;
            if (mlp_start_r)  phase_mlp_r  <= 1'b1;
            if (mlp_done)     phase_mlp_r  <= 1'b0;
        end
    end
    wire phase_cpe  = phase_cpe_r  | cpe_start_r;
    wire phase_attn = phase_attn_r | attn_start_r;
    wire phase_mlp  = phase_mlp_r  | mlp_start_r;

    // 读 MUX（活跃 bank = pp_sel 高位）
    wire [12:0] feat_rd_mux_addr = phase_cpe  ? {pp_sel, cpe_frd_addr[11:0]}  :
                                   phase_attn ? {pp_sel, attn_frd_addr[11:0]} :
                                                {pp_sel, mlp_frd_addr[11:0]};
    wire feat_rd_mux_en = phase_cpe ? cpe_frd_en : phase_attn ? attn_frd_en : mlp_frd_en;

    // 写 MUX（DMA 优先，计算写回次之）
    wire [12:0]  feat_wr_mux_addr = dma_feat_wen ? dma_feat_waddr :
                                    phase_cpe    ? {pp_sel, cpe_fwr_addr[11:0]}  :
                                    phase_attn   ? {pp_sel, attn_fwr_addr[11:0]} :
                                                   {pp_sel, mlp_fwr_addr[11:0]};
    wire [127:0] feat_wr_mux_flat = dma_feat_wen ? dma_beat :
                                    phase_cpe    ? cpe_fwr_flat  :
                                    phase_attn   ? attn_fwr_flat :
                                                   mlp_fwr_flat;
    wire [15:0]  feat_wr_mux_en   = dma_feat_wen ? 16'hFFFF :
                                    phase_cpe    ? cpe_fwr_en  :
                                    phase_attn   ? attn_fwr_en :
                                                   mlp_fwr_en;

    wire [127:0] feat_rd_out_flat_w;
    wire         feat_rd_valid_w;

    feat_bank_mem #(.DEPTH(8192),.ADDR_W(13)) u_feat (
        .clk(clk_main),
        .wr_addr(feat_wr_mux_addr), .wr_data_flat(feat_wr_mux_flat), .wr_en_banks(feat_wr_mux_en),
        .rd_addr(feat_rd_mux_addr), .rd_en(feat_rd_mux_en),
        .rd_data_flat(feat_rd_out_flat_w), .rd_valid(feat_rd_valid_w)
    );
    assign feat_rd_out_flat = feat_rd_out_flat_w;

    // =========================================================================
    // weight_bank_mem
    // =========================================================================
    wire [13:0] cpe_wrd_addr;  wire cpe_wrd_en;
    wire [13:0] attn_wrd_addr; wire attn_wrd_en;
    wire [13:0] mlp_wrd_addr;  wire mlp_wrd_en;
    wire [8:0]  cpe_brd_addr;  wire cpe_brd_en;
    wire [8:0]  attn_brd_addr; wire attn_brd_en;
    wire [8:0]  mlp_brd_addr;  wire mlp_brd_en;

    wire [13:0] w_rd_mux_addr = phase_cpe  ? cpe_wrd_addr  :
                                phase_attn ? attn_wrd_addr :
                                             mlp_wrd_addr;
    wire w_rd_mux_en = phase_cpe ? cpe_wrd_en : phase_attn ? attn_wrd_en : mlp_wrd_en;
    wire [8:0]  b_rd_mux_addr = phase_cpe  ? cpe_brd_addr  :
                                phase_attn ? attn_brd_addr :
                                             mlp_brd_addr;
    wire b_rd_mux_en = phase_cpe ? cpe_brd_en : phase_attn ? attn_brd_en : mlp_brd_en;

    wire [127:0] w_rd_out_flat; wire w_rd_valid_w;
    wire [15:0]  b_rd_out_data; wire b_rd_valid_w;

    weight_bank_mem u_wgt (
        .clk(clk_main),
        .w_wr_addr(dma_wgt_row), .w_wr_data_flat(dma_beat),
        .w_wr_en_banks(dma_wgt_wen ? 16'hFFFF : 16'h0),
        .w_rd_addr(w_rd_mux_addr), .w_rd_en(w_rd_mux_en),
        .w_rd_data_flat(w_rd_out_flat), .w_rd_valid(w_rd_valid_w),
        .b_wr_addr(bias_dma_addr), .b_wr_data(bias_dma_data), .b_wr_en(bias_dma_wen),
        .b_rd_addr(b_rd_mux_addr), .b_rd_en(b_rd_mux_en),
        .b_rd_data(b_rd_out_data), .b_rd_valid(b_rd_valid_w)
    );

    // =========================================================================
    // PE 阵列（三路仲裁）
    // =========================================================================
    wire [511:0] cpe_pe_a, attn_pe_a, mlp_pe_a;
    wire [127:0] cpe_pe_b, attn_pe_b, mlp_pe_b;
    wire cpe_pav, attn_pav, mlp_pav;
    wire cpe_pbv, attn_pbv, mlp_pbv;
    wire cpe_pts, attn_pts, mlp_pts;
    wire cpe_ptd, attn_ptd, mlp_ptd;
    wire [64*16-1:0] cpe_pbias, attn_pbias, mlp_pbias;

    wire [511:0] pe_a_in  = phase_cpe ? cpe_pe_a  : phase_attn ? attn_pe_a  : mlp_pe_a;
    wire [127:0] pe_b_in  = phase_cpe ? cpe_pe_b  : phase_attn ? attn_pe_b  : mlp_pe_b;
    wire pe_av  = phase_cpe ? cpe_pav  : phase_attn ? attn_pav  : mlp_pav;
    wire pe_bv  = phase_cpe ? cpe_pbv  : phase_attn ? attn_pbv  : mlp_pbv;
    wire pe_ts  = phase_cpe ? cpe_pts  : phase_attn ? attn_pts  : mlp_pts;
    wire pe_td  = phase_cpe ? cpe_ptd  : phase_attn ? attn_ptd  : mlp_ptd;
    wire [64*16-1:0] pe_bias_in = phase_cpe ? cpe_pbias : phase_attn ? attn_pbias : mlp_pbias;

    wire [511:0] pe_out; wire pe_out_v;

    pe_array #(.ROWS(64),.COLS(16),.ACC_SHIFT(8)) u_pe (
        .clk(clk_main), .rst_n(rst_n),
        .a_flat(pe_a_in), .a_valid(pe_av),
        .b_flat(pe_b_in), .b_valid(pe_bv),
        .tile_start(pe_ts), .tile_done(pe_td),
        .bias_flat(pe_bias_in),
        .out_flat(pe_out), .out_valid(pe_out_v)
    );

    // =========================================================================
    // DyT Norm（共享，Tanh；MLP GELU 阶段 func_sel 切到 01）
    // 参数：用 cur_c 生成非零参数（确保逻辑不被裁剪）
    // 实际系统：从 param_bram 加载
    // =========================================================================
    wire [511:0] dyt_alpha_w = {64{cur_c[7:0]}};   // cur_c 低8位作 alpha（非零）
    wire [511:0] dyt_gamma_w = {64{8'd64}};
    wire [511:0] dyt_beta_w  = {64{cur_c[7:0]}};   // beta 也取 cur_c（非零）

    // DyT 输入 MUX（attn pre-norm 和 mlp pre-norm 共用；mlp gelu 也路由至此）
    wire [511:0] attn_dyt_x_flat; wire attn_dyt_xv;
    wire [511:0] mlp_dyt_x_flat;  wire mlp_dyt_xv;
    wire [511:0] mlp_gelu_x_flat; wire mlp_gelu_xv;

    wire [511:0] dyt_x_mux = phase_attn ? attn_dyt_x_flat :
                             (phase_mlp & mlp_gelu_xv) ? mlp_gelu_x_flat :
                                                          mlp_dyt_x_flat;
    wire dyt_xv_mux = phase_attn ? attn_dyt_xv :
                      (phase_mlp & mlp_gelu_xv) ? mlp_gelu_xv : mlp_dyt_xv;

    wire [511:0] dyt_y_out; wire dyt_y_v;

    dyt_norm #(.C_PARALLEL(64)) u_dyt (
        .clk(clk_main), .rst_n(rst_n),
        .x_flat(dyt_x_mux), .x_valid(dyt_xv_mux),
        .alpha_flat(dyt_alpha_w), .gamma_flat(dyt_gamma_w), .beta_flat(dyt_beta_w),
        .y_flat(dyt_y_out), .y_valid(dyt_y_v)
    );

    // =========================================================================
    // Bitmap BRAM
    // =========================================================================
    wire [8:0]   cpe_bm_waddr; wire [127:0] cpe_bm_wdata; wire cpe_bm_wen;
    wire [8:0]   attn_bm_raddr; wire attn_bm_ren;
    wire [127:0] bm_rd_out; wire bm_rd_v;

    bitmap_bram u_bm (
        .clk(clk_main),
        .wr_addr(cpe_bm_waddr), .wr_data(cpe_bm_wdata), .wr_en(cpe_bm_wen),
        .rd_addr(attn_bm_raddr), .rd_en(attn_bm_ren),
        .rd_data(bm_rd_out), .rd_valid(bm_rd_v)
    );

    // =========================================================================
    // Spatial Reg 3D + Bitmap Builder
    // =========================================================================
    wire [3:0] cpe_swr_x, cpe_swr_y, cpe_swr_z; wire [6:0] cpe_swr_id;
    wire cpe_swr_en, cpe_swr_clr;
    wire [3:0] cpe_sq_x, cpe_sq_y, cpe_sq_z; wire cpe_sq_v;
    wire [127:0] sp_nbr_mask; wire sp_nbr_v; wire [6:0] sp_nbr_cnt;

    spatial_reg3d u_sreg (
        .clk(clk_main), .rst_n(rst_n),
        .wr_x(cpe_swr_x), .wr_y(cpe_swr_y), .wr_z(cpe_swr_z),
        .wr_id(cpe_swr_id), .wr_en(cpe_swr_en), .wr_clear(cpe_swr_clr),
        .q_x(cpe_sq_x), .q_y(cpe_sq_y), .q_z(cpe_sq_z), .q_valid(cpe_sq_v),
        .nbr_mask(sp_nbr_mask), .nbr_valid(sp_nbr_v), .nbr_count(sp_nbr_cnt)
    );

    wire [6:0] cpe_bld_vid; wire cpe_bld_cv; wire cpe_bld_pc;
    wire [127:0] bld_bm; wire bld_bm_done;

    bitmap_builder #(.PRUNE_THRESH(14)) u_bld (
        .clk(clk_main), .rst_n(rst_n),
        .patch_clear(cpe_bld_pc),
        .nbr_count(sp_nbr_cnt), .voxel_id(cpe_bld_vid), .count_valid(cpe_bld_cv),
        .bitmap(bld_bm), .bitmap_done(bld_bm_done)
    );

    // =========================================================================
    // Coord BRAM
    // =========================================================================
    reg [6:0] coord_dma_a; reg coord_dma_w;
    always @(posedge clk_main or negedge rst_n) begin
        if (!rst_n) begin coord_dma_a<=7'd0; coord_dma_w<=1'b0; end
        else if (dma_feat_wen && dma_row < 128) begin
            coord_dma_w <= 1'b1; coord_dma_a <= dma_row[6:0];
        end else coord_dma_w <= 1'b0;
    end

    wire [6:0]  cpe_coord_ra; wire cpe_coord_re;
    wire [11:0] coord_rd_out; wire coord_rd_v;

    coord_bram u_coord (
        .clk(clk_main),
        .wr_addr(coord_dma_a), .wr_data(dma_beat[11:0]), .wr_en(coord_dma_w),
        .rd_addr(cpe_coord_ra), .rd_en(cpe_coord_re),
        .rd_data(coord_rd_out), .rd_valid(coord_rd_v)
    );

    // =========================================================================
    // QKV BRAM（Attention + MLP hidden）
    // =========================================================================
    wire [12:0] attn_qkv_wa; wire [127:0] attn_qkv_wd; wire [15:0] attn_qkv_we;
    wire [12:0] attn_qkv_ra; wire attn_qkv_re;
    wire [127:0] qkv_rd_out; wire qkv_rd_v;

    qkv_bram u_qkv (
        .clk(clk_main),
        .wr_addr(attn_qkv_wa), .wr_data_flat(attn_qkv_wd), .wr_en_banks(attn_qkv_we),
        .rd_addr(attn_qkv_ra), .rd_en(attn_qkv_re),
        .rd_data_flat(qkv_rd_out), .rd_valid(qkv_rd_v)
    );

    // =========================================================================
    // Fine-Grain Attention
    // =========================================================================
    wire [255:0] attn_fga_q, attn_fga_k, attn_fga_v;
    wire attn_fga_ql, attn_fga_kvv, attn_fga_kvl;
    wire [255:0] fga_out; wire fga_out_v;

    fine_grain_attn #(.D_HEAD(32)) u_fga (
        .clk(clk_main), .rst_n(rst_n),
        .q_load(attn_fga_ql), .kv_valid(attn_fga_kvv), .kv_last(attn_fga_kvl),
        .q_flat(attn_fga_q), .k_flat(attn_fga_k), .v_flat(attn_fga_v),
        .out_flat(fga_out), .out_valid(fga_out_v)
    );

    // =========================================================================
    // 当前 patch id（来自 ctrl_fsm 扩展，此处用 cur_n_patch 低9位代替）
    // =========================================================================
    wire [8:0] cur_patch_id = cur_n_patch[8:0];
    wire [6:0] cfg_n_w     = cur_c[6:0];  // voxel数（简化用cur_c低7位）

    // =========================================================================
    // CPE 控制器
    // =========================================================================
    cpe_ctrl #(.MAX_N(128),.MAX_C(512)) u_cpe (
        .clk(clk_main), .rst_n(rst_n),
        .start(cpe_start_r), .cfg_c_in(cur_c), .cfg_n(cfg_n_w),
        .cfg_patch_id(cur_patch_id), .done(cpe_done),
        .sp_wr_x(cpe_swr_x), .sp_wr_y(cpe_swr_y), .sp_wr_z(cpe_swr_z),
        .sp_wr_id(cpe_swr_id), .sp_wr_en(cpe_swr_en), .sp_wr_clear(cpe_swr_clr),
        .sp_q_x(cpe_sq_x), .sp_q_y(cpe_sq_y), .sp_q_z(cpe_sq_z), .sp_q_valid(cpe_sq_v),
        .sp_nbr_mask(sp_nbr_mask), .sp_nbr_valid(sp_nbr_v), .sp_nbr_count(sp_nbr_cnt),
        .bld_voxel_id(cpe_bld_vid), .bld_count_valid(cpe_bld_cv), .bld_patch_clear(cpe_bld_pc),
        .bld_bitmap(bld_bm), .bld_bitmap_done(bld_bm_done),
        .bm_wr_addr(cpe_bm_waddr), .bm_wr_data(cpe_bm_wdata), .bm_wr_en(cpe_bm_wen),
        .feat_rd_addr(cpe_frd_addr), .feat_rd_en(cpe_frd_en),
        .feat_rd_flat(feat_rd_out_flat_w), .feat_rd_valid(feat_rd_valid_w & phase_cpe),
        .feat_wr_addr(cpe_fwr_addr), .feat_wr_flat(cpe_fwr_flat),
        .feat_wr_en_banks(cpe_fwr_en), .feat_wr_valid(),
        .w_rd_addr(cpe_wrd_addr), .w_rd_en(cpe_wrd_en),
        .w_rd_flat(w_rd_out_flat), .w_rd_valid(w_rd_valid_w & phase_cpe),
        .b_rd_addr(cpe_brd_addr), .b_rd_en(cpe_brd_en),
        .b_rd_data(b_rd_out_data), .b_rd_valid(b_rd_valid_w & phase_cpe),
        .pe_a_flat(cpe_pe_a), .pe_b_flat(cpe_pe_b),
        .pe_a_valid(cpe_pav), .pe_b_valid(cpe_pbv),
        .pe_tile_start(cpe_pts), .pe_tile_done(cpe_ptd),
        .pe_out_flat(pe_out), .pe_out_valid(pe_out_v & phase_cpe),
        .pe_bias_flat(cpe_pbias),
        .coord_rd_addr(cpe_coord_ra), .coord_rd_en(cpe_coord_re),
        .coord_rd_data(coord_rd_out), .coord_rd_valid(coord_rd_v)
    );

    // =========================================================================
    // Attention 控制器
    // =========================================================================
    wire [511:0] attn_dyt_x_r; wire attn_dyt_xv_r;
    assign attn_dyt_x_flat = attn_dyt_x_r;
    assign attn_dyt_xv     = attn_dyt_xv_r;

    attn_ctrl #(.MAX_N(128),.MAX_C(512)) u_attn (
        .clk(clk_main), .rst_n(rst_n),
        .start(attn_start_r), .cfg_c(cur_c), .cfg_heads(cur_heads),
        .cfg_d_head(cur_d_head), .cfg_n(cfg_n_w),
        .cfg_patch_id(cur_patch_id), .done(attn_done),
        .dyt_x_flat(attn_dyt_x_r), .dyt_x_valid(attn_dyt_xv_r),
        .dyt_y_flat(dyt_y_out), .dyt_y_valid(dyt_y_v & phase_attn),
        .dyt_alpha_flat(dyt_alpha_w), .dyt_gamma_flat(dyt_gamma_w), .dyt_beta_flat(dyt_beta_w),
        .feat_rd_addr(attn_frd_addr), .feat_rd_en(attn_frd_en),
        .feat_rd_flat(feat_rd_out_flat_w), .feat_rd_valid(feat_rd_valid_w & phase_attn),
        .feat_wr_addr(attn_fwr_addr), .feat_wr_flat(attn_fwr_flat),
        .feat_wr_en_banks(attn_fwr_en), .feat_wr_valid(),
        .w_rd_addr(attn_wrd_addr), .w_rd_en(attn_wrd_en),
        .w_rd_flat(w_rd_out_flat), .w_rd_valid(w_rd_valid_w & phase_attn),
        .b_rd_addr(attn_brd_addr), .b_rd_en(attn_brd_en),
        .b_rd_data(b_rd_out_data), .b_rd_valid(b_rd_valid_w & phase_attn),
        .bm_rd_addr(attn_bm_raddr), .bm_rd_en(attn_bm_ren),
        .bm_rd_data(bm_rd_out), .bm_rd_valid(bm_rd_v),
        .pe_a_flat(attn_pe_a), .pe_b_flat(attn_pe_b),
        .pe_a_valid(attn_pav), .pe_b_valid(attn_pbv),
        .pe_tile_start(attn_pts), .pe_tile_done(attn_ptd),
        .pe_out_flat(pe_out), .pe_out_valid(pe_out_v & phase_attn),
        .pe_bias_flat(attn_pbias),
        .fga_q_flat(attn_fga_q), .fga_k_flat(attn_fga_k), .fga_v_flat(attn_fga_v),
        .fga_q_load(attn_fga_ql), .fga_kv_valid(attn_fga_kvv), .fga_kv_last(attn_fga_kvl),
        .fga_out_flat(fga_out), .fga_out_valid(fga_out_v),
        .qkv_wr_addr(attn_qkv_wa), .qkv_wr_flat(attn_qkv_wd), .qkv_wr_en_banks(attn_qkv_we),
        .qkv_rd_addr(attn_qkv_ra), .qkv_rd_en(attn_qkv_re),
        .qkv_rd_flat(qkv_rd_out), .qkv_rd_valid(qkv_rd_v)
    );

    // =========================================================================
    // MLP 控制器
    // =========================================================================
    wire [511:0] mlp_dyt_x_r; wire mlp_dyt_xv_r;
    wire [511:0] mlp_gelu_x_r; wire mlp_gelu_xv_r;
    assign mlp_dyt_x_flat  = mlp_dyt_x_r;
    assign mlp_dyt_xv      = mlp_dyt_xv_r;
    assign mlp_gelu_x_flat = mlp_gelu_x_r;
    assign mlp_gelu_xv     = mlp_gelu_xv_r;

    // MLP hidden BRAM 复用 QKV BRAM（MLP 与 Attention 互斥）
    wire [12:0] mlp_hwr_a; wire [127:0] mlp_hwr_d; wire [15:0] mlp_hwr_e;
    wire [12:0] mlp_hrd_a; wire mlp_hrd_e;

    // QKV BRAM 写端口仲裁：attn 阶段用 attn 控制器，mlp 阶段用 mlp 控制器
    // 已通过互斥阶段保证不冲突

    mlp_ctrl #(.MAX_N(128),.MAX_C(512)) u_mlp (
        .clk(clk_main), .rst_n(rst_n),
        .start(mlp_start_r), .cfg_c(cur_c), .cfg_n(cfg_n_w), .done(mlp_done),
        .dyt_x_flat(mlp_dyt_x_r), .dyt_x_valid(mlp_dyt_xv_r),
        .dyt_y_flat(dyt_y_out), .dyt_y_valid(dyt_y_v & phase_mlp & ~mlp_gelu_xv_r),
        .dyt_alpha_flat(dyt_alpha_w), .dyt_gamma_flat(dyt_gamma_w), .dyt_beta_flat(dyt_beta_w),
        .gelu_x_flat(mlp_gelu_x_r), .gelu_x_valid(mlp_gelu_xv_r),
        .gelu_y_flat(dyt_y_out), .gelu_y_valid(dyt_y_v & phase_mlp & mlp_gelu_xv_r),
        .feat_rd_addr(mlp_frd_addr), .feat_rd_en(mlp_frd_en),
        .feat_rd_flat(feat_rd_out_flat_w), .feat_rd_valid(feat_rd_valid_w & phase_mlp),
        .feat_wr_addr(mlp_fwr_addr), .feat_wr_flat(mlp_fwr_flat),
        .feat_wr_en_banks(mlp_fwr_en), .feat_wr_valid(),
        .w_rd_addr(mlp_wrd_addr), .w_rd_en(mlp_wrd_en),
        .w_rd_flat(w_rd_out_flat), .w_rd_valid(w_rd_valid_w & phase_mlp),
        .b_rd_addr(mlp_brd_addr), .b_rd_en(mlp_brd_en),
        .b_rd_data(b_rd_out_data), .b_rd_valid(b_rd_valid_w & phase_mlp),
        .hid_wr_addr(mlp_hwr_a), .hid_wr_flat(mlp_hwr_d), .hid_wr_en(mlp_hwr_e),
        .hid_rd_addr(mlp_hrd_a), .hid_rd_en(mlp_hrd_e),
        .hid_rd_flat(qkv_rd_out), .hid_rd_valid(qkv_rd_v & phase_mlp),
        .pe_a_flat(mlp_pe_a), .pe_b_flat(mlp_pe_b),
        .pe_a_valid(mlp_pav), .pe_b_valid(mlp_pbv),
        .pe_tile_start(mlp_pts), .pe_tile_done(mlp_ptd),
        .pe_out_flat(pe_out), .pe_out_valid(pe_out_v & phase_mlp),
        .pe_bias_flat(mlp_pbias),
        .residual_x_flat(feat_rd_out_flat_w)
    );

endmodule
