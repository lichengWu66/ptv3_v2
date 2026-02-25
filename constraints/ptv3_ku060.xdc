# =============================================================================
# ptv3_ku060.xdc  –  xcku060-ffva1156-2-i 时序与布局约束
# =============================================================================

# ---- 时钟定义 ----
create_clock -name clk_main -period 6.666 [get_ports clk_main]  ;# 150 MHz
create_clock -name clk_axi  -period 3.333 [get_ports clk_axi]   ;# 300 MHz

# ---- 时钟域隔离（异步CDC）----
set_clock_groups -asynchronous \
    -group [get_clocks clk_main] \
    -group [get_clocks clk_axi]

# ---- 多周期路径 ----
# LUT Engine BRAM 读延迟（读后第2拍才处理）
set_multicycle_path -setup 2 \
    -from [get_cells -hierarchical -filter {NAME =~ *lut_mem*}] \
    -to   [get_cells -hierarchical -filter {NAME =~ *lut_data*}]
set_multicycle_path -hold  1 \
    -from [get_cells -hierarchical -filter {NAME =~ *lut_mem*}] \
    -to   [get_cells -hierarchical -filter {NAME =~ *lut_data*}]

# ---- Pblock 布局约束 ----

# PE阵列：需要密集DSP区域（KU060 DSP在X0..X3区域）
create_pblock pb_pe_array
add_cells_to_pblock pb_pe_array [get_cells u_pe]
resize_pblock pb_pe_array -add {CLOCKREGION_X0Y0:CLOCKREGION_X1Y4}
set_property CONTAIN_ROUTING true [get_pblocks pb_pe_array]

# 空间寄存器（LUTRAM密集，远离DSP）
create_pblock pb_sreg
add_cells_to_pblock pb_sreg [get_cells u_sreg]
resize_pblock pb_sreg -add {CLOCKREGION_X2Y0:CLOCKREGION_X3Y1}

# DyT Norm（64个lut_engine并行，LUT密集）
create_pblock pb_dyt
add_cells_to_pblock pb_dyt [get_cells u_dyt]
resize_pblock pb_dyt -add {CLOCKREGION_X2Y2:CLOCKREGION_X3Y4}

# 特征BRAM（靠近PE阵列，短路由）
create_pblock pb_feat_bram
add_cells_to_pblock pb_feat_bram [get_cells u_feat_bram]
resize_pblock pb_feat_bram -add {CLOCKREGION_X0Y5:CLOCKREGION_X1Y6}

# 权重BRAM
create_pblock pb_weight_bram
add_cells_to_pblock pb_weight_bram [get_cells u_weight_bram]
resize_pblock pb_weight_bram -add {CLOCKREGION_X2Y5:CLOCKREGION_X3Y6}

# AXI Master（靠近IO Bank，优化DDR走线）
create_pblock pb_axi
add_cells_to_pblock pb_axi [get_cells u_axi]
resize_pblock pb_axi -add {CLOCKREGION_X4Y0:CLOCKREGION_X5Y3}

# ctrl_fsm（小模块，随机布局）
create_pblock pb_ctrl
add_cells_to_pblock pb_ctrl [get_cells u_ctrl]
resize_pblock pb_ctrl -add {CLOCKREGION_X4Y4:CLOCKREGION_X5Y7}

# Fine-grain attention
create_pblock pb_fga
add_cells_to_pblock pb_fga [get_cells u_fga]
resize_pblock pb_fga -add {CLOCKREGION_X0Y7:CLOCKREGION_X1Y9}

# ---- BRAM 输出寄存器使能（改善时序）----
# Vivado在综合时自动处理BRAM输出寄存器

# ---- DSP流水配置 ----
# 在 pe_mac 里 Vivado 会自动使用 MREG=1, PREG=1 实现500MHz流水

# ---- Bitstream配置 ----
set_property BITSTREAM.CONFIG.SPI_BUSWIDTH  4    [current_design]
set_property CONFIG_MODE                    SPIx4 [current_design]
set_property BITSTREAM.GENERAL.COMPRESS     TRUE  [current_design]
set_property BITSTREAM.CONFIG.CONFIGRATE    33    [current_design]
