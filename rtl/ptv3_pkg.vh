// =============================================================================
// ptv3_pkg.vh  –  全局参数定义
// 所有模块 `include 本文件，保持参数统一
// =============================================================================

// ---------- 数据精度 ----------
`define ACT_W    8   // INT8 激活（量化后）
`define W_W      8   // INT8 权重
`define BIAS_W  16   // INT16 bias
`define ACC_W   32   // INT32 累加器
`define OUT_W    8   // INT8 输出（量化后写回）

// ---------- 网络结构 ----------
`define PATCH_N  128  // patch内voxel数
`define GRID_B     4  // 空间格子位宽 -> 16^3

// ---------- PE 阵列 ----------
`define PE_ROWS  64   // 输出通道方向并行
`define PE_COLS  16   // 内积方向并行（tile宽）
// 每周期输入：PE_COLS 个INT8激活 + PE_COLS 个INT8权重
// 每周期输出：PE_ROWS 个INT32累加（tile结束时）

// ---------- BRAM Bank ----------
// 特征存储：16-bank，每bank 1个BRAM18，16路并行读出
// 每行读出 PE_COLS*ACT_W = 128 bits（16个INT8）
`define FEAT_BANKS   16   // = PE_COLS
`define FEAT_BANK_W   8   // INT8 per bank entry

// 权重存储：16-bank，每bank 1个BRAM18
`define W_BANKS      16
`define W_BANK_W      8

// bias存储：独立BRAM，按输出channel索引，INT16
`define BIAS_BANK_W  16
