#!/usr/bin/env python3
"""
gen_lut_i8.py  -  生成 INT8 输入的分段线性LUT参数文件
                   lut_params_i8.hex

格式：每行32位 = {slope[15:0], intercept[15:0]}
      slope/intercept 均为 Q8.8 定点（INT16）
      段索引 = INT8输入值直接（256个段，覆盖 -128..127）

函数：
  func 0 (idx 0x000..0x0FF): tanh(x/16)  （x INT8，等效 Q4.4 输入）
  func 1 (idx 0x100..0x1FF): GELU(x/16)
  func 2 (idx 0x200..0x2FF): 2^(x/16)    （x<=0，用于attention exp）

Q8.8: value = int16_val / 256.0
输入映射：INT8 x -> 实数 x_real = x / 16.0（Q4.4解释）
"""

import numpy as np

def to_q88(v):
    """Float -> Q8.8 INT16，钳位到[-128, 127.996]"""
    r = int(round(v * 256.0))
    return max(-32768, min(32767, r))

def tanh_real(x_i8):
    return np.tanh(x_i8 / 16.0)

def gelu_real(x_i8):
    x = x_i8 / 16.0
    return 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0/np.pi) * (x + 0.044715*x**3)))

def exp2_real(x_i8):
    x = x_i8 / 16.0
    return 2.0 ** np.clip(x, -8.0, 0.0)

def compute_segment(f, x_i8):
    """
    对输入 INT8 值 x_i8，计算斜率和截距（Q8.8）
    y = slope * x_i8 + intercept  (在 x_i8 附近线性近似)
    """
    x0 = x_i8
    x1 = x_i8 + 1  # 下一个整数点
    y0 = f(x0)
    y1 = f(x1)
    slope_real     = (y1 - y0) / 1.0   # 斜率（每单位INT8变化）
    intercept_real = y0 - slope_real * x0
    return to_q88(slope_real), to_q88(intercept_real)

def gen_func(f, label):
    """生成256个段的 (slope, intercept) 列表"""
    params = []
    max_err = 0.0
    for x_i8 in range(-128, 128):
        s, ic = compute_segment(f, x_i8)
        params.append((s, ic))
        # 验证精度
        y_approx = (s / 256.0) * x_i8 + (ic / 256.0)
        y_exact  = f(x_i8)
        max_err  = max(max_err, abs(y_approx - y_exact))
    print(f"  {label}: 256 segs, max_err={max_err:.6f} ({max_err/2*100:.3f}%)")
    return params

def main():
    print("生成 lut_params_i8.hex...")
    params = []
    params += gen_func(tanh_real, "Tanh")
    params += gen_func(gelu_real, "GELU")
    params += gen_func(exp2_real, "Exp2")

    # 写文件（1024行，func 3 留空用0）
    with open("lut_params_i8.hex", "w") as f:
        for s, ic in params:
            word = ((s & 0xFFFF) << 16) | (ic & 0xFFFF)
            f.write(f"{word:08x}\n")
        # func 3：填0（未使用）
        for _ in range(256):
            f.write("00000000\n")

    print(f"写出 {len(params)+256} 行 -> lut_params_i8.hex")
    print(f"文件大小：{(len(params)+256)*4/1024:.1f} KB")

    # 输出验证样本
    print("\n验证样本：")
    for x in [-8, -4, -2, -1, 0, 1, 2, 4, 8]:
        xi = min(127, max(-128, x*16))
        s, ic = params[xi + 128]        # tanh表，偏移128
        y_approx = (s/256.0)*xi + ic/256.0
        y_exact  = tanh_real(xi)
        print(f"  tanh({x:.1f})={y_exact:.4f}, approx={y_approx:.4f}")

if __name__ == "__main__":
    main()
