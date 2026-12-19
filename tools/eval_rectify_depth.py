#!/usr/bin/env python3
"""
双目极线校正残差量化评估 + 深度换算表 + FPGA UART 状态字解码工具
用法:
  python3 tools/eval_rectify_depth.py                    # 输出极线校正参数、视差->深度(mm)对照表
  python3 tools/eval_rectify_depth.py --decode 90280400  # 解码串口 B pix=90280400 状态字
"""
import argparse
import json
import math
from pathlib import Path


def s5(v: int) -> int:
    return v - 32 if (v & 0x10) else v


def s8(v: int) -> int:
    return v - 256 if (v & 0x80) else v


def decode_b_pix(hex_str: str) -> None:
    val = int(hex_str, 16)
    cal_locked  = (val >> 31) & 0x1
    disp_mode   = (val >> 29) & 0x3
    proc_ready  = (val >> 28) & 0x1
    cmap_sel    = (val >> 26) & 0x3
    invalid_pct = (val >> 18) & 0xFF
    cal_dy_px   = s8((val >> 10) & 0xFF)
    dy_l        = s5((val >> 5) & 0x1F)
    dy_r        = s5(val & 0x1F)

    mode_names = {0: "0:原始A+B", 1: "1:校正A+B(含水平极线)", 2: "2:校正A+深度热力图"}
    cmap_names = {0: "0:Turbo", 1: "1:Jet", 2: "2:Hot", 3: "3:Gray"}
    print(f"=== FPGA UART B pix=0x{val:08X} 解码 ===")
    print(f"  显示模式 (KEY0)   : {mode_names.get(disp_mode, disp_mode)}")
    print(f"  伪彩色   (KEY1短按): {cmap_names.get(cmap_sel, cmap_sel)}")
    print(f"  双目管线就绪      : {proc_ready}")
    print(f"  自动极线锁定      : {cal_locked}")
    print(f"  自动垂直补偿 dy   : {cal_dy_px:+d} px")
    print(f"  左右区竖直残差    : left={dy_l:+d} px, right={dy_r:+d} px")
    print(f"  深度无效点比例    : {invalid_pct}%")


def show_calibration_summary(calib_path: Path) -> None:
    if not calib_path.exists():
        print(f"未找到标定文件: {calib_path}")
        return
    data = json.loads(calib_path.read_text(encoding="utf-8"))
    f_a = data.get("f_A", data.get("fx_A", 503.38))
    f_b = data.get("f_B", data.get("fx_B", 506.14))
    f_avg = 0.5 * (f_a + f_b)
    b_mm = data.get("baseline_mm", 61.28)
    print("=== 双目标定参数与视差-深度换算 (Z = f * B / d) ===")
    print(f"  f_A={f_a:.2f} px, f_B={f_b:.2f} px, f_avg={f_avg:.2f} px, Baseline={b_mm:.2f} mm")
    print(f"  f * B = {f_avg * b_mm:.1f} px*mm")
    print("\n  视差 d (px) | 换算深度 Z (mm) | 深度 (cm)")
    print("  ------------+-----------------+----------")
    for d in [4, 8, 12, 16, 20, 24, 32, 40, 48, 56, 63]:
        z_mm = (f_avg * b_mm) / d
        print(f"  {d:11d} | {z_mm:15.1f} | {z_mm/10.0:8.1f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--calib", default="calibration/result.json", help="标定结果 JSON 路径")
    ap.add_argument("--decode", default="", help="解码 FPGA 串口打印的 B pix 十六进制值")
    args = ap.parse_args()

    if args.decode:
        decode_b_pix(args.decode)
    else:
        show_calibration_summary(Path(args.calib))


if __name__ == "__main__":
    main()
