#!/usr/bin/env python3
"""
fpga_depth_golden.py —— stereo_core_v2 纯整数定点黄金模型（IC 前后端协同参考）

设计原则：
  - 禁用一切 OpenCV 黑盒立体匹配/滤波函数，严格按 FPGA 硬件行缓冲、定点位宽与单遍流式顺序计算。
  - 直接借鉴 EscapeTHU/awesome-sgbm 与 RT-libSGM 三个关键改进：
      1) 统一左目坐标 (x_L, x_R = x_L - d)，与 Mac Python 逐像素对齐；
      2) AD-Census 融合代价 (5x5 16-bit Census + RGB565 绝对差)，补齐黑衣/白墙弱纹理；
      3) 相对比例唯一性校验 (sec - best > best >> uniq_shift，零乘法器) + 同遍免费 LRC 左右一致性校验；
  - 忠于原始匹配：无效点/遮挡黑边严格保持 0（纯黑），不做强制填洞。

用法：
  # 1) 直接在真实静态图上并排对比（旧FPGA 3x3 Census vs 新 v2 定点核 vs Mac SGBM-HH+LRC）
  python3 tools/fpga_depth_golden.py --a captures/lab_latest/raw_a.png --b captures/lab_latest/raw_b.png

  # 2) 从网口抓取 1 对同帧实时画面验证
  python3 tools/fpga_depth_golden.py --live

  # 3) 导出给 iverilog 做 bit-exact 对拍的 hex 测试向量
  python3 tools/fpga_depth_golden.py --a raw_a.png --b raw_b.png --export-hex sim_vec/

  # 4) 在无实拍图时运行带遮挡/弱纹理/噪声的基准自检
  python3 tools/fpga_depth_golden.py --selftest
"""
import argparse
import glob
import json
import os
import sys
import time

import cv2
import numpy as np

W, H = 400, 480
W_H = W // 2  # 200 (2x 水平盒式降采样)
MAX_DISP_H = 112  # d_half = 0..111 (全分辨 0..222 px)

CENSUS_OFFSETS = [
    (-2, -2), (-2, 0), (-2, 2),
    (-1, -1), (-1, 0), (-1, 1),
    (0, -2),  (0, -1), (0, 1),  (0, 2),
    (1, -1),  (1, 0),  (1, 1),
    (2, -2),  (2, 0),  (2, 2),
]
POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(65536)], dtype=np.uint16)


def bgr_to_rgb565_quant(bgr: np.ndarray):
    """按 FPGA RGB565 (5-6-5) 截断并计算整数亮度 Y=(R+2G+B)>>2 (8-bit)"""
    r5 = (bgr[:, :, 2] >> 3).astype(np.uint16)  # 0..31
    g6 = (bgr[:, :, 1] >> 2).astype(np.uint16)  # 0..63
    b5 = (bgr[:, :, 0] >> 3).astype(np.uint16)  # 0..31
    r8 = (r5 << 3) | (r5 >> 2)
    g8 = (g6 << 2) | (g6 >> 4)
    b8 = (b5 << 3) | (b5 >> 2)
    y8 = ((r8 + (g8 << 1) + b8) >> 2).astype(np.uint8)
    return r5, g6, b5, y8


def decimate_2x_h(arr: np.ndarray) -> np.ndarray:
    """2x 水平盒式均值降采样 (400 -> 200)，与 FPGA S_UNPACK 完全一致"""
    return ((arr[:, 0::2].astype(np.uint16) + arr[:, 1::2].astype(np.uint16)) >> 1).astype(arr.dtype)


def census_5x5_16(y_img: np.ndarray) -> np.ndarray:
    """5x5 对称 16-bit Census 变换"""
    h, w = y_img.shape
    yp = np.pad(y_img, 2, mode="edge")
    c = y_img.astype(np.int16)
    bits = np.zeros((h, w), dtype=np.uint16)
    for i, (dy, dx) in enumerate(CENSUS_OFFSETS):
        nb = yp[2 + dy:2 + dy + h, 2 + dx:2 + dx + w].astype(np.int16)
        bits |= ((nb < c).astype(np.uint16) << i)
    return bits


def box_sum_int(img: np.ndarray, k: int) -> np.ndarray:
    """纯整数 k×k 盒式求和（边界 edge 延拓，零浮点）"""
    r = k // 2
    p = np.pad(img.astype(np.int32), r, mode="edge")
    h, w = img.shape
    out = np.zeros((h, w), dtype=np.int32)
    for dy in range(k):
        for dx in range(k):
            out += p[dy:dy + h, dx:dx + w]
    return out


def colorize_adapt32(disp: np.ndarray, d_max: int = MAX_DISP_H) -> np.ndarray:
    """与 FPGA 32-bin P3..P97 自适应拉伸一致的 Turbo 伪彩（无效点严格纯黑）"""
    valid = disp > 0
    if valid.sum() >= 64:
        lo = float(np.percentile(disp[valid], 3))
        hi = float(np.percentile(disp[valid], 97))
        span = max(16.0, hi - lo)
        u8 = np.clip((disp.astype(np.float32) - lo) * (255.0 / span), 0, 255).astype(np.uint8)
    else:
        u8 = np.clip(disp.astype(np.float32) * (255.0 / max(1, d_max)), 0, 255).astype(np.uint8)
    vis = cv2.applyColorMap(u8, cv2.COLORMAP_TURBO)
    vis[~valid] = (0, 0, 0)
    return vis


def run_fpga_v1_old(rect_l: np.ndarray, rect_r: np.ndarray) -> np.ndarray:
    """模拟旧版 FPGA (3x3 16-bit Census + 4-path SGM + 固定 UNIQ_MIN=18 + 无 LRC)"""
    _, _, _, yl = bgr_to_rgb565_quant(rect_l)
    _, _, _, yr = bgr_to_rgb565_quant(rect_r)
    yl_h, yr_h = decimate_2x_h(yl), decimate_2x_h(yr)
    cl, cr = census_5x5_16(yl_h), census_5x5_16(yr_h)
    h, w = yl_h.shape

    P1, P2, BOX_MAX, UNIQ_MIN = 10, 42, 48, 18
    lv = np.zeros((w, MAX_DISP_H), dtype=np.int32)
    ldl = np.zeros((w, MAX_DISP_H), dtype=np.int32)
    ldr = np.zeros((w, MAX_DISP_H), dtype=np.int32)
    min_v = np.zeros(w, dtype=np.int32)
    min_dl = np.zeros(w, dtype=np.int32)
    min_dr = np.zeros(w, dtype=np.int32)
    disp = np.zeros((h, w), dtype=np.uint8)

    ds = np.arange(MAX_DISP_H, dtype=np.int32)
    for y in range(h):
        # 预计算整行代价 (h_box = 3x3 汉明距和, 0..144)
        c_row = np.full((w, MAX_DISP_H), 144, dtype=np.int32)
        for d in range(MAX_DISP_H):
            if d < w:
                ham = POPCOUNT_LUT[cl[y, d:] ^ cr[y, :w - d]].astype(np.int32)
                c_row[d:, d] = ham
        # 近似 3x3 聚合 (与原 FPGA 一致，仅用当前行 + 上下行)
        if 0 < y < h - 1:
            for d in range(MAX_DISP_H):
                if d < w:
                    h_u = POPCOUNT_LUT[cl[y - 1, d:] ^ cr[y - 1, :w - d]].astype(np.int32)
                    h_d = POPCOUNT_LUT[cl[y + 1, d:] ^ cr[y + 1, :w - d]].astype(np.int32)
                    col = c_row[d:, d] + h_u + h_d
                    p = np.pad(col, 1, mode="edge")
                    c_row[d:, d] = p[:-2] + p[1:-1] + p[2:]
        else:
            c_row *= 3

        c_scaled = np.minimum(c_row >> 1, 72)  # 0..72
        lh = np.zeros(MAX_DISP_H, dtype=np.int32)
        min_h = 0
        new_lv = np.zeros_like(lv)
        new_ldl = np.zeros_like(ldl)
        new_ldr = np.zeros_like(ldr)
        new_min_v = np.zeros(w, dtype=np.int32)
        new_min_dl = np.zeros(w, dtype=np.int32)
        new_min_dr = np.zeros(w, dtype=np.int32)

        for x in range(w):
            ci = c_scaled[x]
            if x == 0:
                lh_n = ci.copy()
            else:
                m = np.minimum(
                    np.minimum(lh, np.r_[255, lh[:-1] + P1]),
                    np.minimum(np.r_[lh[1:] + P1, 255], min_h + P2),
                )
                lh_n = np.minimum(ci + m - min_h, 255)
            if y == 0:
                lv_n = ci.copy()
                ldl_n = ci.copy()
                ldr_n = ci.copy()
            else:
                p = lv[x]
                m = np.minimum(
                    np.minimum(p, np.r_[255, p[:-1] + P1]),
                    np.minimum(np.r_[p[1:] + P1, 255], min_v[x] + P2),
                )
                lv_n = np.minimum(ci + m - min_v[x], 255)
                if x > 0:
                    p = ldl[x - 1]
                    m = np.minimum(
                        np.minimum(p, np.r_[255, p[:-1] + P1]),
                        np.minimum(np.r_[p[1:] + P1, 255], min_dl[x - 1] + P2),
                    )
                    ldl_n = np.minimum(ci + m - min_dl[x - 1], 255)
                else:
                    ldl_n = ci.copy()
                if x < w - 1:
                    p = ldr[x + 1]
                    m = np.minimum(
                        np.minimum(p, np.r_[255, p[:-1] + P1]),
                        np.minimum(np.r_[p[1:] + P1, 255], min_dr[x + 1] + P2),
                    )
                    ldr_n = np.minimum(ci + m - min_dr[x + 1], 255)
                else:
                    ldr_n = ci.copy()

            lh, min_h = lh_n, int(lh_n.min())
            new_lv[x], new_min_v[x] = lv_n, int(lv_n.min())
            new_ldl[x], new_min_dl[x] = ldl_n, int(ldl_n.min())
            new_ldr[x], new_min_dr[x] = ldr_n, int(ldr_n.min())

            valid_d = ds <= x
            scost = lh_n + lv_n + ldl_n + ldr_n
            scost_m = np.where(valid_d, scost, 1023)
            bd = int(np.argmin(scost_m))
            bc = int(scost_m[bd])
            sec_m = np.where(valid_d & (np.abs(ds - bd) > 1), scost_m, 1023)
            sc = int(sec_m.min())
            if c_row[x, bd] <= BOX_MAX and sc >= bc + UNIQ_MIN:
                disp[y, x] = max(1, bd)
        lv, ldl, ldr = new_lv, new_ldl, new_ldr
        min_v, min_dl, min_dr = new_min_v, new_min_dl, new_min_dr

    return np.repeat(disp, 2, axis=1)


def run_stereo_core_v2(
    rect_l: np.ndarray,
    rect_r: np.ndarray,
    p1: int = 10,
    p2_flat: int = 88,
    p2_edge: int = 20,
    edge_thr: int = 8,
    uniq_shift: int = 4,
    lrc_tol: int = 2,
    census_k: int = 5,
    use_5path: bool = True,
    use_grad: bool = True,
    use_masked_med: bool = True,
    min_agree: int = 5,
    agree_diff: int = 3,
) -> tuple[np.ndarray, np.ndarray]:
    """
    stereo_core_v2 (v2.2 grad+med 冻结版) 纯整数定点黄金模型
    核心组成（100% 移位/加减/比较，零 DSP 乘法器、零黑盒、忠于原始黑边）：
      1) 2x 水平盒式均值降采样 (400->200)
      2) 5x5 对称 16-bit Census 汉明距 (0..90) + 3x3 水平梯度 |I(x+1)-I(x-1)| 绝对差 (0..36)
         -> 免疫双目 MaixCAM2 自动曝光/白平衡/底噪偏置
      3) 5 路径流式 SGM (L->R, T->B, TL->BR, TR->BL + 行内 R->L) + 边缘自适应 P2
         -> 平坦区强平滑 P2_flat=88，亮度边缘弱罚 P2_edge=20
      4) 比值唯一性 (sec - best > max(5, best >> uniq_shift)) + 单遍 LRC (|d_L - d_R| <= lrc_tol)
      5) 非补洞 3x3 掩膜中值 + 5/9 同值门控（中心为 0 永远输出纯黑 0）
    返回: (full_res_disp_400x480_uint8, half_res_disp_200x480_uint8)
    """
    rl5, gl6, bl5, yl = bgr_to_rgb565_quant(rect_l)
    rr5, gr6, br5, yr = bgr_to_rgb565_quant(rect_r)

    # 2x 水平盒式降采样 (400 -> 200)
    yl_h, yr_h = decimate_2x_h(yl), decimate_2x_h(yr)
    rl_h, rr_h = decimate_2x_h(rl5), decimate_2x_h(rr5)
    gl_h, gr_h = decimate_2x_h(gl6), decimate_2x_h(gr6)
    bl_h, br_h = decimate_2x_h(bl5), decimate_2x_h(br5)
    cl, cr = census_5x5_16(yl_h), census_5x5_16(yr_h)

    h, w = yl_h.shape
    r = census_k // 2
    y_idx = np.clip(np.arange(h)[:, None] + np.arange(-r, r + 1)[None, :], 0, h - 1)
    y_idx3 = np.clip(np.arange(h)[:, None] + np.arange(-1, 2)[None, :], 0, h - 1)

    # 水平梯度 (曝光/白平衡偏置无关，纯减法零 DSP)
    gxl = np.zeros_like(yl_h, dtype=np.int32)
    gxr = np.zeros_like(yr_h, dtype=np.int32)
    gxl[:, 1:-1] = np.clip(yl_h[:, 2:].astype(np.int32) - yl_h[:, :-2].astype(np.int32), -31, 31)
    gxr[:, 1:-1] = np.clip(yr_h[:, 2:].astype(np.int32) - yr_h[:, :-2].astype(np.int32), -31, 31)

    lv = np.zeros((w, MAX_DISP_H), dtype=np.int32)
    ldl = np.zeros((w, MAX_DISP_H), dtype=np.int32)
    ldr = np.zeros((w, MAX_DISP_H), dtype=np.int32)
    min_v = np.zeros(w, dtype=np.int32)
    min_dl = np.zeros(w, dtype=np.int32)
    min_dr = np.zeros(w, dtype=np.int32)
    disp_l = np.zeros((h, w), dtype=np.uint8)
    ds = np.arange(MAX_DISP_H, dtype=np.int32)

    def sgm_step(ci: np.ndarray, prev: np.ndarray, prev_min: int, p2_val: int) -> np.ndarray:
        m = np.minimum(
            np.minimum(prev, np.r_[255, prev[:-1] + p1]),
            np.minimum(np.r_[prev[1:] + p1, 255], prev_min + p2_val),
        )
        return np.minimum(ci + m - prev_min, 255)

    for y in range(h):
        ys = y_idx[y]
        ys3 = y_idx3[y]
        c_row = np.full((w, MAX_DISP_H), 127, dtype=np.int32)
        for d in range(MAX_DISP_H):
            if d < w:
                n = w - d
                # 5x5 Census 汉明距盒式聚合 (0..90)
                ham_v = np.zeros(n, dtype=np.int32)
                for yy in ys:
                    ham_v += POPCOUNT_LUT[cl[yy, d:] ^ cr[yy, :n]].astype(np.int32)
                p = np.pad(ham_v, r, mode="edge")
                cen_box = p[:-4] + p[1:-3] + p[2:-2] + p[3:-1] + p[4:]
                cen_c = np.minimum(cen_box >> 2, 90)

                if use_grad:
                    # 3x3 盒式水平梯度绝对差 (0..36，免疫双目自动曝光/白平衡差)
                    gv = np.zeros(n, dtype=np.int32)
                    for yy in ys3:
                        gv += np.abs(gxl[yy, d:] - gxr[yy, :n])
                    pg = np.pad(gv, 1, mode="edge")
                    ad_c = np.minimum((pg[:-2] + pg[1:-1] + pg[2:]) >> 2, 36)
                else:
                    ad_v = np.zeros(n, dtype=np.int32)
                    for yy in ys3:
                        ad_v += (
                            np.abs(rl_h[yy, d:].astype(np.int32) - rr_h[yy, :n].astype(np.int32))
                            + (np.abs(gl_h[yy, d:].astype(np.int32) - gr_h[yy, :n].astype(np.int32)) >> 1)
                            + np.abs(bl_h[yy, d:].astype(np.int32) - br_h[yy, :n].astype(np.int32))
                        )
                    pa = np.pad(ad_v, 1, mode="edge")
                    ad_c = np.minimum((pa[:-2] + pa[1:-1] + pa[2:]) >> 3, 36)
                c_row[d:, d] = np.minimum(cen_c + ad_c, 127)

        # 前向 4 路径 (L->R, T->B, TL->BR, TR->BL)
        lh_arr = np.zeros((w, MAX_DISP_H), dtype=np.int32)
        lv_arr = np.zeros((w, MAX_DISP_H), dtype=np.int32)
        ldl_arr = np.zeros((w, MAX_DISP_H), dtype=np.int32)
        ldr_arr = np.zeros((w, MAX_DISP_H), dtype=np.int32)
        lhr_arr = np.zeros((w, MAX_DISP_H), dtype=np.int32)

        lh = np.zeros(MAX_DISP_H, dtype=np.int32)
        min_h = 0
        new_lv = np.zeros_like(lv)
        new_ldl = np.zeros_like(ldl)
        new_ldr = np.zeros_like(ldr)
        new_min_v = np.zeros(w, dtype=np.int32)
        new_min_dl = np.zeros(w, dtype=np.int32)
        new_min_dr = np.zeros(w, dtype=np.int32)

        for x in range(w):
            ci = c_row[x]
            p2_h = (p2_edge if abs(int(yl_h[y, x]) - int(yl_h[y, x - 1])) >= edge_thr else p2_flat) if x > 0 else p2_flat
            lh_n = ci.copy() if x == 0 else sgm_step(ci, lh, min_h, p2_h)
            if y == 0:
                lv_n = ci.copy()
                ldl_n = ci.copy()
                ldr_n = ci.copy()
            else:
                p2_v = p2_edge if abs(int(yl_h[y, x]) - int(yl_h[y - 1, x])) >= edge_thr else p2_flat
                lv_n = sgm_step(ci, lv[x], min_v[x], p2_v)
                if x > 0:
                    p2_dl = p2_edge if abs(int(yl_h[y, x]) - int(yl_h[y - 1, x - 1])) >= edge_thr else p2_flat
                    ldl_n = sgm_step(ci, ldl[x - 1], min_dl[x - 1], p2_dl)
                else:
                    ldl_n = ci.copy()
                if x < w - 1:
                    p2_dr = p2_edge if abs(int(yl_h[y, x]) - int(yl_h[y - 1, x + 1])) >= edge_thr else p2_flat
                    ldr_n = sgm_step(ci, ldr[x + 1], min_dr[x + 1], p2_dr)
                else:
                    ldr_n = ci.copy()

            lh, min_h = lh_n, int(lh_n.min())
            new_lv[x], new_min_v[x] = lv_n, int(lv_n.min())
            new_ldl[x], new_min_dl[x] = ldl_n, int(ldl_n.min())
            new_ldr[x], new_min_dr[x] = ldr_n, int(ldr_n.min())
            lh_arr[x] = lh_n
            lv_arr[x] = lv_n
            ldl_arr[x] = ldl_n
            ldr_arr[x] = ldr_n

        # 第 5 条路径：行内右 -> 左 (R->L) 对称 SGM，仅需 1 行缓存
        if use_5path:
            lhr = np.zeros(MAX_DISP_H, dtype=np.int32)
            min_hr = 0
            for x in range(w - 1, -1, -1):
                ci = c_row[x]
                p2_hr = (p2_edge if abs(int(yl_h[y, x]) - int(yl_h[y, x + 1])) >= edge_thr else p2_flat) if x < w - 1 else p2_flat
                lhr_n = ci.copy() if x == w - 1 else sgm_step(ci, lhr, min_hr, p2_hr)
                lhr, min_hr = lhr_n, int(lhr_n.min())
                lhr_arr[x] = lhr_n

        lv, ldl, ldr = new_lv, new_ldl, new_ldr
        min_v, min_dl, min_dr = new_min_v, new_min_dl, new_min_dr

        # WTA + 相对比例唯一性 + 同遍右目最小代价表 (LRC)
        d_l_row = np.zeros(w, dtype=np.uint8)
        min_cost_r = np.full(w, 4095, dtype=np.int32)
        best_d_r = np.zeros(w, dtype=np.uint8)

        for x in range(w):
            scost = lh_arr[x] + lv_arr[x] + ldl_arr[x] + ldr_arr[x] + (lhr_arr[x] if use_5path else 0)
            valid_d = ds <= x
            scost_m = np.where(valid_d, scost, 4095)
            bd = int(np.argmin(scost_m))
            bc = int(scost_m[bd])
            sec_m = np.where(valid_d & (np.abs(ds - bd) > 1), scost_m, 4095)
            sc = int(sec_m.min())
            if (sc - bc) > max(5, bc >> uniq_shift):
                d_l_row[x] = max(1, bd)

            d_cnt = min(x + 1, MAX_DISP_H)
            xrs = x - np.arange(d_cnt, dtype=np.int32)
            sc_sub = scost[:d_cnt]
            upd = sc_sub < min_cost_r[xrs]
            if np.any(upd):
                ux = xrs[upd]
                min_cost_r[ux] = sc_sub[upd]
                best_d_r[ux] = np.arange(d_cnt, dtype=np.uint8)[upd]

        # 行尾真 LRC 左右一致性校验 (无黑边填洞)
        for x in range(w):
            dl = int(d_l_row[x])
            if dl > 0:
                xr = x - dl
                if 0 <= xr < w and abs(dl - int(best_d_r[xr])) <= lrc_tol:
                    disp_l[y, x] = dl

    # 非补洞 3x3 掩膜中值 + 5/9 同值门控 (center==0 永远输出纯黑 0)
    if use_masked_med:
        gated = np.zeros_like(disp_l)
        for y in range(1, h - 1):
            for x in range(1, w - 1):
                c = int(disp_l[y, x])
                if c == 0:
                    continue
                vals = []
                for dy in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        n = int(disp_l[y + dy, x + dx])
                        if n != 0 and abs(n - c) <= agree_diff:
                            vals.append(n)
                if len(vals) >= min_agree:
                    vals.sort()
                    gated[y, x] = vals[len(vals) >> 1]
        disp_l = gated

    return np.repeat(disp_l, 2, axis=1), disp_l

def make_selftest_pair(seed: int = 42):
    """生成带低纹理背景墙、锐边前景、遮挡边与传感器噪声的基准测试图"""
    rng = np.random.default_rng(seed)
    base = rng.normal(128, 32, size=(H, W + 120, 3))
    # 低纹理平滑背景区域 (模拟白墙/暗衣)
    base[40:220, 80:280] = rng.normal(195, 5, size=(180, 200, 3))
    # 添加大块柔和纹理梯度
    gx = np.linspace(0, 30, W + 120, dtype=np.float32)[None, :, None]
    base = np.clip(base + gx, 0, 255).astype(np.uint8)

    # 右图: 整体偏移 30 px (远景视差 d_bg = 30px)
    # 左图: 整体偏移 0 px
    bg_d = 30
    img_l = base[:, :W].copy()
    img_r = base[:, bg_d:bg_d + W].copy()

    # 前景物体 (真实视差 d_fg = 76px，遮挡左侧背景!)
    fg_d = 76
    fg_tex = np.clip(rng.normal([40, 140, 220], 26, size=(220, 110, 3)), 0, 255).astype(np.uint8)
    cv2.rectangle(fg_tex, (12, 12), (98, 208), (20, 60, 240), 3)
    img_l[180:400, 210:320] = fg_tex
    img_r[180:400, 210 - fg_d:320 - fg_d] = fg_tex

    # 模拟 MaixCAM2 传感器轻度噪声
    img_l = np.clip(img_l.astype(np.int16) + rng.integers(-4, 5, size=img_l.shape), 0, 255).astype(np.uint8)
    img_r = np.clip(img_r.astype(np.int16) + rng.integers(-4, 5, size=img_r.shape), 0, 255).astype(np.uint8)

    gt = np.full((H, W), bg_d, dtype=np.float32)
    gt[180:400, 210:320] = fg_d
    return img_l, img_r, gt


def export_hex_vectors(out_dir: str, img_l: np.ndarray, img_r: np.ndarray, disp_h: np.ndarray):
    """导出给 iverilog bit-exact 对拍用的 hex 测试向量"""
    os.makedirs(out_dir, exist_ok=True)
    def save_rgb565_hex(path, bgr):
        r5 = (bgr[:, :, 2] >> 3).astype(np.uint16)
        g6 = (bgr[:, :, 1] >> 2).astype(np.uint16)
        b5 = (bgr[:, :, 0] >> 3).astype(np.uint16)
        p16 = (r5 << 11) | (g6 << 5) | b5
        with open(path, "w") as f:
            for v in p16.ravel():
                f.write(f"{int(v):04x}\n")
    save_rgb565_hex(os.path.join(out_dir, "left_rgb565.hex"), img_l)
    save_rgb565_hex(os.path.join(out_dir, "right_rgb565.hex"), img_r)
    with open(os.path.join(out_dir, "expected_disp_h.hex"), "w") as f:
        for v in disp_h.ravel():
            f.write(f"{int(v):02x}\n")
    print(f"[Golden] 已导出 Verilog 对拍向量到 {out_dir}/ (left/right_rgb565.hex, expected_disp_h.hex)")


def eval_vs_gt(name: str, disp_full: np.ndarray, gt: np.ndarray):
    roi = (np.arange(W)[None, :] >= 90)  # 避开左侧天然无重叠死区
    valid = (disp_full > 0) & roi
    cov = float(valid.mean() * 100.0)
    if valid.any():
        err = np.abs(disp_full[valid].astype(np.float32) - gt[valid])
        bad3 = float((err > 3.0).mean() * 100.0)
        mae = float(err.mean())
    else:
        bad3, mae = 100.0, 999.0
    print(f"  {name:<20s} | 覆盖率={cov:5.1f}% | MAE={mae:5.2f}px | Bad>3px={bad3:5.1f}%")


def label_img(img: np.ndarray, text: str) -> np.ndarray:
    out = img.copy()
    cv2.rectangle(out, (0, 0), (W, 28), (0, 0, 0), -1)
    cv2.putText(out, text, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true", help="运行带遮挡与弱纹理基准自检")
    ap.add_argument("--live", action="store_true", help="从 UDP 4660 抓 1 对同帧实拍图")
    ap.add_argument("--a", default="", help="raw_a PNG")
    ap.add_argument("--b", default="", help="raw_b PNG")
    ap.add_argument("--out", default="captures/golden_compare.png", help="对比输出图")
    ap.add_argument("--export-hex", default="", help="导出 iverilog bit-exact hex 向量目录")
    args = ap.parse_args()

    gt = None
    if args.selftest or (not args.live and not args.a):
        snaps = sorted(glob.glob("captures/**/raw_a*.png", recursive=True))
        if not args.selftest and snaps:
            pa = snaps[-1]
            pb = pa.replace("raw_a", "raw_b")
            from stereo_algo_lab import rectify_with_result_json
            raw_a, raw_b = cv2.imread(pa), cv2.imread(pb)
            rect_l, rect_r, _ = rectify_with_result_json(raw_a, raw_b)
            print(f"[Golden] 自动使用实拍图: {pa} & {pb}")
        else:
            rect_l, rect_r, gt = make_selftest_pair()
            print("[Golden] 运行带遮挡 + 低纹理墙 + 噪声基准自检 (bg=30px, fg=76px)")
    elif args.live:
        from stereo_algo_lab import grab_live_pair, rectify_with_result_json
        raw_a, raw_b = grab_live_pair()
        os.makedirs("captures/lab_latest", exist_ok=True)
        cv2.imwrite("captures/lab_latest/raw_a.png", raw_a)
        cv2.imwrite("captures/lab_latest/raw_b.png", raw_b)
        rect_l, rect_r, _ = rectify_with_result_json(raw_a, raw_b)
    else:
        from stereo_algo_lab import rectify_with_result_json
        raw_a, raw_b = cv2.imread(args.a), cv2.imread(args.b)
        rect_l, rect_r, _ = rectify_with_result_json(raw_a, raw_b)

    t0 = time.perf_counter()
    d_v1 = run_fpga_v1_old(rect_l, rect_r)
    t1 = time.perf_counter()
    d_v2_full, d_v2_h = run_stereo_core_v2(rect_l, rect_r)
    t2 = time.perf_counter()
    # 对比: Mac Python SGBM-HH+LRC 上限参考
    from stereo_algo_lab import run_sgbm_hh_lrc
    d_mac, v_mac = run_sgbm_hh_lrc(rect_l, rect_r, min_d=0, num_d=128, bs=3, uniq=5)

    v1_pct = float((d_v1 > 0).mean() * 100.0)
    v2_pct = float((d_v2_full > 0).mean() * 100.0)
    print(f"[Golden] 旧 FPGA v1 (3x3 Census, 无 LRC) : 有效率={v1_pct:5.1f}% ({t1-t0:.2f}s)")
    print(f"[Golden] 新 FPGA v2 (AD-Census+LRC)     : 有效率={v2_pct:5.1f}% ({t2-t1:.2f}s)")
    print(f"[Golden] Mac SGBM-HH+LRC (参考上限)      : 有效率={v_mac:5.1f}%")

    if gt is not None:
        print("[Golden] 与真值对比 (x >= 90 无死区区域):")
        eval_vs_gt("Old FPGA v1", d_v1 * 2, gt)
        eval_vs_gt("New FPGA v2 (LRC)", d_v2_full * 2, gt)
        eval_vs_gt("Mac SGBM-HH+LRC", d_mac, gt)

    if args.export_hex:
        export_hex_vectors(args.export_hex, rect_l, rect_r, d_v2_h)

    row = np.hstack([
        label_img(rect_l, "Rect L"),
        label_img(colorize_adapt32(d_v1), f"Old v1 (no LRC) {v1_pct:.1f}%"),
        label_img(colorize_adapt32(d_v2_full), f"New v2 (AD-Cen+LRC) {v2_pct:.1f}%"),
        label_img(colorize_adapt32(d_mac, 128), f"Mac SGBM-HH+LRC {v_mac:.1f}%"),
    ])
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    cv2.imwrite(args.out, row)
    print(f"[Golden] 并排对比图已保存: {args.out}")


if __name__ == "__main__":
    main()
