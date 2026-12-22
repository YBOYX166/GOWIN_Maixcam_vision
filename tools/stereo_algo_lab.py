#!/usr/bin/env python3
"""
stereo_algo_lab.py —— 纯上位机双目算法独立验证脚本（先跑通算法，再调 FPGA）

功能：
  1. 读取一对真实 raw_a / raw_b（来自 captures/ 目录，或直接从网口抓 1 对同帧画面）
  2. 套用 calibration/result.json 校正（并对比未校正 / 仅刚体校正）
  3. 用特征点实测校正后真实的 (dx, dy) 分布：
       - 一眼判断左右目是否反了（dx 正负）
       - 一眼判断极线是否真对齐（dy RMS）
       - 自动确定覆盖当前场景的 [minDisparity, numDisparities]（不再盲猜 0..128）
  4. 并排对比 4 种算法并保存为 lab_report.png：
       - StereoSGBM-3WAY (标准)
       - StereoSGBM-HH + LRC (精细彩色)
       - Python 3x3 Census + 4-path SGM 原型 (FPGA 目标同构算法)

用法：
  # 方式 A：直接从网口实时抓 1 对同帧图像并跑完整诊断
  python3 tools/stereo_algo_lab.py --live

  # 方式 B：用已保存的 PNG 文件跑诊断
  python3 tools/stereo_algo_lab.py --a captures/snap_xxx/raw_a.png --b captures/snap_xxx/raw_b.png
"""
import argparse
import glob
import json
import math
import os
import socket
import struct
import sys
import time

import cv2
import numpy as np

W, H = 400, 480
UDP_PORT = 4660
RESULT_PATH = "calibration/result.json"


def rgb565_to_bgr(u16: np.ndarray) -> np.ndarray:
    r = ((u16 >> 11) & 0x1F).astype(np.uint8)
    g = ((u16 >> 5) & 0x3F).astype(np.uint8)
    b = (u16 & 0x1F).astype(np.uint8)
    r = (r << 3) | (r >> 2)
    g = (g << 2) | (g >> 4)
    b = (b << 3) | (b >> 2)
    return np.stack([b, g, r], axis=-1)


def grab_live_pair(port: int = UDP_PORT, timeout_s: float = 15.0):
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 * 1024 * 1024)
    sock.bind(("0.0.0.0", port))
    sock.settimeout(0.2)

    raw_u16 = {3: np.zeros((H, W), dtype=np.uint16), 4: np.zeros((H, W), dtype=np.uint16)}
    masks = {3: np.zeros(H, dtype=bool), 4: np.zeros(H, dtype=bool)}
    cur_fid = -1
    t0 = time.time()
    print(f"[Lab] 正在监听 UDP :{port} 等待同一 fid 的完整 Raw A + Raw B...")
    try:
        while time.time() - t0 < timeout_s:
            try:
                data, _ = sock.recvfrom(2048)
            except socket.timeout:
                continue
            if len(data) != 816 or data[:4] != b"MAXI":
                continue
            fid, sid, _flg, row_y, w, _st = struct.unpack("!HBBHHI", data[4:16])
            if sid not in (3, 4) or row_y >= H or w != W:
                continue
            if fid != cur_fid:
                if masks[3].sum() >= 420 and masks[4].sum() >= 420:
                    print(f"[Lab] 抓到同帧 fid={cur_fid}: RawA={masks[3].sum()}行 RawB={masks[4].sum()}行")
                    return rgb565_to_bgr(raw_u16[3]), rgb565_to_bgr(raw_u16[4])
                cur_fid = fid
                masks[3][:] = False
                masks[4][:] = False
            raw_u16[sid][row_y, :] = np.frombuffer(data[16:816], dtype="<u2")
            masks[sid][row_y] = True
            if masks[3].sum() >= 420 and masks[4].sum() >= 420:
                print(f"[Lab] 抓到同帧 fid={cur_fid}: RawA={masks[3].sum()}行 RawB={masks[4].sum()}行")
                return rgb565_to_bgr(raw_u16[3]), rgb565_to_bgr(raw_u16[4])
    finally:
        sock.close()
    raise TimeoutError(f"{timeout_s}s 内未收到完整同帧 Raw A+B")


def rectify_with_result_json(raw_a: np.ndarray, raw_b: np.ndarray, path: str = RESULT_PATH):
    with open(path, "r") as f:
        d = json.load(f)
    K1 = np.array(d["K_A"], dtype=np.float64)
    D1 = np.array(d["D_A"], dtype=np.float64)
    K2 = np.array(d["K_B"], dtype=np.float64)
    D2 = np.array(d["D_B"], dtype=np.float64)
    R = np.array(d["R"], dtype=np.float64)
    T = np.array(d["T_mm"], dtype=np.float64).reshape(3, 1)
    swap = bool(d.get("swap_lr", float(T[0, 0]) > 0.0))
    if swap:
        R_i, T_i = R.T, -R.T @ T
        R1, R2, P1, P2, _, _, _ = cv2.stereoRectify(K2, D2, K1, D1, (W, H), R_i, T_i, alpha=0)
        m1x, m1y = cv2.initUndistortRectifyMap(K2, D2, R1, P1, (W, H), cv2.CV_32FC1)
        m2x, m2y = cv2.initUndistortRectifyMap(K1, D1, R2, P2, (W, H), cv2.CV_32FC1)
        return cv2.remap(raw_b, m1x, m1y, cv2.INTER_LINEAR), cv2.remap(raw_a, m2x, m2y, cv2.INTER_LINEAR), d
    R1, R2, P1, P2, _, _, _ = cv2.stereoRectify(K1, D1, K2, D2, (W, H), R, T, alpha=0)
    m1x, m1y = cv2.initUndistortRectifyMap(K1, D1, R1, P1, (W, H), cv2.CV_32FC1)
    m2x, m2y = cv2.initUndistortRectifyMap(K2, D2, R2, P2, (W, H), cv2.CV_32FC1)
    return cv2.remap(raw_a, m1x, m1y, cv2.INTER_LINEAR), cv2.remap(raw_b, m2x, m2y, cv2.INTER_LINEAR), d


def measure_epipolar_and_disparity(img_l: np.ndarray, img_r: np.ndarray):
    gl = cv2.cvtColor(img_l, cv2.COLOR_BGR2GRAY)
    gr = cv2.cvtColor(img_r, cv2.COLOR_BGR2GRAY)
    if hasattr(cv2, "SIFT_create"):
        det, norm = cv2.SIFT_create(nfeatures=1200), cv2.NORM_L2
    else:
        det, norm = cv2.ORB_create(nfeatures=1500), cv2.NORM_HAMMING
    kpl, desl = det.detectAndCompute(gl, None)
    kpr, desr = det.detectAndCompute(gr, None)
    if desl is None or desr is None or len(kpl) < 10 or len(kpr) < 10:
        return None
    bf = cv2.BFMatcher(norm)
    matches = [p[0] for p in bf.knnMatch(desl, desr, k=2) if len(p) == 2 and p[0].distance < 0.75 * p[1].distance]
    if len(matches) < 10:
        return None
    pl = np.float32([kpl[m.queryIdx].pt for m in matches])
    pr = np.float32([kpr[m.trainIdx].pt for m in matches])
    # 先用大范围找内点（只过滤明显错误的 >80px 垂直跳变）
    dy = pr[:, 1] - pl[:, 1]
    dx = pl[:, 0] - pr[:, 0]
    med_dy = float(np.median(dy))
    keep = np.abs(dy - med_dy) < 25.0
    if keep.sum() >= 8:
        pl, pr = pl[keep], pr[keep]
        dy, dx = pr[:, 1] - pl[:, 1], pl[:, 0] - pr[:, 0]
    return dict(
        count=int(len(pl)),
        dy_med=float(np.median(dy)),
        dy_rms=float(np.sqrt(np.mean(dy ** 2))),
        dy_p90=float(np.percentile(np.abs(dy), 90)),
        dx_min=float(np.percentile(dx, 5)),
        dx_med=float(np.median(dx)),
        dx_max=float(np.percentile(dx, 95)),
    )


def colorize(disp: np.ndarray, d_min: float, d_max: float, auto_stretch: bool = True) -> np.ndarray:
    valid = disp > d_min + 0.5
    if auto_stretch and valid.sum() >= 64:
        lo = float(np.percentile(disp[valid], 2))
        hi = float(np.percentile(disp[valid], 98))
        span = max(8.0, hi - lo)
        u8 = np.clip((disp - lo) * (255.0 / span), 0, 255).astype(np.uint8)
    else:
        span = max(1.0, d_max - d_min)
        u8 = np.clip((disp - d_min) * (255.0 / span), 0, 255).astype(np.uint8)
    vis = cv2.applyColorMap(u8, cv2.COLORMAP_TURBO)
    vis[~valid] = (0, 0, 0)
    return vis


def refine_disparity_guided(
    disp: np.ndarray,
    guide_bgr: np.ndarray,
    valid: np.ndarray,
    min_d: float = 0.0,
    radius: int = 4,
    sigma_space: float = 3.0,
    sigma_color: float = 16.0,
    fill_thresh: float = 0.35,
) -> np.ndarray:
    """彩色引导归一化联合双边滤波 + 同色小空洞保边补全"""
    h, w = disp.shape
    g = guide_bgr.astype(np.float32)
    gp = np.pad(g, ((radius, radius), (radius, radius), (0, 0)), mode="edge")
    dp = np.pad(np.where(valid, disp, 0.0).astype(np.float32), radius, mode="constant", constant_values=0.0)
    vp = np.pad(valid.astype(np.float32), radius, mode="constant", constant_values=0.0)

    inv_2sc2 = 1.0 / (2.0 * sigma_color * sigma_color)
    inv_2ss2 = 1.0 / (2.0 * sigma_space * sigma_space)
    num = np.zeros((h, w), dtype=np.float32)
    den = np.zeros((h, w), dtype=np.float32)
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            ws = math.exp(-(dy * dy + dx * dx) * inv_2ss2)
            diff = gp[radius + dy:radius + dy + h, radius + dx:radius + dx + w] - g
            dc2 = diff[:, :, 0] * diff[:, :, 0] + diff[:, :, 1] * diff[:, :, 1] + diff[:, :, 2] * diff[:, :, 2]
            wt = ws * np.exp(-dc2 * inv_2sc2) * vp[radius + dy:radius + dy + h, radius + dx:radius + dx + w]
            num += wt * dp[radius + dy:radius + dy + h, radius + dx:radius + dx + w]
            den += wt

    out = np.full((h, w), float(min_d), dtype=np.float32)
    keep_valid = valid & (den > 1e-5)
    fill_hole = (~valid) & (den >= fill_thresh)
    ok = keep_valid | fill_hole
    out[ok] = num[ok] / den[ok]
    return out


def run_sgbm_hh_lrc(img_l, img_r, min_d: int, num_d: int, bs: int = 3, uniq: int = 5):
    cn = 3
    sl = cv2.StereoSGBM_create(
        minDisparity=min_d, numDisparities=num_d, blockSize=bs,
        P1=8 * cn * bs * bs, P2=32 * cn * bs * bs,
        disp12MaxDiff=2, preFilterCap=63,
        uniquenessRatio=uniq, speckleWindowSize=40, speckleRange=2,
        mode=cv2.STEREO_SGBM_MODE_HH,
    )
    sr = cv2.StereoSGBM_create(
        minDisparity=-(min_d + num_d), numDisparities=num_d, blockSize=bs,
        P1=8 * cn * bs * bs, P2=32 * cn * bs * bs,
        disp12MaxDiff=2, preFilterCap=63,
        uniquenessRatio=uniq, speckleWindowSize=40, speckleRange=2,
        mode=cv2.STEREO_SGBM_MODE_HH,
    )
    dl = sl.compute(img_l, img_r).astype(np.float32) / 16.0
    dr = sr.compute(img_r, img_l).astype(np.float32) / 16.0
    xs = np.arange(W, dtype=np.int32)[None, :]
    ys = np.arange(H, dtype=np.int32)[:, None]
    xr = np.clip(np.round(xs - dl).astype(np.int32), 0, W - 1)
    ok = (dl > min_d + 0.5) & (np.abs(dl - (-dr[ys, xr])) <= 2.5)
    out = np.where(ok, dl, min_d).astype(np.float32)
    return out, float(ok.mean() * 100.0)


def run_census_3x3(img_l, img_r, min_d: int, num_d: int, uniq: int = 6):
    gl = cv2.cvtColor(img_l, cv2.COLOR_BGR2GRAY)
    gr = cv2.cvtColor(img_r, cv2.COLOR_BGR2GRAY)
    offsets = [
        (-2, -2), (-2, 0), (-2, 2), (-1, -1), (-1, 0), (-1, 1),
        (0, -2), (0, -1), (0, 1), (0, 2),
        (1, -1), (1, 0), (1, 1), (2, -2), (2, 0), (2, 2),
    ]

    def cen16(g):
        gp = np.pad(g, 2, mode="edge")
        c = g.astype(np.int16)
        b = np.zeros(g.shape, dtype=np.uint16)
        for i, (dy, dx) in enumerate(offsets):
            b |= ((gp[2 + dy:2 + dy + H, 2 + dx:2 + dx + W].astype(np.int16) < c).astype(np.uint16) << i)
        return b

    cl, cr = cen16(gl), cen16(gr)
    lut = np.array([bin(i).count("1") for i in range(65536)], dtype=np.uint8)
    best_c = np.full((H, W), 1e9, dtype=np.float32)
    sec_c = np.full((H, W), 1e9, dtype=np.float32)
    best_d = np.full((H, W), min_d, dtype=np.float32)
    for d in range(min_d, min_d + num_d):
        if d >= 0:
            xv = np.zeros_like(cl)
            if d < W:
                xv[:, d:] = cl[:, d:] ^ cr[:, :W - d]
        else:
            s = -d
            xv = np.zeros_like(cl)
            if s < W:
                xv[:, :W - s] = cl[:, :W - s] ^ cr[:, s:]
        agg = cv2.boxFilter(lut[xv].astype(np.float32), -1, (3, 3), normalize=False)
        if d > 0:
            agg[:, :min(d, W)] = 1e6
        elif d < 0:
            agg[:, max(0, W + d):] = 1e6
        better = agg < best_c
        sec_c = np.where(better, best_c, np.minimum(sec_c, agg))
        best_c = np.where(better, agg, best_c)
        best_d = np.where(better, float(d), best_d)
    ok = (sec_c >= best_c + max(4.0, best_c * (uniq / 100.0))) & (best_c < 56.0)
    out = np.where(ok, best_d, float(min_d)).astype(np.float32)
    out = cv2.medianBlur(out, 3)
    return out, float(ok.mean() * 100.0)


def label(img, text):
    out = img.copy()
    cv2.rectangle(out, (0, 0), (W, 28), (0, 0, 0), -1)
    cv2.putText(out, text, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--live", action="store_true", help="从 UDP 4660 抓 1 对同帧 Raw A+B")
    ap.add_argument("--a", default="", help="raw_a PNG 路径")
    ap.add_argument("--b", default="", help="raw_b PNG 路径")
    ap.add_argument("--out", default="captures/lab_report.png", help="输出对比图路径")
    args = ap.parse_args()

    if args.live:
        raw_a, raw_b = grab_live_pair()
        os.makedirs("captures/lab_latest", exist_ok=True)
        cv2.imwrite("captures/lab_latest/raw_a.png", raw_a)
        cv2.imwrite("captures/lab_latest/raw_b.png", raw_b)
        print("[Lab] 已保存原始图到 captures/lab_latest/raw_a.png & raw_b.png")
    elif args.a and args.b:
        raw_a, raw_b = cv2.imread(args.a), cv2.imread(args.b)
    else:
        snaps = sorted(glob.glob("captures/**/raw_a*.png", recursive=True))
        if not snaps:
            print("[Lab] 未找到历史截图，请加 --live 从网口抓取，或指定 --a / --b")
            sys.exit(1)
        pa = snaps[-1]
        pb = pa.replace("raw_a", "raw_b")
        raw_a, raw_b = cv2.imread(pa), cv2.imread(pb)
        print(f"[Lab] 自动使用最新截图: {pa} & {pb}")

    rect_l, rect_r, _d = rectify_with_result_json(raw_a, raw_b)
    stats = measure_epipolar_and_disparity(rect_l, rect_r)
    if stats is None:
        print("[Lab] 警告：特征点太少，无法实测极线误差与视差范围！默认测试 d=[0, 224]")
        min_d, num_d = 0, 224
    else:
        print(f"[Lab] 实测特征匹配 {stats['count']} 对：")
        print(f"      极线垂直误差 dy: median={stats['dy_med']:+.2f}px, RMS={stats['dy_rms']:.2f}px, P90={stats['dy_p90']:.2f}px")
        print(f"      真实视差 dx    : P5={stats['dx_min']:+.1f}px, median={stats['dx_med']:+.1f}px, P95={stats['dx_max']:+.1f}px")
        lo = int(np.floor((stats["dx_min"] - 24) / 16.0)) * 16
        hi = int(np.ceil((stats["dx_max"] + 32) / 16.0)) * 16
        min_d = lo
        num_d = max(64, min(256, hi - lo))
        print(f"[Lab] 自动设定搜索范围: minDisparity={min_d}, numDisparities={num_d} (覆盖 [{min_d}, {min_d+num_d}])")

    # 画绿极线
    ep_l, ep_r = rect_l.copy(), rect_r.copy()
    for y in (96, 192, 288, 384):
        cv2.line(ep_l, (0, y), (W - 1, y), (0, 255, 0), 1)
        cv2.line(ep_r, (0, y), (W - 1, y), (0, 255, 0), 1)

    d_hh, v_hh = run_sgbm_hh_lrc(rect_l, rect_r, min_d, num_d, bs=3, uniq=5)
    valid_hh = d_hh > min_d + 0.5
    d_gd = refine_disparity_guided(d_hh, rect_l, valid_hh, min_d=float(min_d), radius=4, sigma_space=3.0, sigma_color=16.0, fill_thresh=0.35)
    v_gd = float((d_gd > min_d + 0.5).mean() * 100.0)
    d_cn, v_cn = run_census_3x3(rect_l, rect_r, min_d, num_d, uniq=6)

    print(f"[Lab] SGBM-HH+LRC        : 有效率={v_hh:.1f}%")
    print(f"[Lab] SGBM-HH+LRC+Guided : 有效率={v_gd:.1f}% (保边去噪+小孔补全)")
    print(f"[Lab] Census-3x3         : 有效率={v_cn:.1f}%")

    row = np.hstack([
        label(ep_l, f"Rect L (dy_rms={stats['dy_rms']:.1f}px)" if stats else "Rect L"),
        label(ep_r, f"Rect R (dx_med={stats['dx_med']:+.0f}px)" if stats else "Rect R"),
        label(colorize(d_hh, min_d, min_d + num_d), f"SGBM-HH+LRC {v_hh:.1f}%"),
        label(colorize(d_gd, min_d, min_d + num_d), f"Guided+Fill {v_gd:.1f}%"),
        label(colorize(d_cn, min_d, min_d + num_d), f"Census-3x3 {v_cn:.1f}%"),
    ])
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    cv2.imwrite(args.out, row)
    print(f"[Lab] 对比诊断图已生成: {args.out}")


if __name__ == "__main__":
    main()
