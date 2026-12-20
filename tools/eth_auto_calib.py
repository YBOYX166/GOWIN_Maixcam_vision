#!/usr/bin/env python3
"""
FPGA 千兆网口上位机全自动双目标定工具（替代 FPGA 片上标定）
支持两种模式，直接吃 FPGA 经 UDP 发来的 Raw A (sid=3) / Raw B (sid=4) 实时画面：

1) 默认模式 — 无棋盘格全自动极线标定（零道具，对着有纹理的场景即可）:
   python3 tools/eth_auto_calib.py
   - 自动采集多帧 SIFT/ORB 特征点 + RANSAC 基础矩阵，求解:
     (a) OpenCV 完整极线单应校正矩阵 H1/H2
     (b) 与 FPGA rectify_eng 同构的 2D 刚体参数 (dy_px, droll_rad, dy_q12, droll_q12)
     (c) 自动判断左右目是否接反 (swap_lr)
   - 保存到 calibration/eth_auto_calib.json，并实时预览校正后绿线对齐 + OpenCV SGBM 深度图

2) 棋盘格全自动内外参标定（默认 10x7、25mm，与仓库 calibration/result.json 一致）:
   python3 tools/eth_auto_calib.py --chessboard
   python3 tools/eth_auto_calib.py --chessboard --cols 10 --rows 7 --square-mm 25 --pairs 15
   - 拿着棋盘格在双目前缓慢移动/倾斜，姿态变化足够时自动抓拍（无需按快门）
   - 抓满自动解算 K_A, D_A, K_B, D_B, R, T_mm, baseline_mm, stereoRectify，同时写入
     calibration/result.json 与 calibration/eth_auto_calib.json 并立即切到实时深度预览

也支持离线对已录制目录标定：
   python3 tools/eth_auto_calib.py --replay captures/run_YYYYMMDD_HHMMSS [--chessboard]

快捷键:
  Space / c : 立即用当前已累积数据解算并保存
  r         : 清空重来
  q         : 退出
"""
import argparse
import glob
import json
import math
import os
import socket
import struct
import time
import numpy as np

try:
    import cv2
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False

W, H = 400, 480
PORT = 4660


def rgb565_to_bgr(u16: np.ndarray) -> np.ndarray:
    r = ((u16 >> 11) & 0x1F).astype(np.uint8)
    g = ((u16 >> 5) & 0x3F).astype(np.uint8)
    b = (u16 & 0x1F).astype(np.uint8)
    r = (r << 3) | (r >> 2)
    g = (g << 2) | (g >> 4)
    b = (b << 3) | (b >> 2)
    return np.stack([b, g, r], axis=-1)


def create_feature_detector():
    if hasattr(cv2, "SIFT_create"):
        return "SIFT", cv2.SIFT_create(nfeatures=800), cv2.NORM_L2
    return "ORB", cv2.ORB_create(nfeatures=1000), cv2.NORM_HAMMING


def match_pair_ransac(ga: np.ndarray, gb: np.ndarray, det, norm_type):
    kpa, desa = det.detectAndCompute(ga, None)
    kpb, desb = det.detectAndCompute(gb, None)
    if desa is None or desb is None or len(kpa) < 12 or len(kpb) < 12:
        return None, None
    bf = cv2.BFMatcher(norm_type)
    knn = bf.knnMatch(desa, desb, k=2)
    good = []
    for pair in knn:
        if len(pair) == 2 and pair[0].distance < 0.72 * pair[1].distance:
            good.append(pair[0])
    if len(good) < 12:
        return None, None
    pts_a = np.float32([kpa[m.queryIdx].pt for m in good])
    pts_b = np.float32([kpb[m.trainIdx].pt for m in good])
    # 粗筛明显离谱的跳点
    dy = np.abs(pts_b[:, 1] - pts_a[:, 1])
    dx = np.abs(pts_a[:, 0] - pts_b[:, 0])
    keep = (dy < 60.0) & (dx < 180.0)
    pts_a, pts_b = pts_a[keep], pts_b[keep]
    if len(pts_a) < 12:
        return None, None
    F, mask = cv2.findFundamentalMat(pts_a, pts_b, cv2.FM_RANSAC, 1.5, 0.995)
    if F is None or mask is None:
        return None, None
    inl = mask.ravel().astype(bool)
    if inl.sum() < 10:
        return None, None
    return pts_a[inl], pts_b[inl]


def solve_uncalibrated(pts_a: np.ndarray, pts_b: np.ndarray):
    """用多帧累积的内点一次性解算 F、H1/H2、2D 刚体参数和左右顺序"""
    F, mask = cv2.findFundamentalMat(pts_a, pts_b, cv2.FM_RANSAC, 1.2, 0.999)
    if F is None or mask is None:
        return None
    inl = mask.ravel().astype(bool)
    pa, pb = pts_a[inl], pts_b[inl]
    if len(pa) < 20:
        return None

    # 判断左右目顺序：若 A=左、B=右，正常近处物体 xA > xB (dx = xA - xB > 0)
    dx_all = pa[:, 0] - pb[:, 0]
    dx_med = float(np.median(dx_all))
    swap_lr = bool(dx_med < -2.0)

    # 拟合 FPGA 同构 2D 刚体校正: y_B - y_A ≈ dy + droll * (x_A - 200)
    dy_raw = pb[:, 1] - pa[:, 1]
    xc = pa[:, 0] - (W / 2.0)
    A_mat = np.stack([np.ones_like(xc), xc], axis=1)
    coef, _, _, _ = np.linalg.lstsq(A_mat, dy_raw, rcond=None)
    dy_px = float(coef[0])
    droll_rad = float(coef[1])
    dy_rigid_res = dy_raw - (dy_px + droll_rad * xc)

    # OpenCV 无标定极线单应校正 H1, H2
    ok, H1, H2 = cv2.stereoRectifyUncalibrated(pa, pb, F, (W, H), threshold=2.0)
    if not ok:
        H1 = np.eye(3, dtype=np.float64)
        H2 = np.eye(3, dtype=np.float64)

    pa_r = cv2.perspectiveTransform(pa.reshape(-1, 1, 2), H1).reshape(-1, 2)
    pb_r = cv2.perspectiveTransform(pb.reshape(-1, 1, 2), H2).reshape(-1, 2)
    dy_hom_res = pb_r[:, 1] - pa_r[:, 1]

    return dict(
        mode="uncalibrated_auto",
        image_size=[W, H],
        inliers=int(len(pa)),
        swap_lr=swap_lr,
        dx_median_px=round(dx_med, 2),
        dx_p10_px=round(float(np.percentile(dx_all, 10)), 2),
        dx_p90_px=round(float(np.percentile(dx_all, 90)), 2),
        rms_dy_before_px=round(float(np.sqrt(np.mean(dy_raw ** 2))), 3),
        rms_dy_rigid_after_px=round(float(np.sqrt(np.mean(dy_rigid_res ** 2))), 3),
        rms_dy_homography_after_px=round(float(np.sqrt(np.mean(dy_hom_res ** 2))), 3),
        fpga_rigid=dict(
            dy_px=round(dy_px, 3),
            droll_deg=round(math.degrees(droll_rad), 3),
            droll_rad=round(droll_rad, 6),
            dy_q12=int(round(dy_px * 4096.0)),
            droll_q12=int(round(droll_rad * 4096.0)),
        ),
        H_A=H1.tolist(),
        H_B=H2.tolist(),
    )


def solve_chessboard(obj_pts, img_pts_a, img_pts_b, cols, rows, square_mm):
    flags_single = 0
    rms_a, K_a, D_a, _, _ = cv2.calibrateCamera(obj_pts, img_pts_a, (W, H), None, None, flags=flags_single)
    rms_b, K_b, D_b, _, _ = cv2.calibrateCamera(obj_pts, img_pts_b, (W, H), None, None, flags=flags_single)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-6)
    rms_s, K_a, D_a, K_b, D_b, R, T, E, F = cv2.stereoCalibrate(
        obj_pts, img_pts_a, img_pts_b, K_a, D_a, K_b, D_b, (W, H),
        criteria=crit, flags=cv2.CALIB_FIX_INTRINSIC
    )
    R1, R2, P1, P2, Q, _, _ = cv2.stereoRectify(K_a, D_a, K_b, D_b, (W, H), R, T, alpha=0)
    baseline_mm = float(np.linalg.norm(T))
    # 旋转角
    tr = float(np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0))
    rot_deg = math.degrees(math.acos(tr))
    # 若 T_x > 0，在 OpenCV 约定下 B 在 A 左侧（swap_lr=True）
    swap_lr = bool(T[0, 0] > 0.0)

    # 同时拟合一份 FPGA 刚体近似参数（用标定角点算 dy/droll）
    pa = np.concatenate([p.reshape(-1, 2) for p in img_pts_a], axis=0)
    pb = np.concatenate([p.reshape(-1, 2) for p in img_pts_b], axis=0)
    dy_raw = pb[:, 1] - pa[:, 1]
    xc = pa[:, 0] - (W / 2.0)
    coef, _, _, _ = np.linalg.lstsq(np.stack([np.ones_like(xc), xc], axis=1), dy_raw, rcond=None)
    dy_px, droll_rad = float(coef[0]), float(coef[1])

    result_json = dict(
        pairs=len(obj_pts),
        board=dict(cols=cols, rows=rows, square_mm=float(square_mm)),
        K_A=K_a.tolist(),
        D_A=D_a.ravel().tolist(),
        rms_A=float(rms_a),
        K_B=K_b.tolist(),
        D_B=D_b.ravel().tolist(),
        rms_B=float(rms_b),
        stereo_rms=float(rms_s),
        R=R.tolist(),
        T_mm=T.ravel().tolist(),
        baseline_mm=baseline_mm,
        rot_deg=rot_deg,
        swap_lr=swap_lr,
    )
    auto_json = dict(
        mode="chessboard_auto",
        image_size=[W, H],
        pairs=len(obj_pts),
        rms_A=round(float(rms_a), 4),
        rms_B=round(float(rms_b), 4),
        stereo_rms=round(float(rms_s), 4),
        baseline_mm=round(baseline_mm, 3),
        rot_deg=round(rot_deg, 3),
        swap_lr=swap_lr,
        fpga_rigid=dict(
            dy_px=round(dy_px, 3),
            droll_deg=round(math.degrees(droll_rad), 3),
            droll_rad=round(droll_rad, 6),
            dy_q12=int(round(dy_px * 4096.0)),
            droll_q12=int(round(droll_rad * 4096.0)),
        ),
        K_A=K_a.tolist(), D_A=D_a.ravel().tolist(),
        K_B=K_b.tolist(), D_B=D_b.ravel().tolist(),
        R=R.tolist(), T_mm=T.ravel().tolist(),
        R1=R1.tolist(), R2=R2.tolist(), P1=P1.tolist(), P2=P2.tolist(), Q=Q.tolist(),
    )
    return result_json, auto_json


def build_rectify_fn(calib_dict: dict):
    """根据 eth_auto_calib.json 构造实时 (raw_a, raw_b) -> (rect_l, rect_r) 函数"""
    swap_lr = bool(calib_dict.get("swap_lr", False))
    if calib_dict.get("mode") == "chessboard_auto" and "K_A" in calib_dict:
        K1 = np.array(calib_dict["K_A"], dtype=np.float64)
        D1 = np.array(calib_dict["D_A"], dtype=np.float64)
        K2 = np.array(calib_dict["K_B"], dtype=np.float64)
        D2 = np.array(calib_dict["D_B"], dtype=np.float64)
        R = np.array(calib_dict["R"], dtype=np.float64)
        T = np.array(calib_dict["T_mm"], dtype=np.float64).reshape(3, 1)
        if swap_lr:
            # 交换使输出左图在左、右图在右
            R_inv = R.T
            T_inv = -R.T @ T
            R1, R2, P1, P2, _, _, _ = cv2.stereoRectify(K2, D2, K1, D1, (W, H), R_inv, T_inv, alpha=0)
            m1x, m1y = cv2.initUndistortRectifyMap(K2, D2, R1, P1, (W, H), cv2.CV_32FC1)
            m2x, m2y = cv2.initUndistortRectifyMap(K1, D1, R2, P2, (W, H), cv2.CV_32FC1)
            return lambda a, b: (cv2.remap(b, m1x, m1y, cv2.INTER_LINEAR),
                                 cv2.remap(a, m2x, m2y, cv2.INTER_LINEAR))
        else:
            R1, R2, P1, P2, _, _, _ = cv2.stereoRectify(K1, D1, K2, D2, (W, H), R, T, alpha=0)
            m1x, m1y = cv2.initUndistortRectifyMap(K1, D1, R1, P1, (W, H), cv2.CV_32FC1)
            m2x, m2y = cv2.initUndistortRectifyMap(K2, D2, R2, P2, (W, H), cv2.CV_32FC1)
            return lambda a, b: (cv2.remap(a, m1x, m1y, cv2.INTER_LINEAR),
                                 cv2.remap(b, m2x, m2y, cv2.INTER_LINEAR))
    else:
        H1 = np.array(calib_dict["H_A"], dtype=np.float64)
        H2 = np.array(calib_dict["H_B"], dtype=np.float64)
        if swap_lr:
            return lambda a, b: (cv2.warpPerspective(b, H2, (W, H)),
                                 cv2.warpPerspective(a, H1, (W, H)))
        else:
            return lambda a, b: (cv2.warpPerspective(a, H1, (W, H)),
                                 cv2.warpPerspective(b, H2, (W, H)))


def run_sgbm_preview(rect_l: np.ndarray, rect_r: np.ndarray):
    gl = cv2.cvtColor(rect_l, cv2.COLOR_BGR2GRAY)
    gr = cv2.cvtColor(rect_r, cv2.COLOR_BGR2GRAY)
    sgbm = cv2.StereoSGBM_create(
        minDisparity=0, numDisparities=64, blockSize=5,
        P1=8 * 25, P2=32 * 25, disp12MaxDiff=2,
        uniquenessRatio=10, speckleWindowSize=50, speckleRange=2,
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
    )
    disp = sgbm.compute(gl, gr).astype(np.float32) / 16.0
    roi = disp[20:H - 20, 64:W - 16]
    val_pct = float((roi > 1.0).mean() * 100.0)
    vis = np.clip(disp * (255.0 / 63.0), 0, 255).astype(np.uint8)
    col = cv2.applyColorMap(vis, cv2.COLORMAP_TURBO)
    col[disp <= 0.5] = (0, 0, 0)
    return col, val_pct


def draw_lines(img: np.ndarray) -> np.ndarray:
    out = img.copy()
    for y in (96, 192, 288, 384):
        cv2.line(out, (0, y), (W - 1, y), (0, 255, 0), 1)
    return out


class FrameSource:
    """统一封装 UDP 实时流与离线录制回放"""
    def __init__(self, port: int, replay_dir: str):
        self.replay_dir = replay_dir
        self.idx = 0
        if replay_dir:
            self.files_a = sorted(glob.glob(os.path.join(replay_dir, "raw_a_*.png")))
            if not self.files_a:
                raise RuntimeError(f"在 {replay_dir} 找不到 raw_a_*.png")
            self.sock = None
        else:
            self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 * 1024 * 1024)
            self.sock.bind(("0.0.0.0", port))
            self.sock.settimeout(0.03)
            self.buf_a = np.zeros((H, W), dtype=np.uint16)
            self.buf_b = np.zeros((H, W), dtype=np.uint16)
            self.mask_a = np.zeros(H, dtype=bool)
            self.mask_b = np.zeros(H, dtype=bool)
            self.last_fid = -1
            self.delivered_fid = -1

    def next_pair(self):
        if self.replay_dir:
            pa = self.files_a[self.idx % len(self.files_a)]
            pb = pa.replace("raw_a_", "raw_b_")
            self.idx += 1
            return self.idx, cv2.imread(pa), cv2.imread(pb)

        t0 = time.time()
        while time.time() - t0 < 0.05:
            try:
                data, _ = self.sock.recvfrom(2048)
            except socket.timeout:
                break
            if len(data) == 816 and data[:4] == b"MAXI":
                fid, sid, _, row_y, w, _ = struct.unpack("!HBBHHI", data[4:16])
                if row_y < H and w == W:
                    if fid != self.last_fid and sid == 3 and row_y == 0:
                        self.last_fid = fid
                        self.mask_a[:] = False
                        self.mask_b[:] = False
                    if sid == 3:
                        self.buf_a[row_y, :] = np.frombuffer(data[16:816], dtype="<u2")
                        self.mask_a[row_y] = True
                    elif sid == 4:
                        self.buf_b[row_y, :] = np.frombuffer(data[16:816], dtype="<u2")
                        self.mask_b[row_y] = True

        if self.mask_a.sum() >= 450 and self.mask_b.sum() >= 450 and self.last_fid != self.delivered_fid:
            self.delivered_fid = self.last_fid
            return self.last_fid, rgb565_to_bgr(self.buf_a), rgb565_to_bgr(self.buf_b)
        return None, None, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=PORT)
    ap.add_argument("--replay", default="", help="离线录制目录")
    ap.add_argument("--chessboard", action="store_true", help="启用棋盘格全自动内外参标定模式")
    ap.add_argument("--cols", type=int, default=10, help="棋盘格内角点列数 (默认 10)")
    ap.add_argument("--rows", type=int, default=7, help="棋盘格内角点行数 (默认 7)")
    ap.add_argument("--square-mm", type=float, default=25.0, help="棋盘格边长 mm (默认 25.0)")
    ap.add_argument("--pairs", type=int, default=15, help="棋盘格自动采集张数 (默认 15)")
    ap.add_argument("--target-inliers", type=int, default=200, help="无棋盘格模式目标累计内点数")
    ap.add_argument("--out", default="calibration/eth_auto_calib.json")
    ap.add_argument("--result-out", default="calibration/result.json")
    args = ap.parse_args()

    if not HAS_CV2:
        print("[ERROR] 请先安装依赖: pip3 install opencv-python numpy")
        return

    src = FrameSource(args.port, args.replay)
    det_name, det, norm_type = create_feature_detector()

    if args.chessboard:
        print(f"[棋盘格自动标定] 棋盘 {args.cols}x{args.rows} ({args.square_mm}mm)，目标 {args.pairs} 组")
        print("拿着棋盘格在双目前缓慢移动和倾斜，系统会自动抓拍；按 c 可提前解算，按 r 清空，按 q 退出。")
    else:
        print(f"[无棋盘格自动极线标定 ({det_name})] 对着有纹理的场景保持 2~5 秒，目标累计 {args.target_inliers} 个内点")
        print("凑满自动解算并切到实时深度预览；按 Space/c 可提前解算，按 r 重标，按 q 退出。")

    # 无棋盘格累积池
    pool_a, pool_b = [], []
    # 棋盘格累积池
    objp = np.zeros((args.cols * args.rows, 3), np.float32)
    objp[:, :2] = np.mgrid[0:args.cols, 0:args.rows].T.reshape(-1, 2) * float(args.square_mm)
    cb_obj, cb_a, cb_b = [], [], []
    last_cb_center = None
    last_cb_t = 0.0

    calib_dict = None
    rectify_fn = None
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    while True:
        fid, raw_a, raw_b = src.next_pair()
        if raw_a is not None:
            ga = cv2.cvtColor(raw_a, cv2.COLOR_BGR2GRAY)
            gb = cv2.cvtColor(raw_b, cv2.COLOR_BGR2GRAY)

            if calib_dict is None:
                if not args.chessboard:
                    pa, pb = match_pair_ransac(ga, gb, det, norm_type)
                    a_vis, b_vis = draw_lines(raw_a), draw_lines(raw_b)
                    if pa is not None:
                        pool_a.append(pa)
                        pool_b.append(pb)
                        for p1, p2 in zip(pa[:60], pb[:60]):
                            cv2.circle(a_vis, (int(p1[0]), int(p1[1])), 3, (0, 255, 0), -1)
                            cv2.circle(b_vis, (int(p2[0]), int(p2[1])), 3, (0, 255, 0), -1)
                    total_inl = sum(len(x) for x in pool_a)
                    cv2.putText(a_vis, f"Auto Calib ({det_name}) inliers: {total_inl}/{args.target_inliers}",
                                (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
                    cv2.putText(b_vis, "Space=solve now | r=reset | q=quit",
                                (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
                    cv2.imshow("ETH Auto Calibration", np.hstack([a_vis, b_vis]))

                    if total_inl >= args.target_inliers:
                        all_a = np.concatenate(pool_a, axis=0)
                        all_b = np.concatenate(pool_b, axis=0)
                        res = solve_uncalibrated(all_a, all_b)
                        if res is not None:
                            calib_dict = res
                            rectify_fn = build_rectify_fn(calib_dict)
                            with open(args.out, "w") as f:
                                json.dump(calib_dict, f, indent=2)
                            fp = calib_dict["fpga_rigid"]
                            print("\n========== 自动极线标定完成 ==========")
                            print(f"已保存: {args.out}")
                            print(f"左右顺序 swap_lr = {calib_dict['swap_lr']} (dx_med={calib_dict['dx_median_px']:+.1f}px)")
                            print(f"极线垂直误差 RMS: 校正前 {calib_dict['rms_dy_before_px']}px -> 刚体 {calib_dict['rms_dy_rigid_after_px']}px -> 单应 {calib_dict['rms_dy_homography_after_px']}px")
                            print(f"FPGA 刚体常量: dy={fp['dy_px']:+.2f}px (Q12={fp['dy_q12']}), droll={fp['droll_deg']:+.2f}deg (Q12={fp['droll_q12']})")
                            print("======================================\n")
                else:
                    # 棋盘格自动检测与抓拍
                    pat = (args.cols, args.rows)
                    ok_a, ca = cv2.findChessboardCornersSB(ga, pat, cv2.CALIB_CB_NORMALIZE_IMAGE)
                    ok_b, cb = cv2.findChessboardCornersSB(gb, pat, cv2.CALIB_CB_NORMALIZE_IMAGE)
                    a_vis, b_vis = raw_a.copy(), raw_b.copy()
                    if ok_a:
                        cv2.drawChessboardCorners(a_vis, pat, ca, ok_a)
                    if ok_b:
                        cv2.drawChessboardCorners(b_vis, pat, cb, ok_b)

                    now = time.time()
                    if ok_a and ok_b and (now - last_cb_t >= 0.7):
                        center = ca.mean(axis=0).ravel()
                        moved = (last_cb_center is None) or (np.linalg.norm(center - last_cb_center) >= 18.0)
                        if moved or args.replay:
                            cb_obj.append(objp)
                            cb_a.append(ca)
                            cb_b.append(cb)
                            last_cb_center = center
                            last_cb_t = now
                            print(f"[自动抓拍棋盘格] {len(cb_obj)}/{args.pairs} (center={center[0]:.0f},{center[1]:.0f})")

                    cv2.putText(a_vis, f"Chessboard Auto: {len(cb_obj)}/{args.pairs} (c=solve early)",
                                (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 255, 255), 2)
                    cv2.imshow("ETH Auto Calibration", np.hstack([a_vis, b_vis]))

                    if len(cb_obj) >= args.pairs:
                        res_j, auto_j = solve_chessboard(cb_obj, cb_a, cb_b, args.cols, args.rows, args.square_mm)
                        calib_dict = auto_j
                        rectify_fn = build_rectify_fn(calib_dict)
                        with open(args.result_out, "w") as f:
                            json.dump(res_j, f, indent=1)
                        with open(args.out, "w") as f:
                            json.dump(auto_j, f, indent=2)
                        fp = auto_j["fpga_rigid"]
                        print("\n========== 棋盘格双目标定完成 ==========")
                        print(f"已保存: {args.result_out} & {args.out}")
                        print(f"RMS_A={auto_j['rms_A']}px  RMS_B={auto_j['rms_B']}px  Stereo_RMS={auto_j['stereo_rms']}px")
                        print(f"基线={auto_j['baseline_mm']}mm  夹角={auto_j['rot_deg']}deg  swap_lr={auto_j['swap_lr']}")
                        print(f"FPGA 刚体常量: dy={fp['dy_px']:+.2f}px (Q12={fp['dy_q12']}), droll={fp['droll_deg']:+.2f}deg (Q12={fp['droll_q12']})")
                        print("========================================\n")
            else:
                # 标定完成：实时显示校正后双目绿线 + OpenCV SGBM 深度图
                rl, rr = rectify_fn(raw_a, raw_b)
                depth_col, val_pct = run_sgbm_preview(rl, rr)
                l_vis, r_vis = draw_lines(rl), draw_lines(rr)
                raw_side = cv2.resize(np.hstack([raw_a, raw_b]), (W, H))
                cv2.putText(l_vis, f"Rect Left (swap={calib_dict['swap_lr']})", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
                cv2.putText(r_vis, "Rect Right (r=re-calibrate, q=quit)", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
                cv2.putText(raw_side, "Raw A | Raw B", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
                cv2.putText(depth_col, f"Calibrated PC SGBM | valid={val_pct:.1f}%", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                panel = np.vstack([np.hstack([l_vis, r_vis]), np.hstack([raw_side, depth_col])])
                cv2.imshow("ETH Auto Calibration", panel)

        k = cv2.waitKey(15) & 0xFF
        if k == ord("q"):
            break
        elif k == ord("r"):
            pool_a.clear(); pool_b.clear()
            cb_obj.clear(); cb_a.clear(); cb_b.clear()
            last_cb_center = None
            calib_dict = None; rectify_fn = None
            print("[重置] 重新开始标定...")
        elif k in (ord("c"), ord(" ")) and calib_dict is None:
            if not args.chessboard and sum(len(x) for x in pool_a) >= 25:
                res = solve_uncalibrated(np.concatenate(pool_a, axis=0), np.concatenate(pool_b, axis=0))
                if res is not None:
                    calib_dict = res
                    rectify_fn = build_rectify_fn(calib_dict)
                    with open(args.out, "w") as f:
                        json.dump(calib_dict, f, indent=2)
                    print(f"[手动触发完成] 已保存到 {args.out}")
            elif args.chessboard and len(cb_obj) >= 6:
                res_j, auto_j = solve_chessboard(cb_obj, cb_a, cb_b, args.cols, args.rows, args.square_mm)
                calib_dict = auto_j
                rectify_fn = build_rectify_fn(calib_dict)
                with open(args.result_out, "w") as f:
                    json.dump(res_j, f, indent=1)
                with open(args.out, "w") as f:
                    json.dump(auto_j, f, indent=2)
                print(f"[手动触发完成] 已保存到 {args.result_out} & {args.out}")

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
