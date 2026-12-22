#!/usr/bin/env python3
"""
FPGA 双目视觉上位机 Studio（千兆网口实时画面 + 一键自动标定 + 下发 FPGA + 深度验证）
- 浏览器原生 Web UI（彻底告别 macOS cv2.imshow 卡死/关不掉问题），点右上角「安全退出」或 Ctrl+C 秒退
- 闭环流程：FPGA UDP 4660 传图 -> Mac 自动标定 -> UDP 4661 ('MCAL') 一键下发到 FPGA 生效 -> 同一标定直接用于深度验证

用法:
  python3 tools/stereo_studio.py
  python3 tools/stereo_studio.py --port 8765 --no-browser
"""
import argparse
import glob
import json
import math
import os
import socket
import struct
import threading
import time
try:
    import termios
except ImportError:
    termios = None
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

import cv2
import numpy as np

W, H = 400, 480
UDP_RX_PORT = 4660
UDP_TX_PORT = 4661
CALIB_PATH = "calibration/eth_auto_calib.json"
RESULT_PATH = "calibration/result.json"


def rgb565_to_bgr(u16: np.ndarray) -> np.ndarray:
    r = ((u16 >> 11) & 0x1F).astype(np.uint8)
    g = ((u16 >> 5) & 0x3F).astype(np.uint8)
    b = (u16 & 0x1F).astype(np.uint8)
    r = (r << 3) | (r >> 2)
    g = (g << 2) | (g >> 4)
    b = (b << 3) | (b >> 2)
    return np.stack([b, g, r], axis=-1)


def decode_status(st: int) -> dict:
    dy_raw = (st >> 10) & 0xFF
    return dict(
        cal_locked=(st >> 31) & 1,
        disp_mode=(st >> 29) & 3,
        proc_ready=(st >> 28) & 1,
        cmap_sel=(st >> 26) & 3,
        invalid_pct=(st >> 18) & 0xFF,
        cal_dy_px=dy_raw - 256 if dy_raw >= 128 else dy_raw,
    )


def apply_rigid_fpga_model(img_b: np.ndarray, dy_px: float, droll_rad: float) -> np.ndarray:
    """与 FPGA rectify_eng.v 完全同构的 2D 刚体变换 (u = x - droll*(y-240), v = y + droll*(x-200) + dy)"""
    ys, xs = np.mgrid[0:H, 0:W].astype(np.float32)
    u = xs - float(droll_rad) * (ys - H / 2.0)
    v = ys + float(droll_rad) * (xs - W / 2.0) + float(dy_px)
    return cv2.remap(img_b, u, v, cv2.INTER_NEAREST, borderValue=(0, 0, 0))


def compute_census_5x5(gl: np.ndarray, gr: np.ndarray, num_disp: int = 64, uniq: int = 8):
    offsets = [
        (-2, -2), (-2, 0), (-2, 2), (-1, -1), (-1, 0), (-1, 1),
        (0, -2), (0, -1), (0, 1), (0, 2),
        (1, -1), (1, 0), (1, 1), (2, -2), (2, 0), (2, 2),
    ]

    def census16(g):
        gp = np.pad(g, 2, mode="edge")
        c = g.astype(np.int16)
        bits = np.zeros(g.shape, dtype=np.uint16)
        for i, (dy, dx) in enumerate(offsets):
            nb = gp[2 + dy:2 + dy + H, 2 + dx:2 + dx + W].astype(np.int16)
            bits |= ((nb > c).astype(np.uint16) << i)
        return bits

    cl, cr = census16(gl), census16(gr)
    lut = np.array([bin(i).count("1") for i in range(65536)], dtype=np.uint8)
    best_c = np.full((H, W), 1e9, dtype=np.float32)
    sec_c = np.full((H, W), 1e9, dtype=np.float32)
    best_d = np.zeros((H, W), dtype=np.uint8)
    for d in range(num_disp):
        if d == 0:
            xv = cl ^ cr
        else:
            xv = np.zeros_like(cl)
            xv[:, d:] = cl[:, d:] ^ cr[:, :-d]
        agg = cv2.boxFilter(lut[xv].astype(np.float32), -1, (5, 5), normalize=False)
        if d > 0:
            agg[:, :d] = 1e6
        better = agg < best_c
        sec_c = np.where(better, best_c, np.minimum(sec_c, agg))
        best_c = np.where(better, agg, best_c)
        best_d = np.where(better, d, best_d)
    ratio = max(0.0, uniq / 100.0)
    disp = np.where(((sec_c - best_c) >= (best_c * ratio + 1.0)) & (best_d > 0), best_d, 0).astype(np.uint8)
    disp = cv2.medianBlur(disp, 3)
    return disp.astype(np.float32)


def draw_green_lines(img: np.ndarray) -> np.ndarray:
    out = img.copy()
    for y in (96, 192, 288, 384):
        cv2.line(out, (0, y), (W - 1, y), (0, 255, 0), 1)
    return out



def list_serial_ports():
    """自动扫描 macOS / Linux 下的 USB-UART 串口（优先 FTDI / CH340 / CP210x）"""
    patterns = [
        "/dev/cu.usbserial*",
        "/dev/cu.wchusbserial*",
        "/dev/cu.SLAB_USBtoUART*",
        "/dev/cu.usbmodem*",
        "/dev/ttyUSB*",
        "/dev/ttyACM*",
    ]
    found = []
    for pat in patterns:
        for path in sorted(glob.glob(pat)):
            if path not in found:
                found.append(path)
    return found


def send_uart_bytes(port: str, data: bytes, baud: int = 115200):
    """零依赖串口发送：优先 pyserial，未安装时自动回退至 POSIX termios 115200 8N1"""
    try:
        import serial  # type: ignore
        with serial.Serial(port, baudrate=baud, bytesize=8, parity="N", stopbits=1, timeout=0.5) as ser:
            ser.write(data)
            ser.flush()
            time.sleep(0.02)
        return
    except ImportError:
        pass

    if termios is None:
        raise RuntimeError("当前系统不支持 termios 且未安装 pyserial，请运行: pip3 install pyserial")

    fd = os.open(port, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
    try:
        attrs = termios.tcgetattr(fd)
        attrs[0] = 0
        attrs[1] = 0
        attrs[2] = termios.CS8 | termios.CREAD | termios.CLOCAL
        attrs[3] = 0
        spd = getattr(termios, f"B{baud}", termios.B115200)
        attrs[4] = spd
        attrs[5] = spd
        termios.tcsetattr(fd, termios.TCSANOW, attrs)
        os.set_blocking(fd, True)
        total = 0
        while total < len(data):
            total += os.write(fd, data[total:])
        termios.tcdrain(fd)
        time.sleep(0.015)
    finally:
        os.close(fd)


def pack_mca2_packet(seq: int, host_cal_en: bool, swap_lr: bool, disp_mode: int,
                     H_A_inv: np.ndarray, H_B_inv: np.ndarray) -> bytes:
    """打包 84 字节 'MCA2' 串口标定包（与 fpga/src/uart_calib_rx.v 位精确一致）"""
    def to_q12_9(M: np.ndarray):
        M = np.array(M, dtype=np.float64).reshape(3, 3)
        if abs(M[2, 2]) > 1e-9:
            M = M / M[2, 2]
        vals = [int(round(float(v) * 4096.0)) for v in M.ravel()]
        lim = (1 << 27) - 1
        return [max(-lim, min(lim, v)) for v in vals]

    flags = (1 if host_cal_en else 0) | ((1 if swap_lr else 0) << 1) | ((int(disp_mode) & 3) << 2)
    la = to_q12_9(H_A_inv)
    rb = to_q12_9(H_B_inv)
    body = struct.pack("!4sBB18i", b"MCA2", int(seq) & 0xFF, flags, *(la + rb))
    csum = sum(body) & 0xFFFF
    return body + struct.pack("!HBBBB", csum, 0x55, 0xAA, 0x0D, 0x0A)



def homography_metrics(M: np.ndarray):
    """返回单应矩阵的倾斜角(度)、有效画面占比(0..1)和条件数，拦截畸变爆炸"""
    M = np.array(M, dtype=np.float64).reshape(3, 3)
    if not np.all(np.isfinite(M)) or abs(M[2, 2]) < 1e-9:
        return 90.0, 0.0, 99.0
    M = M / M[2, 2]
    tilt_deg = abs(math.degrees(math.atan2(M[1, 0], M[0, 0])))
    try:
        Minv = np.linalg.inv(M)
    except np.linalg.LinAlgError:
        return 90.0, 0.0, 99.0
    xs = np.linspace(0, W - 1, 20)
    ys = np.linspace(0, H - 1, 24)
    gx, gy = np.meshgrid(xs, ys)
    pts = np.stack([gx.ravel(), gy.ravel(), np.ones(gx.size)], axis=0)
    src = Minv @ pts
    w_s = src[2]
    ok = (w_s > 1e-6)
    u = np.where(ok, src[0] / np.where(ok, w_s, 1.0), -1.0)
    v = np.where(ok, src[1] / np.where(ok, w_s, 1.0), -1.0)
    inside = ok & (u >= 0) & (u < W) & (v >= 0) & (v < H)
    valid_ratio = float(np.mean(inside))
    sv = np.linalg.svd(M[:2, :2], compute_uv=False)
    cond = float(sv[0] / max(sv[1], 1e-6))
    return tilt_deg, valid_ratio, cond


def check_homography_sanity(H_A: np.ndarray, H_B: np.ndarray, max_tilt=12.0, min_valid=0.72, max_cond=1.35):
    ta, va, ca = homography_metrics(H_A)
    tb, vb, cb = homography_metrics(H_B)
    ok = (ta <= max_tilt and tb <= max_tilt and va >= min_valid and vb >= min_valid and ca <= max_cond and cb <= max_cond)
    return ok, dict(tilt_a=round(ta, 2), tilt_b=round(tb, 2), valid_a=round(va, 2), valid_b=round(vb, 2), cond=round(max(ca, cb), 2))


def make_rigid_homography(dy_px: float, droll_rad: float) -> np.ndarray:
    """绕图像中心的纯刚体校正矩阵（绝不产生梯形剪切畸变）"""
    c, sn = math.cos(-droll_rad), math.sin(-droll_rad)
    cx, cy = W * 0.5, H * 0.5
    return np.array([
        [c, -sn, cx - c * cx + sn * cy],
        [sn, c, cy - sn * cx - c * cy - dy_px],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)


def refine_disparity_guided(
    disp: np.ndarray,
    guide_bgr: np.ndarray,
    valid: np.ndarray,
    min_d: float = 0.0,
    radius: int = 3,
    sigma_space: float = 2.6,
    sigma_color: float = 16.0,
    fill_thresh: float = 0.35,
) -> np.ndarray:
    """彩色引导归一化联合双边滤波 + 同色小空洞保边补全（纯 NumPy/OpenCV，无黑边渗漏）"""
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


def compute_fine_sgbm(rect_l: np.ndarray, rect_r: np.ndarray, num_disp: int, block_size: int, uniq: int, speckle: int) -> np.ndarray:
    """精细 3 通道彩色 8 路径 SGBM-HH + LRC + 彩色引导联合双边保边滤波（无块状、无黑边渗漏）"""
    bs = max(3, int(block_size) | 1)
    nd = max(16, (int(num_disp) // 16) * 16)
    cn = 3
    sgbm_l = cv2.StereoSGBM_create(
        minDisparity=0,
        numDisparities=nd,
        blockSize=bs,
        P1=8 * cn * bs * bs,
        P2=32 * cn * bs * bs,
        disp12MaxDiff=1,
        preFilterCap=63,
        uniquenessRatio=int(uniq),
        speckleWindowSize=int(speckle),
        speckleRange=2,
        mode=cv2.STEREO_SGBM_MODE_HH,
    )
    disp_l16 = sgbm_l.compute(rect_l, rect_r)

    # 若装有 opencv-contrib，直接用标准 WLS 保边滤波
    if hasattr(cv2, "ximgproc") and hasattr(cv2.ximgproc, "createDisparityWLSFilter"):
        sgbm_r = cv2.ximgproc.createRightMatcher(sgbm_l)
        disp_r16 = sgbm_r.compute(rect_r, rect_l)
        wls = cv2.ximgproc.createDisparityWLSFilter(sgbm_l)
        wls.setLambda(8000.0)
        wls.setSigmaColor(1.5)
        disp = wls.filter(disp_l16, rect_l, disparity_map_right=disp_r16).astype(np.float32) / 16.0
        disp[disp_l16 <= 0] = 0.0
        return disp

    # 纯 NumPy 左右一致性校验 (LRC) + 彩色引导归一化联合双边滤波（无需 opencv-contrib）
    sgbm_r = cv2.StereoSGBM_create(
        minDisparity=-nd,
        numDisparities=nd,
        blockSize=bs,
        P1=8 * cn * bs * bs,
        P2=32 * cn * bs * bs,
        disp12MaxDiff=1,
        preFilterCap=63,
        uniquenessRatio=int(uniq),
        speckleWindowSize=int(speckle),
        speckleRange=1,
        mode=cv2.STEREO_SGBM_MODE_HH,
    )
    disp_l = disp_l16.astype(np.float32) / 16.0
    disp_r = sgbm_r.compute(rect_r, rect_l).astype(np.float32) / 16.0
    xs = np.arange(W, dtype=np.int32)[None, :]
    xr = np.clip(np.round(xs - disp_l).astype(np.int32), 0, W - 1)
    ys = np.arange(H, dtype=np.int32)[:, None]
    d_check = -disp_r[ys, xr]
    valid = (disp_l > 0.5) & (np.abs(disp_l - d_check) <= 2.0)
    disp = np.where(valid, disp_l, 0.0).astype(np.float32)
    if valid.any():
        disp = refine_disparity_guided(disp, rect_l, valid, min_d=0.0, radius=3, sigma_space=2.6, sigma_color=16.0, fill_thresh=0.35)
    return disp


class StereoStudioEngine:
    def __init__(self, udp_rx_port: int = UDP_RX_PORT, udp_tx_port: int = UDP_TX_PORT):
        self.udp_rx_port = udp_rx_port
        self.udp_tx_port = udp_tx_port
        self.lock = threading.Lock()
        self.stop_evt = threading.Event()

        # 5 路图像缓存: 0=RectA, 1=RectB, 2=Depth, 3=RawA, 4=RawB
        self.raw_u16 = [np.zeros((H, W), dtype=np.uint16) for _ in range(5)]
        self.row_masks = [np.zeros(H, dtype=bool) for _ in range(5)]
        self.frames = [None] * 5  # BGR888
        self.last_fid = -1
        self.last_flags = 0
        self.last_status = 0
        self.fps = 0.0
        self._fps_cnt = 0
        self._fps_t0 = time.time()
        self.pkt_count = 0

        # 标定状态
        self.calib_mode = "idle"      # idle | feature | chessboard
        self.calib_progress = 0
        self.calib_target = 180
        self.calib_msg = "就绪：点击「无棋盘格自动标定」或「棋盘格标定」"
        self.cb_cols = 10
        self.cb_rows = 7
        self.cb_square_mm = 25.0
        self._pool_a = []
        self._pool_b = []
        self._cb_obj = []
        self._cb_a = []
        self._cb_b = []
        self._last_cb_center = None
        self._last_cb_t = 0.0
        self._last_calib_fid = -1
        self.overlay_a = None
        self.overlay_b = None

        # 当前生效的标定参数（启动时自动加载已有标定）
        self.calib_data = None
        self._rect_maps = None
        self.fpga_dy_px = 0.0
        self.fpga_droll_deg = 0.0
        self.fpga_swap_lr = False
        self.fpga_disp_mode = 0       # 0=保持KEY0, 1=M0, 2=M1, 3=M2
        self.fpga_H_A_inv = np.eye(3, dtype=np.float64)
        self.fpga_H_B_inv = np.eye(3, dtype=np.float64)
        self.has_full_homography = False
        ports = list_serial_ports()
        self.serial_port = ports[0] if ports else ""
        self.tx_seq = 0
        self.last_push_time = 0.0
        self.last_push_info = "尚未下发（请选择 BX72 USB 串口后点击一键下发）"

        # 深度算法参数（自动使用当前标定）
        self.depth_algo = "sgbm"      # sgbm | census
        self.depth_rect_src = "calib" # calib | fpga_rigid | raw
        self.num_disp = 128
        self.block_size = 3
        self.uniqueness = 6
        self.speckle = 30
        self.show_lines = True
        self.view_src = "rect"        # raw | rect | fpga_rect

        # 录制与离线回放
        self.rec_dir = None
        self.rec_count = 0
        self._last_rec_fid = -1
        self.replay_dir = ""
        self._replay_files = []
        self._replay_idx = 0

        # 特征检测器
        if hasattr(cv2, "SIFT_create"):
            self._det_name, self._det, self._norm = "SIFT", cv2.SIFT_create(nfeatures=700), cv2.NORM_L2
        else:
            self._det_name, self._det, self._norm = "ORB", cv2.ORB_create(nfeatures=900), cv2.NORM_HAMMING

        # 最新渲染的 JPEG 缓存
        self.jpegs = {}
        self.depth_stats = {"pc_valid": 0.0, "pc_med": 0.0, "dy_top": "-", "dy_mid": "-", "dy_bot": "-"}

        self._load_existing_calib()

        # 启动后台线程
        self._rx_thread = threading.Thread(target=self._udp_rx_loop, daemon=True)
        self._proc_thread = threading.Thread(target=self._proc_loop, daemon=True)
        self._rx_thread.start()
        self._proc_thread.start()

    def _load_existing_calib(self, prefer_chessboard: bool = False):
        order = (RESULT_PATH, CALIB_PATH) if prefer_chessboard else (CALIB_PATH, RESULT_PATH)
        for p in order:
            if os.path.exists(p):
                try:
                    with open(p, "r") as f:
                        d = json.load(f)
                    if "H_A" in d and "H_B" in d and "K_A" not in d:
                        ok, info = check_homography_sanity(np.array(d["H_A"]), np.array(d["H_B"]))
                        if not ok:
                            print(f"[StereoStudio] 自动丢弃歪斜/畸变过大的历史标定 {p}: {info}")
                            continue
                    self._apply_calib_dict(d, source_msg=f"已加载标定: {p}")
                    return True
                except Exception:
                    pass
        return False

    def _apply_calib_dict(self, d: dict, source_msg: str = ""):
        self.calib_data = d
        fp = d.get("fpga_rigid", {})
        if fp:
            self.fpga_dy_px = float(fp.get("dy_px", 0.0))
            self.fpga_droll_deg = float(fp.get("droll_deg", 0.0))
        self.fpga_swap_lr = bool(d.get("swap_lr", d.get("T_mm", [0])[0] > 0))
        # 构建校正函数 (raw_a, raw_b) -> (rect_l, rect_r)
        if "K_A" in d and "R" in d and "T_mm" in d:
            K1 = np.array(d["K_A"], dtype=np.float64)
            D1 = np.array(d["D_A"], dtype=np.float64)
            K2 = np.array(d["K_B"], dtype=np.float64)
            D2 = np.array(d["D_B"], dtype=np.float64)
            R = np.array(d["R"], dtype=np.float64)
            T = np.array(d["T_mm"], dtype=np.float64).reshape(3, 1)
            if self.fpga_swap_lr:
                R_i, T_i = R.T, -R.T @ T
                R1, R2, P1, P2, _, _, _ = cv2.stereoRectify(K2, D2, K1, D1, (W, H), R_i, T_i, alpha=0)
                m1x, m1y = cv2.initUndistortRectifyMap(K2, D2, R1, P1, (W, H), cv2.CV_32FC1)
                m2x, m2y = cv2.initUndistortRectifyMap(K1, D1, R2, P2, (W, H), cv2.CV_32FC1)
                self._rect_maps = ("remap_swap", m1x, m1y, m2x, m2y)
                self.fpga_H_B_inv = K2 @ R1.T @ np.linalg.inv(P1[:, :3])
                self.fpga_H_A_inv = K1 @ R2.T @ np.linalg.inv(P2[:, :3])
            else:
                R1, R2, P1, P2, _, _, _ = cv2.stereoRectify(K1, D1, K2, D2, (W, H), R, T, alpha=0)
                m1x, m1y = cv2.initUndistortRectifyMap(K1, D1, R1, P1, (W, H), cv2.CV_32FC1)
                m2x, m2y = cv2.initUndistortRectifyMap(K2, D2, R2, P2, (W, H), cv2.CV_32FC1)
                self._rect_maps = ("remap", m1x, m1y, m2x, m2y)
                self.fpga_H_A_inv = K1 @ R1.T @ np.linalg.inv(P1[:, :3])
                self.fpga_H_B_inv = K2 @ R2.T @ np.linalg.inv(P2[:, :3])
            self.fpga_H_A_inv /= self.fpga_H_A_inv[2, 2]
            self.fpga_H_B_inv /= self.fpga_H_B_inv[2, 2]
            self.has_full_homography = True
            self.fpga_dy_px = 0.0
            self.fpga_droll_deg = 0.0
        elif "H_A" in d and "H_B" in d:
            H1 = np.array(d["H_A"], dtype=np.float64)
            H2 = np.array(d["H_B"], dtype=np.float64)
            self._rect_maps = ("warp_swap" if self.fpga_swap_lr else "warp", H1, H2)
            self.fpga_H_A_inv = np.linalg.inv(H1)
            self.fpga_H_B_inv = np.linalg.inv(H2)
            self.fpga_H_A_inv /= self.fpga_H_A_inv[2, 2]
            self.fpga_H_B_inv /= self.fpga_H_B_inv[2, 2]
            self.has_full_homography = True
            self.fpga_dy_px = 0.0
            self.fpga_droll_deg = 0.0
        if source_msg:
            self.calib_msg = source_msg

    def rectify_pair(self, raw_a: np.ndarray, raw_b: np.ndarray, src_mode: str):
        """根据 src_mode ('calib' | 'fpga_rigid' | 'raw') 返回 (left_bgr, right_bgr)"""
        if src_mode == "calib" and self._rect_maps is not None:
            kind = self._rect_maps[0]
            if kind == "remap":
                _, m1x, m1y, m2x, m2y = self._rect_maps
                return cv2.remap(raw_a, m1x, m1y, cv2.INTER_LINEAR), cv2.remap(raw_b, m2x, m2y, cv2.INTER_LINEAR)
            if kind == "remap_swap":
                _, m1x, m1y, m2x, m2y = self._rect_maps
                return cv2.remap(raw_b, m1x, m1y, cv2.INTER_LINEAR), cv2.remap(raw_a, m2x, m2y, cv2.INTER_LINEAR)
            if kind == "warp":
                _, H1, H2 = self._rect_maps
                return cv2.warpPerspective(raw_a, H1, (W, H)), cv2.warpPerspective(raw_b, H2, (W, H))
            if kind == "warp_swap":
                _, H1, H2 = self._rect_maps
                return cv2.warpPerspective(raw_b, H2, (W, H)), cv2.warpPerspective(raw_a, H1, (W, H))

        if src_mode == "fpga_rigid":
            rb = apply_rigid_fpga_model(raw_b, self.fpga_dy_px, math.radians(self.fpga_droll_deg))
            return (rb, raw_a) if self.fpga_swap_lr else (raw_a, rb)

        return (raw_b, raw_a) if self.fpga_swap_lr else (raw_a, raw_b)

    def push_to_fpga(self, host_cal_en: bool = True, dy_px=None, droll_deg=None,
                     swap_lr=None, disp_mode=None, serial_port=None):
        """通过 BX72 USB 串口 (115200 8N1, N13) 下发 84 字节 'MCA2' 完整双 3x3 单应矩阵到 FPGA"""
        with self.lock:
            if dy_px is not None:
                self.fpga_dy_px = float(dy_px)
            if droll_deg is not None:
                self.fpga_droll_deg = float(droll_deg)
            if swap_lr is not None:
                self.fpga_swap_lr = bool(swap_lr)
            if disp_mode is not None:
                self.fpga_disp_mode = int(disp_mode) & 3
            if serial_port is not None:
                self.serial_port = str(serial_port).strip()
            if not self.serial_port:
                ports = list_serial_ports()
                if ports:
                    self.serial_port = ports[0]
            port = self.serial_port
            self.tx_seq = (self.tx_seq + 1) & 0xFF
            seq = self.tx_seq

            H_A_inv = self.fpga_H_A_inv.copy()
            H_B_inv = self.fpga_H_B_inv.copy()
            if abs(self.fpga_dy_px) > 1e-4 or abs(self.fpga_droll_deg) > 1e-4:
                th = math.radians(self.fpga_droll_deg)
                c, sn = math.cos(th), math.sin(th)
                cx, cy = W * 0.5, H * 0.5
                T_tweak = np.array([
                    [c, -sn, cx - c * cx + sn * cy],
                    [sn, c, cy - sn * cx - c * cy + self.fpga_dy_px],
                    [0.0, 0.0, 1.0],
                ], dtype=np.float64)
                H_B_inv = H_B_inv @ T_tweak
                H_B_inv /= H_B_inv[2, 2]

            swap = self.fpga_swap_lr
            dmode = self.fpga_disp_mode
            full_h = self.has_full_homography

        if not port:
            msg = "未检测到 USB 串口：请确认 BX72 的 USB-UART 线已插在 Mac 上，并检查串口下拉框"
            with self.lock:
                self.last_push_info = msg
            return msg

        pkt = pack_mca2_packet(seq, host_cal_en, swap, dmode, H_A_inv, H_B_inv)
        try:
            send_uart_bytes(port, pkt, baud=115200)
            time.sleep(0.015)
            send_uart_bytes(port, pkt, baud=115200)
        except Exception as e:
            msg = f"串口下发失败 ({port}): {e}"
            with self.lock:
                self.last_push_info = msg
            return msg

        with self.lock:
            self.last_push_time = time.time()
            tag = "完整双3×3矩阵" if full_h else "刚体微调矩阵"
            self.last_push_info = (
                f"已通过 {os.path.basename(port)} 下发 seq={seq} ({tag}) | "
                f"{'启用上位机标定' if host_cal_en else '恢复片上标定'} | swap={swap}"
            )
        return self.last_push_info

    def start_calib(self, mode: str, cols: int = 10, rows: int = 7, square_mm: float = 25.0, target: int = 180):
        with self.lock:
            self.calib_mode = mode
            self.calib_progress = 0
            self.cb_cols = int(cols)
            self.cb_rows = int(rows)
            self.cb_square_mm = float(square_mm)
            self.calib_target = 15 if mode == "chessboard" else int(target)
            self._pool_a.clear(); self._pool_b.clear()
            self._cb_obj.clear(); self._cb_a.clear(); self._cb_b.clear()
            self._last_cb_center = None
            self._last_calib_fid = -1
            self.overlay_a = None; self.overlay_b = None
            if mode == "chessboard":
                self.calib_msg = f"棋盘格标定中 ({self.cb_cols}x{self.cb_rows}, {self.cb_square_mm}mm)：请缓慢移动/倾斜棋盘格..."
            else:
                self.calib_msg = f"无棋盘格自动标定中 ({self._det_name})：请对准有纹理的场景..."

    def solve_calib_now(self):
        with self.lock:
            mode = self.calib_mode
            if mode == "feature" and sum(len(x) for x in self._pool_a) >= 25:
                pa = np.concatenate(self._pool_a, axis=0)
                pb = np.concatenate(self._pool_b, axis=0)
            elif mode == "chessboard" and len(self._cb_obj) >= 6:
                cb_obj, cb_a, cb_b = list(self._cb_obj), list(self._cb_a), list(self._cb_b)
                cols, rows, sq = self.cb_cols, self.cb_rows, self.cb_square_mm
            else:
                return False, "样本还不够，请再多采集几帧"

        os.makedirs(os.path.dirname(CALIB_PATH) or ".", exist_ok=True)
        if mode == "feature":
            # 严格基于原始未畸变 Raw A / Raw B 特征点解算，绝不叠加历史标定！
            dy_pre = pb[:, 1] - pa[:, 1]
            dx_pre = pa[:, 0] - pb[:, 0]
            keep = (np.abs(dy_pre) < 65.0) & (np.abs(dx_pre) < 240.0)
            pa, pb = pa[keep], pb[keep]
            if len(pa) < 25:
                return False, "有效匹配点不足（请确认两路原始画面均未被遮挡且对准有纹理场景）"

            F, mask = cv2.findFundamentalMat(pa, pb, cv2.FM_RANSAC, 1.5, 0.999)
            if F is None or mask is None or mask.sum() < 20:
                return False, "内点不足，请对准纹理更丰富的场景重试"
            inl = mask.ravel().astype(bool)
            pa, pb = pa[inl], pb[inl]
            dx_all = pa[:, 0] - pb[:, 0]
            dx_med = float(np.median(dx_all))
            swap_lr = bool(dx_med < -2.0)

            dy_raw = pb[:, 1] - pa[:, 1]
            xc = pa[:, 0] - (W / 2.0)
            w_irls = np.ones(len(xc), dtype=np.float64)
            dy_px, droll_rad = 0.0, 0.0
            for _ in range(4):
                A_mat = np.stack([np.ones_like(xc), xc], axis=1) * w_irls[:, None]
                coef, _, _, _ = np.linalg.lstsq(A_mat, dy_raw * w_irls, rcond=None)
                dy_px, droll_rad = float(coef[0]), float(coef[1])
                w_irls = 1.0 / np.maximum(np.abs(dy_raw - (dy_px + droll_rad * xc)), 0.5)
            dy_px = max(-45.0, min(45.0, dy_px))
            droll_rad = max(-math.radians(8.0), min(math.radians(8.0), droll_rad))
            dy_rig = dy_raw - (dy_px + droll_rad * xc)

            # 彻底废弃会梯形爆炸的 stereoRectifyUncalibrated，改用 Essential 3D 旋转 / 受约束刚体校正
            H1, H2 = np.eye(3, dtype=np.float64), make_rigid_homography(dy_px, droll_rad)
            rect_method = "rigid_constrained"
            try:
                K_a = np.array([[504.0, 0.0, W / 2.0], [0.0, 498.0, H / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)
                K_b = K_a.copy()
                if os.path.exists(RESULT_PATH):
                    rd = json.load(open(RESULT_PATH))
                    if "K_A" in rd and "K_B" in rd:
                        K_a = np.array(rd["K_A"], dtype=np.float64)
                        K_b = np.array(rd["K_B"], dtype=np.float64)
                K_avg = 0.5 * (K_a + K_b)
                E, emask = cv2.findEssentialMat(pa, pb, K_avg, method=cv2.RANSAC, prob=0.999, threshold=1.2)
                if E is not None and E.shape == (3, 3) and emask is not None and emask.sum() >= 25:
                    _, R_est, t_est, _ = cv2.recoverPose(E, pa, pb, K_avg, mask=emask)
                    rvec, _ = cv2.Rodrigues(R_est)
                    rot_deg = float(np.linalg.norm(rvec) * 180.0 / math.pi)
                    if abs(float(t_est[0, 0])) > 0.80 and abs(float(t_est[1, 0])) < 0.25 and rot_deg < 12.0:
                        R1, R2, P1, P2, _, _, _ = cv2.stereoRectify(
                            K_a, np.zeros(5), K_b, np.zeros(5), (W, H), R_est, t_est, alpha=0
                        )
                        H1_cand = P1[:, :3] @ R1 @ np.linalg.inv(K_a)
                        H2_cand = P2[:, :3] @ R2 @ np.linalg.inv(K_b)
                        H1_cand /= H1_cand[2, 2]
                        H2_cand /= H2_cand[2, 2]
                        ok_s, _ = check_homography_sanity(H1_cand, H2_cand, max_tilt=10.0, min_valid=0.75)
                        if ok_s:
                            pa_c = cv2.perspectiveTransform(pa.reshape(-1, 1, 2), H1_cand).reshape(-1, 2)
                            pb_c = cv2.perspectiveTransform(pb.reshape(-1, 1, 2), H2_cand).reshape(-1, 2)
                            rms_c = float(np.sqrt(np.mean((pb_c[:, 1] - pa_c[:, 1]) ** 2)))
                            rms_r = float(np.sqrt(np.mean(dy_rig ** 2)))
                            if rms_c <= rms_r + 0.3:
                                H1, H2 = H1_cand, H2_cand
                                rect_method = "essential_3d"
            except Exception:
                pass

            ok_final, san = check_homography_sanity(H1, H2, max_tilt=12.0, min_valid=0.72)
            if not ok_final:
                with self.lock:
                    self.calib_mode = "idle"
                    self.calib_msg = f"标定畸变过大已拦截 ({san})，请换有深度层次的场景或改用棋盘格标定"
                return False, self.calib_msg

            pa_r = cv2.perspectiveTransform(pa.reshape(-1, 1, 2), H1).reshape(-1, 2)
            pb_r = cv2.perspectiveTransform(pb.reshape(-1, 1, 2), H2).reshape(-1, 2)
            dy_hom = pb_r[:, 1] - pa_r[:, 1]
            res = dict(
                mode=f"auto_{rect_method}",
                inliers=int(len(pa)),
                swap_lr=swap_lr,
                dx_median_px=round(dx_med, 2),
                dx_p10_px=round(float(np.percentile(dx_all, 10)), 1),
                dx_p90_px=round(float(np.percentile(dx_all, 90)), 1),
                rms_dy_before_px=round(float(np.sqrt(np.mean(dy_raw ** 2))), 3),
                rms_dy_rigid_after_px=round(float(np.sqrt(np.mean(dy_rig ** 2))), 3),
                rms_dy_homography_after_px=round(float(np.sqrt(np.mean(dy_hom ** 2))), 3),
                sanity=san,
                fpga_rigid=dict(
                    dy_px=round(dy_px, 3),
                    droll_deg=round(math.degrees(droll_rad), 3),
                    droll_rad=round(droll_rad, 6),
                    dy_q12=int(round(dy_px * 4096.0)),
                    droll_q12=int(round(droll_rad * 4096.0)),
                ),
                H_A=H1.tolist(), H_B=H2.tolist(),
            )
            with open(CALIB_PATH, "w") as f:
                json.dump(res, f, indent=2)
            with self.lock:
                self._apply_calib_dict(res)
                self.calib_mode = "idle"
                self.calib_msg = (
                    f"标定完成 ({rect_method})！swap={swap_lr} | 倾斜={san['tilt_a']}°/{san['tilt_b']}° | "
                    f"极线RMS: {res['rms_dy_before_px']}px → {res['rms_dy_homography_after_px']}px"
                )
            self.push_to_fpga(host_cal_en=True)
            return True, self.calib_msg

        # chessboard
        rms_a, K_a, D_a, _, _ = cv2.calibrateCamera(cb_obj, cb_a, (W, H), None, None)
        rms_b, K_b, D_b, _, _ = cv2.calibrateCamera(cb_obj, cb_b, (W, H), None, None)
        crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-6)
        rms_s, K_a, D_a, K_b, D_b, R, T, _, _ = cv2.stereoCalibrate(
            cb_obj, cb_a, cb_b, K_a, D_a, K_b, D_b, (W, H), criteria=crit, flags=cv2.CALIB_FIX_INTRINSIC
        )
        baseline_mm = float(np.linalg.norm(T))
        rot_deg = math.degrees(math.acos(float(np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0))))
        swap_lr = bool(T[0, 0] > 0.0)
        pa = np.concatenate([p.reshape(-1, 2) for p in cb_a], axis=0)
        pb = np.concatenate([p.reshape(-1, 2) for p in cb_b], axis=0)
        dy_raw = pb[:, 1] - pa[:, 1]
        xc = pa[:, 0] - (W / 2.0)
        coef, _, _, _ = np.linalg.lstsq(np.stack([np.ones_like(xc), xc], axis=1), dy_raw, rcond=None)
        dy_px, droll_rad = float(coef[0]), float(coef[1])

        res_j = dict(
            pairs=len(cb_obj), board=dict(cols=cols, rows=rows, square_mm=sq),
            K_A=K_a.tolist(), D_A=D_a.ravel().tolist(), rms_A=float(rms_a),
            K_B=K_b.tolist(), D_B=D_b.ravel().tolist(), rms_B=float(rms_b),
            stereo_rms=float(rms_s), R=R.tolist(), T_mm=T.ravel().tolist(),
            baseline_mm=baseline_mm, rot_deg=rot_deg, swap_lr=swap_lr,
        )
        auto_j = dict(
            mode="chessboard_auto", pairs=len(cb_obj),
            rms_A=round(float(rms_a), 3), rms_B=round(float(rms_b), 3), stereo_rms=round(float(rms_s), 3),
            baseline_mm=round(baseline_mm, 2), rot_deg=round(rot_deg, 2), swap_lr=swap_lr,
            rms_dy_before_px=round(float(np.sqrt(np.mean(dy_raw ** 2))), 3),
            rms_dy_homography_after_px=round(float(rms_s), 3),
            fpga_rigid=dict(
                dy_px=round(dy_px, 3), droll_deg=round(math.degrees(droll_rad), 3),
                droll_rad=round(droll_rad, 6), dy_q12=int(round(dy_px * 4096.0)),
                droll_q12=int(round(droll_rad * 4096.0)),
            ),
            K_A=K_a.tolist(), D_A=D_a.ravel().tolist(),
            K_B=K_b.tolist(), D_B=D_b.ravel().tolist(),
            R=R.tolist(), T_mm=T.ravel().tolist(),
        )
        with open(RESULT_PATH, "w") as f:
            json.dump(res_j, f, indent=1)
        with open(CALIB_PATH, "w") as f:
            json.dump(auto_j, f, indent=2)
        with self.lock:
            self._apply_calib_dict(auto_j)
            self.calib_mode = "idle"
            self.calib_msg = (
                f"棋盘格标定完成！基线={baseline_mm:.1f}mm 夹角={rot_deg:.2f}° RMS={rms_s:.2f}px swap={swap_lr}"
            )
        self.push_to_fpga(host_cal_en=True)
        return True, self.calib_msg

    def _udp_rx_loop(self):
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 * 1024 * 1024)
        sock.bind(("0.0.0.0", self.udp_rx_port))
        sock.settimeout(0.1)

        while not self.stop_evt.is_set():
            if self.replay_dir:
                time.sleep(0.05)
                continue
            try:
                data, _ = sock.recvfrom(2048)
            except socket.timeout:
                continue
            except OSError:
                break

            if len(data) == 816 and data[:4] == b"MAXI":
                fid, sid, flg, row_y, w, st = struct.unpack("!HBBHHI", data[4:16])
                if sid < 5 and row_y < H and w == W:
                    with self.lock:
                        self.pkt_count += 1
                        if fid != self.last_fid:
                            # 在切换 fid 前，只原子提交同一 fid 下同时收齐的 Raw A(3) 与 Raw B(4)，杜绝左右目跨帧撕裂！
                            if self.row_masks[3].sum() >= 420 and self.row_masks[4].sum() >= 420:
                                self.frames[3] = rgb565_to_bgr(self.raw_u16[3])
                                self.frames[4] = rgb565_to_bgr(self.raw_u16[4])
                                self._fps_cnt += 1
                            elif self.row_masks[3].sum() >= 420 and self.frames[4] is None:
                                self.frames[3] = rgb565_to_bgr(self.raw_u16[3])
                            elif self.row_masks[4].sum() >= 420 and self.frames[3] is None:
                                self.frames[4] = rgb565_to_bgr(self.raw_u16[4])
                            for s in (0, 1, 2):
                                if self.row_masks[s].sum() >= 420:
                                    self.frames[s] = rgb565_to_bgr(self.raw_u16[s])
                            self.last_fid = fid
                            now = time.time()
                            if now - self._fps_t0 >= 1.5:
                                self.fps = self._fps_cnt / (now - self._fps_t0)
                                self._fps_cnt = 0
                                self._fps_t0 = now
                            for m in self.row_masks:
                                m[:] = False
                        self.raw_u16[sid][row_y, :] = np.frombuffer(data[16:816], dtype="<u2")
                        self.row_masks[sid][row_y] = True
                        self.last_flags = flg
                        self.last_status = st
                        # 只要同一 fid 的 Raw A/B 都收齐，立刻成对原子更新，不额外等后续流
                        if sid in (3, 4) and row_y == H - 1:
                            if self.row_masks[3].sum() >= 420 and self.row_masks[4].sum() >= 420:
                                self.frames[3] = rgb565_to_bgr(self.raw_u16[3])
                                self.frames[4] = rgb565_to_bgr(self.raw_u16[4])
                        elif sid in (0, 1, 2) and row_y == H - 1 and self.row_masks[sid].sum() >= 420:
                            self.frames[sid] = rgb565_to_bgr(self.raw_u16[sid])
            elif len(data) >= 16 and data[:4] == b"MAX1":
                _, st, _ = struct.unpack("!III", data[4:16])
                with self.lock:
                    self.last_status = st
        sock.close()

    def _proc_loop(self):
        while not self.stop_evt.is_set():
            if self.replay_dir and self._replay_files:
                pa = self._replay_files[self._replay_idx % len(self._replay_files)]
                pb = pa.replace("raw_a_", "raw_b_")
                pd = pa.replace("raw_a_", "fpga_d_")
                ra, rb = cv2.imread(pa), cv2.imread(pb)
                fd = cv2.imread(pd) if os.path.exists(pd) else None
                with self.lock:
                    self.frames[3], self.frames[4], self.frames[2] = ra, rb, fd
                    self.last_fid = self._replay_idx
                    self._replay_idx += 1

            with self.lock:
                raw_a = None if self.frames[3] is None else self.frames[3].copy()
                raw_b = None if self.frames[4] is None else self.frames[4].copy()
                fpga_ra = None if self.frames[0] is None else self.frames[0].copy()
                fpga_rb = None if self.frames[1] is None else self.frames[1].copy()
                fpga_d = None if self.frames[2] is None else self.frames[2].copy()
                fid = self.last_fid
                cmode = self.calib_mode
                rec_dir = self.rec_dir
                show_lines = self.show_lines
                view_src = self.view_src
                d_algo = self.depth_algo
                d_src = self.depth_rect_src
                nd, bs, uq, sp = self.num_disp, self.block_size, self.uniqueness, self.speckle

            if raw_a is None or raw_b is None:
                time.sleep(0.08)
                continue

            # 1. 录制无损 PNG
            if rec_dir is not None and fid != self._last_rec_fid:
                self._last_rec_fid = fid
                self.rec_count += 1
                cv2.imwrite(os.path.join(rec_dir, f"raw_a_{self.rec_count:04d}.png"), raw_a)
                cv2.imwrite(os.path.join(rec_dir, f"raw_b_{self.rec_count:04d}.png"), raw_b)
                if fpga_d is not None:
                    cv2.imwrite(os.path.join(rec_dir, f"fpga_d_{self.rec_count:04d}.png"), fpga_d)

            # 2. 若正在标定，执行一帧标定采样
            ov_a, ov_b = None, None
            if cmode != "idle" and fid != self._last_calib_fid:
                self._last_calib_fid = fid
                ga = cv2.cvtColor(raw_a, cv2.COLOR_BGR2GRAY)
                gb = cv2.cvtColor(raw_b, cv2.COLOR_BGR2GRAY)
                if cmode == "feature":
                    kpa, desa = self._det.detectAndCompute(ga, None)
                    kpb, desb = self._det.detectAndCompute(gb, None)
                    if desa is not None and desb is not None and len(kpa) >= 12 and len(kpb) >= 12:
                        bf = cv2.BFMatcher(self._norm)
                        good = [p[0] for p in bf.knnMatch(desa, desb, k=2) if len(p) == 2 and p[0].distance < 0.72 * p[1].distance]
                        if len(good) >= 12:
                            pts_a = np.float32([kpa[m.queryIdx].pt for m in good])
                            pts_b = np.float32([kpb[m.trainIdx].pt for m in good])
                            keep = (np.abs(pts_b[:, 1] - pts_a[:, 1]) < 60) & (np.abs(pts_a[:, 0] - pts_b[:, 0]) < 180)
                            pts_a, pts_b = pts_a[keep], pts_b[keep]
                            if len(pts_a) >= 12:
                                F, mask = cv2.findFundamentalMat(pts_a, pts_b, cv2.FM_RANSAC, 1.5, 0.995)
                                if F is not None and mask is not None and mask.sum() >= 10:
                                    inl = mask.ravel().astype(bool)
                                    pa, pb = pts_a[inl], pts_b[inl]
                                    ov_a, ov_b = raw_a.copy(), raw_b.copy()
                                    for p1, p2 in zip(pa[:60], pb[:60]):
                                        cv2.circle(ov_a, (int(p1[0]), int(p1[1])), 3, (0, 255, 0), -1)
                                        cv2.circle(ov_b, (int(p2[0]), int(p2[1])), 3, (0, 255, 0), -1)
                                    with self.lock:
                                        self._pool_a.append(pa); self._pool_b.append(pb)
                                        self.calib_progress = sum(len(x) for x in self._pool_a)
                                    if self.calib_progress >= self.calib_target:
                                        self.solve_calib_now()
                elif cmode == "chessboard":
                    pat = (self.cb_cols, self.cb_rows)
                    ok_a, ca = cv2.findChessboardCornersSB(ga, pat, cv2.CALIB_CB_NORMALIZE_IMAGE)
                    ok_b, cb = cv2.findChessboardCornersSB(gb, pat, cv2.CALIB_CB_NORMALIZE_IMAGE)
                    ov_a, ov_b = raw_a.copy(), raw_b.copy()
                    if ok_a: cv2.drawChessboardCorners(ov_a, pat, ca, ok_a)
                    if ok_b: cv2.drawChessboardCorners(ov_b, pat, cb, ok_b)
                    now = time.time()
                    if ok_a and ok_b and (now - self._last_cb_t >= 0.6):
                        center = ca.mean(axis=0).ravel()
                        if self._last_cb_center is None or np.linalg.norm(center - self._last_cb_center) >= 18.0 or self.replay_dir:
                            objp = np.zeros((self.cb_cols * self.cb_rows, 3), np.float32)
                            objp[:, :2] = np.mgrid[0:self.cb_cols, 0:self.cb_rows].T.reshape(-1, 2) * self.cb_square_mm
                            with self.lock:
                                self._cb_obj.append(objp); self._cb_a.append(ca); self._cb_b.append(cb)
                                self._last_cb_center = center; self._last_cb_t = now
                                self.calib_progress = len(self._cb_obj)
                            if self.calib_progress >= self.calib_target:
                                self.solve_calib_now()

            # 3. 校正图像 & 实时 Python 深度计算（无缝使用最新标定结果！）
            rect_l, rect_r = self.rectify_pair(raw_a, raw_b, d_src)
            gl = cv2.cvtColor(rect_l, cv2.COLOR_BGR2GRAY)
            gr = cv2.cvtColor(rect_r, cv2.COLOR_BGR2GRAY)

            if d_algo == "census":
                disp = compute_census_5x5(gl, gr, num_disp=nd, uniq=uq)
            else:
                disp = compute_fine_sgbm(rect_l, rect_r, num_disp=nd, block_size=bs, uniq=uq, speckle=sp)

            roi = disp[20:H - 20, min(nd, W - 32):W - 16]
            val_pct = float((roi > 1.0).mean() * 100.0) if roi.size else 0.0
            med_d = float(np.median(roi[roi > 1.0])) if (roi > 1.0).any() else 0.0
            valid_d = disp[disp > 0.5]
            if valid_d.size >= 64:
                d_lo = float(np.percentile(valid_d, 2))
                d_hi = float(np.percentile(valid_d, 98))
                span = max(8.0, d_hi - d_lo)
                vis_u8 = np.clip((disp - d_lo) * (255.0 / span), 0, 255).astype(np.uint8)
            else:
                vis_u8 = np.clip(disp * (255.0 / max(1, nd - 1)), 0, 255).astype(np.uint8)
            pc_depth = cv2.applyColorMap(vis_u8, cv2.COLORMAP_TURBO)
            pc_depth[disp <= 0.5] = (0, 0, 0)

            # 4. 编码为轻量 JPEG 供浏览器高速显示
            if ov_a is not None:
                self.overlay_a, self.overlay_b = ov_a, ov_b
            if cmode != "idle":
                # 标定期间强制只显示原始方图 Raw A/B（绝不叠加旧标定预览）
                cal_l = self.overlay_a if self.overlay_a is not None else raw_a
                cal_r = self.overlay_b if self.overlay_b is not None else raw_b
            elif view_src == "raw":
                cal_l, cal_r = raw_a, raw_b
            elif view_src == "fpga_rect" and fpga_ra is not None and fpga_rb is not None:
                cal_l, cal_r = fpga_ra, fpga_rb
            else:
                cal_l, cal_r = rect_l, rect_r

            if show_lines:
                cal_l = draw_green_lines(cal_l)
                cal_r = draw_green_lines(cal_r)
                dl_vis = draw_green_lines(rect_l)
                dr_vis = draw_green_lines(rect_r)
            else:
                dl_vis, dr_vis = rect_l, rect_r

            if fpga_d is None:
                fpga_d_vis = np.zeros((H, W, 3), dtype=np.uint8)
                cv2.putText(fpga_d_vis, "Waiting FPGA Depth...", (60, 240), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (120, 130, 140), 2)
            else:
                fpga_d_vis = fpga_d

            enc = lambda im: cv2.imencode(".jpg", im, [int(cv2.IMWRITE_JPEG_QUALITY), 82])[1].tobytes()
            with self.lock:
                self.jpegs["cal_l"] = enc(cal_l)
                self.jpegs["cal_r"] = enc(cal_r)
                self.jpegs["rect_l"] = enc(dl_vis)
                self.jpegs["rect_r"] = enc(dr_vis)
                self.jpegs["fpga_depth"] = enc(fpga_d_vis)
                self.jpegs["pc_depth"] = enc(pc_depth)
                self.depth_stats = {"pc_valid": round(val_pct, 1), "pc_med": round(med_d, 1)}

            time.sleep(0.18 if self.replay_dir else 0.08)

    def get_status_dict(self) -> dict:
        with self.lock:
            st = decode_status(self.last_status)
            flg = self.last_flags
            host_ack_en = bool((flg >> 5) & 1)
            host_ack_swap = bool((flg >> 6) & 1)
            caps = sorted([os.path.basename(d) for d in glob.glob("captures/run_*") if os.path.isdir(d)], reverse=True)
            return dict(
                fps=round(self.fps, 1),
                pkt_count=self.pkt_count,
                rows=[int(m.sum()) for m in self.row_masks],
                fpga=st,
                fpga_host_ack=dict(enabled=host_ack_en, swap_lr=host_ack_swap),
                calib=dict(
                    mode=self.calib_mode,
                    progress=self.calib_progress,
                    target=self.calib_target,
                    msg=self.calib_msg,
                    has_calib=self.calib_data is not None,
                    summary={k: self.calib_data.get(k) for k in (
                        "mode", "swap_lr", "rms_dy_before_px", "rms_dy_rigid_after_px",
                        "rms_dy_homography_after_px", "dx_median_px", "baseline_mm", "rot_deg", "stereo_rms"
                    )} if self.calib_data else None,
                ),
                fpga_params=dict(
                    dy_px=round(self.fpga_dy_px, 2),
                    droll_deg=round(self.fpga_droll_deg, 2),
                    swap_lr=self.fpga_swap_lr,
                    disp_mode=self.fpga_disp_mode,
                    serial_port=self.serial_port,
                    serial_ports=list_serial_ports(),
                    has_full_homography=self.has_full_homography,
                    last_push=self.last_push_info,
                ),
                depth=dict(
                    algo=self.depth_algo,
                    rect_src=self.depth_rect_src,
                    num_disp=self.num_disp,
                    block_size=self.block_size,
                    uniqueness=self.uniqueness,
                    speckle=self.speckle,
                    stats=self.depth_stats,
                ),
                ui=dict(show_lines=self.show_lines, view_src=self.view_src),
                rec=dict(active=self.rec_dir is not None, count=self.rec_count, dir=self.rec_dir or ""),
                replay=dict(active=bool(self.replay_dir), dir=os.path.basename(self.replay_dir) if self.replay_dir else "", list=caps),
            )


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>FPGA 双目视觉 Studio</title>
<style>
  :root { --bg:#0f1419; --card:#19212a; --bd:#2b3643; --txt:#e6edf3; --mut:#8b98a5; --pri:#2f81f7; --ok:#2ea043; --warn:#d29922; --err:#f85149; }
  * { box-sizing:border-box; }
  body { margin:0; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif; background:var(--bg); color:var(--txt); }
  header { display:flex; align-items:center; justify-content:space-between; padding:10px 18px; background:var(--card); border-bottom:1px solid var(--bd); gap:12px; flex-wrap:wrap; }
  .brand { font-weight:700; font-size:16px; display:flex; align-items:center; gap:10px; }
  .badge { font-size:12px; padding:3px 8px; border-radius:12px; background:#232f3e; color:var(--mut); border:1px solid var(--bd); }
  .badge.ok { background:rgba(46,160,67,.18); color:#56d364; border-color:rgba(46,160,67,.45); }
  .badge.warn { background:rgba(210,153,34,.18); color:#e3b341; border-color:rgba(210,153,34,.45); }
  .tabs { display:flex; gap:6px; padding:10px 18px 0; border-bottom:1px solid var(--bd); background:#131a21; }
  .tab { padding:9px 16px; cursor:pointer; border-radius:8px 8px 0 0; color:var(--mut); font-size:14px; font-weight:600; border:1px solid transparent; border-bottom:none; }
  .tab.active { background:var(--bg); color:var(--txt); border-color:var(--bd); }
  main { padding:14px 18px; max-width:1520px; margin:0 auto; }
  .page { display:none; }
  .page.active { display:grid; grid-template-columns:minmax(0, 1fr) 340px; gap:14px; align-items:start; }
  .grid2 { display:grid; grid-template-columns:repeat(2, minmax(0, 1fr)); gap:10px; min-width:0; }
  .card { background:var(--card); border:1px solid var(--bd); border-radius:10px; padding:12px; min-width:0; overflow:hidden; }
  .card h3 { margin:0 0 10px; font-size:14px; color:#c9d1d9; display:flex; justify-content:space-between; align-items:center; }
  .cambox { background:#000; border:1px solid var(--bd); border-radius:8px; overflow:hidden; position:relative; }
  .cambox img { width:100%; display:block; aspect-ratio:400/480; object-fit:contain; background:#05080c; }
  .camtitle { position:absolute; top:6px; left:8px; background:rgba(0,0,0,.65); padding:2px 8px; border-radius:6px; font-size:12px; }
  button { background:#24303e; color:var(--txt); border:1px solid var(--bd); border-radius:7px; padding:8px 12px; font-size:13px; cursor:pointer; font-weight:600; }
  button:hover { background:#2e3d4f; }
  button.pri { background:var(--pri); border-color:var(--pri); color:#fff; }
  button.pri:hover { filter:brightness(1.1); }
  button.ok { background:var(--ok); border-color:var(--ok); color:#fff; }
  button.err { background:var(--err); border-color:var(--err); color:#fff; }
  .row { display:flex; gap:8px; align-items:center; flex-wrap:wrap; margin-bottom:10px; }
  .field { margin-bottom:10px; font-size:13px; }
  .field label { display:flex; justify-content:space-between; color:var(--mut); margin-bottom:4px; }
  input[type=range] { width:100%; accent-color:var(--pri); }
  input[type=number], select { background:#0f1419; color:var(--txt); border:1px solid var(--bd); border-radius:6px; padding:5px 8px; font-size:13px; }
  .prog { width:100%; height:8px; background:#0f1419; border-radius:4px; overflow:hidden; margin:6px 0; }
  .prog > div { height:100%; background:var(--ok); width:0%; transition:width .2s; }
  .kv { display:grid; grid-template-columns:1fr auto; gap:4px 8px; font-size:12.5px; color:var(--mut); }
  .kv b { color:var(--txt); }
  .msg { font-size:12.5px; color:#9ecbff; background:#122030; border:1px solid #24405c; padding:8px 10px; border-radius:7px; margin-bottom:10px; line-height:1.45; }
  @media (max-width:1080px){ .page.active{ grid-template-columns:1fr; } }
</style>
</head>
<body>
<header>
  <div class="brand">
    <span>FPGA 双目视觉 Studio</span>
    <span id="b_net" class="badge">等待网口...</span>
    <span id="b_ack" class="badge">FPGA: 片上模式</span>
    <span id="b_fpga" class="badge">inv=--%</span>
  </div>
  <div class="row" style="margin:0">
    <button id="btn_rec" onclick="toggleRec()">● 开始录制</button>
    <button onclick="api('/api/snap',{})">保存快照</button>
    <button class="err" onclick="shutdownApp()">安全退出</button>
  </div>
</header>

<div class="tabs">
  <div class="tab active" onclick="switchTab(0)">1. 自动标定 & 下发 FPGA</div>
  <div class="tab" onclick="switchTab(1)">2. 实时深度验证 (自动套用标定)</div>
  <div class="tab" onclick="switchTab(2)">3. 录制与离线回放</div>
</div>

<main>
  <!-- TAB 1: 自动标定与下发 FPGA -->
  <section id="p0" class="page active">
    <div class="grid2">
      <div class="cambox"><div class="camtitle" id="t_cl">左目</div><img id="img_cl"></div>
      <div class="cambox"><div class="camtitle" id="t_cr">右目</div><img id="img_cr"></div>
    </div>
    <div>
      <div class="card" style="margin-bottom:12px">
        <h3>一键自动标定</h3>
        <div id="cal_msg" class="msg">加载中...</div>
        <div class="prog"><div id="cal_bar"></div></div>
        <div class="row">
          <button class="pri" onclick="startCalib('feature')">无棋盘格自动标定</button>
          <button onclick="startCalib('chessboard')">棋盘格自动标定</button>
        </div>
        <div class="row">
          <button onclick="api('/api/calib/solve',{})">立即解算</button>
          <button onclick="api('/api/calib/stop',{})">停止</button>
          <button onclick="api('/api/calib/load_chessboard',{})">恢复棋盘格标定</button>
          <label style="font-size:12px;color:var(--mut)">棋盘:
            <input id="cb_c" type="number" value="10" style="width:48px">×<input id="cb_r" type="number" value="7" style="width:48px">
            <input id="cb_s" type="number" value="25" style="width:52px">mm
          </label>
        </div>
        <div id="cal_kv" class="kv"></div>
      </div>

      <div class="card" style="margin-bottom:12px">
        <h3>下发完整 3×3 标定矩阵到 FPGA (USB 串口)</h3>
        <div class="field">
          <label><span>BX72 USB 串口 (115200 bps)</span><b id="v_hmat">待加载</b></label>
          <select id="sel_port" style="width:100%"></select>
        </div>
        <div class="field">
          <label><span>附加垂直微调 dy (px)</span><b id="v_dy">0.00</b></label>
          <input id="s_dy" type="range" min="-16" max="16" step="0.25" value="0" oninput="v_dy.textContent=Number(this.value).toFixed(2)">
        </div>
        <div class="field">
          <label><span>附加滚转微调 droll (°)</span><b id="v_dr">0.00</b></label>
          <input id="s_dr" type="range" min="-4" max="4" step="0.05" value="0" oninput="v_dr.textContent=Number(this.value).toFixed(2)">
        </div>
        <div class="row">
          <label style="font-size:13px"><input id="c_swap" type="checkbox"> 交换左右目 (B=左, A=右)</label>
        </div>
        <div class="field">
          <label><span>FPGA 屏幕模式</span></label>
          <select id="sel_mode" style="width:100%">
            <option value="0">保持板载 KEY0</option>
            <option value="1">强制 M0 (原始 A+B)</option>
            <option value="2">强制 M1 (校正 A+B + 绿线)</option>
            <option value="3">强制 M2 (校正 A + 深度热力图)</option>
          </select>
        </div>
        <div class="row">
          <button class="ok" style="flex:1" onclick="pushFpga(true)">一键下发标定到 FPGA</button>
          <button onclick="pushFpga(false)">恢复片上模式</button>
        </div>
        <div id="push_info" style="font-size:12px;color:var(--mut)"></div>
      </div>

      <div class="card">
        <h3>预览视图设置</h3>
        <div class="row">
          <select id="sel_vsrc" onchange="setUi()" style="flex:1">
            <option value="rect">上位机校正后画面</option>
            <option value="fpga_rect">FPGA 内部 Rect A/B 回传</option>
            <option value="raw">原始未校正 Raw A/B</option>
          </select>
          <label style="font-size:13px"><input id="c_lines" type="checkbox" checked onchange="setUi()"> 绿极线</label>
        </div>
      </div>
    </div>
  </section>

  <!-- TAB 2: 深度算法验证 -->
  <section id="p1" class="page">
    <div class="grid2">
      <div class="cambox"><div class="camtitle">校正左图 (已套用标定)</div><img id="img_rl"></div>
      <div class="cambox"><div class="camtitle">校正右图 (已套用标定)</div><img id="img_rr"></div>
      <div class="cambox"><div class="camtitle" id="t_fd">FPGA 实时深度图</div><img id="img_fd"></div>
      <div class="cambox"><div class="camtitle" id="t_pd">Mac Python 深度图</div><img id="img_pd"></div>
    </div>
    <div>
      <div class="card">
        <h3>深度算法参数（自动使用标定结果）</h3>
        <div class="field">
          <label><span>Python 匹配算法</span></label>
          <select id="d_algo" style="width:100%" onchange="setDepth()">
            <option value="sgbm">OpenCV 彩色 8 路径 SGBM-HH (精细)</option>
            <option value="census">Python 5×5 Census + 5×5 Box (FPGA 同构)</option>
          </select>
        </div>
        <div class="field">
          <label><span>输入图像校正源</span></label>
          <select id="d_src" style="width:100%" onchange="setDepth()">
            <option value="calib">上位机完整标定 (自动加载)</option>
            <option value="fpga_rigid">FPGA 刚体模型 (dy + droll)</option>
            <option value="raw">未校正 Raw A/B</option>
          </select>
        </div>
        <div class="field">
          <label><span>最大视差 numDisparities</span><b id="v_nd">128</b></label>
          <select id="d_nd" style="width:100%" onchange="v_nd.textContent=this.value;setDepth()">
            <option value="64">64</option><option value="96">96</option><option value="128" selected>128</option><option value="160">160</option>
          </select>
        </div>
        <div class="field">
          <label><span>匹配窗口 blockSize</span><b id="v_bs">3</b></label>
          <input id="d_bs" type="range" min="3" max="9" step="2" value="3" oninput="v_bs.textContent=this.value" onchange="setDepth()">
        </div>
        <div class="field">
          <label><span>唯一性阈值 uniqueness</span><b id="v_uq">6</b></label>
          <input id="d_uq" type="range" min="0" max="30" step="1" value="6" oninput="v_uq.textContent=this.value" onchange="setDepth()">
        </div>
        <div class="field">
          <label><span>散斑去噪 speckle</span><b id="v_sp">30</b></label>
          <input id="d_sp" type="range" min="0" max="150" step="10" value="30" oninput="v_sp.textContent=this.value" onchange="setDepth()">
        </div>
        <div id="d_kv" class="kv" style="margin-top:12px"></div>
      </div>
    </div>
  </section>

  <!-- TAB 3: 录制与回放 -->
  <section id="p2" class="page">
    <div class="card">
      <h3>离线回放已录制的双目视频</h3>
      <div class="row">
        <select id="sel_rep" style="flex:1"></select>
        <button class="pri" onclick="startReplay()">加载回放</button>
        <button onclick="api('/api/replay',{dir:''})">切回实时网口</button>
      </div>
      <div id="rep_info" class="msg">当前为实时网口模式。点击顶部「● 开始录制」可保存无损双目 PNG 序列，方便反复调试算法。</div>
    </div>
    <div class="card">
      <h3>说明</h3>
      <p style="font-size:13px;color:var(--mut);line-height:1.6">
        1. 点击右上角「安全退出」可立即关闭本程序并释放 UDP 端口，不会卡死。<br>
        2. 标定完成后会自动保存至 <code>calibration/eth_auto_calib.json</code> 并自动下发至 FPGA。<br>
        3. 切换到「2. 实时深度验证」即可直接基于刚完成的标定结果对比 FPGA 与 Python 深度图。
      </p>
    </div>
  </section>
</main>

<script>
let curTab = 0, sliderDirty = false, alive = true;
function switchTab(i){
  curTab = i;
  document.querySelectorAll('.tab').forEach((el,idx)=>el.classList.toggle('active', idx===i));
  document.querySelectorAll('.page').forEach((el,idx)=>el.classList.toggle('active', idx===i));
}
async function api(url, body){
  const r = await fetch(url, {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(body)});
  return r.json();
}
function startCalib(mode){
  api('/api/calib/start', {mode, cols:+cb_c.value, rows:+cb_r.value, square_mm:+cb_s.value});
}
function pushFpga(en){
  sliderDirty = false;
  api('/api/fpga/push', {
    host_cal_en: en, dy_px: +s_dy.value, droll_deg: +s_dr.value,
    swap_lr: c_swap.checked, disp_mode: +sel_mode.value,
    serial_port: sel_port.value
  });
}
function setUi(){ api('/api/ui', {show_lines: c_lines.checked, view_src: sel_vsrc.value}); }
function setDepth(){
  api('/api/depth', {
    algo: d_algo.value, rect_src: d_src.value, num_disp: +d_nd.value,
    block_size: +d_bs.value, uniqueness: +d_uq.value, speckle: +d_sp.value
  });
}
function toggleRec(){ api('/api/rec/toggle', {}); }
function startReplay(){ if(sel_rep.value) api('/api/replay', {dir: sel_rep.value}); }
async function shutdownApp(){
  alive = false;
  try { await api('/api/shutdown', {}); } catch(e){}
  document.body.innerHTML = '<div style="padding:40px;text-align:center;font-size:18px">服务已安全退出，可直接关闭此标签页。</div>';
}
s_dy.addEventListener('mousedown', ()=>sliderDirty=true);
s_dr.addEventListener('mousedown', ()=>sliderDirty=true);
c_swap.addEventListener('change', ()=>sliderDirty=true);

async function pollStatus(){
  if(!alive) return;
  try{
    const s = await (await fetch('/api/status')).json();
    b_net.textContent = s.replay.active ? `离线回放: ${s.replay.dir}` : `网口 ${s.fps} FPS | Raw:${s.rows[3]}/${s.rows[4]}`;
    b_net.className = 'badge ' + ((s.fps > 0 || s.replay.active) ? 'ok' : 'warn');
    b_ack.textContent = s.fpga_host_ack.enabled ? `FPGA 已同步上位机标定 (swap=${s.fpga_host_ack.swap_lr})` : 'FPGA: 片上自动模式';
    b_ack.className = 'badge ' + (s.fpga_host_ack.enabled ? 'ok' : '');
    b_fpga.textContent = `FPGA M${s.fpga.disp_mode} | lock=${s.fpga.cal_locked} | dy=${s.fpga.cal_dy_px}px | inv=${s.fpga.invalid_pct}%`;
    btn_rec.textContent = s.rec.active ? `■ 停止录制 (${s.rec.count}帧)` : '● 开始录制';
    btn_rec.className = s.rec.active ? 'err' : '';

    cal_msg.textContent = s.calib.msg;
    const pct = s.calib.target > 0 ? Math.min(100, s.calib.progress * 100 / s.calib.target) : 0;
    cal_bar.style.width = (s.calib.mode === 'idle' && s.calib.has_calib ? 100 : pct) + '%';

    if(s.calib.summary){
      const m = s.calib.summary;
      cal_kv.innerHTML = `
        <span>标定模式</span><b>${m.mode||'-'}</b>
        <span>左右方向 swap_lr</span><b>${m.swap_lr ? 'B=左, A=右 (已交换)' : 'A=左, B=右'}</b>
        <span>极线 RMS (前 → 后)</span><b>${m.rms_dy_before_px??'-'}px → ${m.rms_dy_homography_after_px??'-'}px</b>
        <span>中位视差 dx</span><b>${m.dx_median_px??'-'} px</b>
        <span>基线 / 夹角</span><b>${m.baseline_mm??'-'} mm / ${m.rot_deg??'-'}°</b>`;
    }
    if(!sliderDirty){
      s_dy.value = s.fpga_params.dy_px; v_dy.textContent = Number(s.fpga_params.dy_px).toFixed(2);
      s_dr.value = s.fpga_params.droll_deg; v_dr.textContent = Number(s.fpga_params.droll_deg).toFixed(2);
      c_swap.checked = s.fpga_params.swap_lr;
    }
    push_info.textContent = s.fpga_params.last_push;
    v_hmat.textContent = s.fpga_params.has_full_homography ? '完整双3×3矩阵就绪' : '仅刚体微调';
    const curPort = sel_port.value || s.fpga_params.serial_port || '';
    const ports = s.fpga_params.serial_ports || [];
    const optHtml = ports.length
      ? ports.map(p=>`<option value="${p}">${p}</option>`).join('')
      : '<option value="">未检测到 USB 串口</option>';
    if(sel_port.innerHTML !== optHtml) sel_port.innerHTML = optHtml;
    if(curPort && ports.includes(curPort)) sel_port.value = curPort;
    t_pd.textContent = `Mac Python 深度图 | 有效率 ${s.depth.stats.pc_valid}% | 中位视差 ${s.depth.stats.pc_med}px`;
    t_fd.textContent = `FPGA 实时深度图 | 无效点 ${s.fpga.invalid_pct}%`;
    d_kv.innerHTML = `
      <span>Python 有效率</span><b>${s.depth.stats.pc_valid}%</b>
      <span>Python 中位视差</span><b>${s.depth.stats.pc_med} px</b>
      <span>FPGA 无效点比例</span><b>${s.fpga.invalid_pct}%</b>`;

    const curOpt = sel_rep.value;
    sel_rep.innerHTML = s.replay.list.map(d=>`<option value="${d}">${d}</option>`).join('');
    if(curOpt) sel_rep.value = curOpt;
    rep_info.textContent = s.replay.active ? `正在离线回放: captures/${s.replay.dir}` : '当前为实时网口模式。';
  }catch(e){}
  setTimeout(pollStatus, 450);
}

function pollImages(){
  if(!alive) return;
  const ts = Date.now();
  if(curTab === 0){
    img_cl.src = '/img/cal_l?t=' + ts;
    img_cr.src = '/img/cal_r?t=' + ts;
  } else if(curTab === 1){
    img_rl.src = '/img/rect_l?t=' + ts;
    img_rr.src = '/img/rect_r?t=' + ts;
    img_fd.src = '/img/fpga_depth?t=' + ts;
    img_pd.src = '/img/pc_depth?t=' + ts;
  }
  setTimeout(pollImages, 200);
}
pollStatus();
pollImages();
</script>
</body>
</html>
"""


def make_handler(eng: StereoStudioEngine, server_ref: list):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def _send_json(self, obj, code=200):
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            path = urlparse(self.path).path
            if path == "/" or path == "/index.html":
                raw = HTML_PAGE.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
            elif path == "/api/status":
                self._send_json(eng.get_status_dict())
            elif path.startswith("/img/"):
                key = path[5:]
                with eng.lock:
                    jpg = eng.jpegs.get(key)
                if jpg:
                    self.send_response(200)
                    self.send_header("Content-Type", "image/jpeg")
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Content-Length", str(len(jpg)))
                    self.end_headers()
                    self.wfile.write(jpg)
                else:
                    self.send_response(204)
                    self.end_headers()
            else:
                self.send_response(404)
                self.end_headers()

        def do_POST(self):
            path = urlparse(self.path).path
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8")) if length > 0 else {}

            if path == "/api/calib/start":
                eng.start_calib(
                    body.get("mode", "feature"),
                    body.get("cols", 10), body.get("rows", 7), body.get("square_mm", 25.0)
                )
                self._send_json({"ok": True})
            elif path == "/api/calib/stop":
                with eng.lock:
                    eng.calib_mode = "idle"
                    eng.calib_msg = "已停止标定"
                self._send_json({"ok": True})
            elif path == "/api/calib/solve":
                ok, msg = eng.solve_calib_now()
                self._send_json({"ok": ok, "msg": msg})
            elif path == "/api/calib/load_chessboard":
                with eng.lock:
                    ok = eng._load_existing_calib(prefer_chessboard=True)
                if ok:
                    eng.push_to_fpga(host_cal_en=True)
                self._send_json({"ok": ok, "msg": eng.calib_msg})
            elif path == "/api/fpga/push":
                info = eng.push_to_fpga(
                    host_cal_en=body.get("host_cal_en", True),
                    dy_px=body.get("dy_px"),
                    droll_deg=body.get("droll_deg"),
                    swap_lr=body.get("swap_lr"),
                    disp_mode=body.get("disp_mode"),
                    serial_port=body.get("serial_port"),
                )
                self._send_json({"ok": True, "info": info})
            elif path == "/api/ui":
                with eng.lock:
                    eng.show_lines = bool(body.get("show_lines", True))
                    eng.view_src = body.get("view_src", "rect")
                self._send_json({"ok": True})
            elif path == "/api/depth":
                with eng.lock:
                    eng.depth_algo = body.get("algo", "sgbm")
                    eng.depth_rect_src = body.get("rect_src", "calib")
                    eng.num_disp = int(body.get("num_disp", 64))
                    eng.block_size = int(body.get("block_size", 5))
                    eng.uniqueness = int(body.get("uniqueness", 10))
                    eng.speckle = int(body.get("speckle", 50))
                self._send_json({"ok": True})
            elif path == "/api/rec/toggle":
                with eng.lock:
                    if eng.rec_dir is None:
                        d = os.path.join("captures", time.strftime("run_%Y%m%d_%H%M%S"))
                        os.makedirs(d, exist_ok=True)
                        eng.rec_dir = d
                        eng.rec_count = 0
                    else:
                        eng.rec_dir = None
                self._send_json({"ok": True})
            elif path == "/api/snap":
                d = os.path.join("captures", "snap_" + time.strftime("%Y%m%d_%H%M%S"))
                os.makedirs(d, exist_ok=True)
                with eng.lock:
                    for idx, name in ((3, "raw_a"), (4, "raw_b"), (0, "fpga_rect_a"), (1, "fpga_rect_b"), (2, "fpga_depth")):
                        if eng.frames[idx] is not None:
                            cv2.imwrite(os.path.join(d, f"{name}.png"), eng.frames[idx])
                self._send_json({"ok": True, "dir": d})
            elif path == "/api/replay":
                rd = body.get("dir", "")
                with eng.lock:
                    if rd:
                        full = os.path.join("captures", rd)
                        eng.replay_dir = full
                        eng._replay_files = sorted(glob.glob(os.path.join(full, "raw_a_*.png")))
                        eng._replay_idx = 0
                    else:
                        eng.replay_dir = ""
                        eng._replay_files = []
                self._send_json({"ok": True})
            elif path == "/api/shutdown":
                self._send_json({"ok": True})
                eng.stop_evt.set()
                threading.Thread(target=lambda: (time.sleep(0.15), os._exit(0)), daemon=True).start()
            else:
                self._send_json({"ok": False}, 404)

    return Handler


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--http-port", type=int, default=8765)
    ap.add_argument("--udp-rx-port", type=int, default=UDP_RX_PORT)
    ap.add_argument("--udp-tx-port", type=int, default=UDP_TX_PORT)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()

    eng = StereoStudioEngine(args.udp_rx_port, args.udp_tx_port)
    srv_ref = []
    srv = ThreadingHTTPServer(("127.0.0.1", args.http_port), make_handler(eng, srv_ref))
    srv_ref.append(srv)

    url = f"http://127.0.0.1:{args.http_port}"
    print(f"FPGA 双目视觉 Studio 已启动: {url}")
    print("提示：点击页面右上角「安全退出」或在此按 Ctrl+C 可立即退出。")
    if not args.no_browser:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n正在安全退出...")
    finally:
        eng.stop_evt.set()
        srv.server_close()


if __name__ == "__main__":
    main()
