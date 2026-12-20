#!/usr/bin/env python3
"""
FPGA 千兆网口双目原始视频接收、录制与 Python 立体深度快速验证平台
用法:
  1) 实时接收 FPGA 原始视频流 (Raw A / Raw B + 可选 Rect A / Rect B / FPGA Depth):
     python3 tools/eth_raw_stereo_lab.py
  2) 离线回放已录制的帧序列，快速调参/验证新算法:
     python3 tools/eth_raw_stereo_lab.py --replay captures/run_YYYYMMDD_HHMMSS

窗口快捷键:
  1 : Raw A | Raw B（带 4 条绿极线，检查原始采集画面与对齐）
  2 : Python OpenCV SGBM（直接跑在 Raw A/B 上，自动测正反视差符号 + 上中下 dy）
  3 : Python 5x5 Census + SGBM 对比（支持自动加载 calibration/result.json 去畸变/校正）
  4 : 2x2 同屏对比（Raw A / Raw B / FPGA Depth / Python SGBM）
  c : 切换是否对 Raw A/B 套用 calibration/result.json 标定校正
  f : 切换左右交换 (A=L,B=R <-> B=L,A=R)
  r : 开始/停止录制无损 PNG 帧序列到 captures/run_.../
  s : 保存当前单帧全套截图
  q : 退出
"""
import argparse
import glob
import json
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


def load_calib_maps(calib_path: str):
    """优先加载 calibration/eth_auto_calib.json，其次 calibration/result.json，返回统一校正函数 (raw_a, raw_b) -> (rect_a, rect_b, auto_swap)"""
    candidates = [calib_path] if calib_path else []
    for c in ("calibration/eth_auto_calib.json", "calibration/result.json"):
        if c not in candidates:
            candidates.append(c)
    chosen = next((c for c in candidates if c and os.path.exists(c)), None)
    if not chosen:
        return None
    with open(chosen, "r") as f:
        d = json.load(f)
    try:
        auto_swap = bool(d.get("swap_lr", False))
        if "H_A" in d and "H_B" in d and "K_A" not in d:
            H1 = np.array(d["H_A"], dtype=np.float64)
            H2 = np.array(d["H_B"], dtype=np.float64)
            return (lambda a, b: (cv2.warpPerspective(a, H1, (W, H)), cv2.warpPerspective(b, H2, (W, H))), auto_swap, chosen)
        K1 = np.array(d["K_A"], dtype=np.float64)
        D1 = np.array(d["D_A"], dtype=np.float64)
        K2 = np.array(d["K_B"], dtype=np.float64)
        D2 = np.array(d["D_B"], dtype=np.float64)
        R = np.array(d["R"], dtype=np.float64)
        T = np.array(d["T_mm"], dtype=np.float64).reshape(3, 1)
        if "swap_lr" not in d:
            auto_swap = bool(T[0, 0] > 0.0)
        R1, R2, P1, P2, _, _, _ = cv2.stereoRectify(K1, D1, K2, D2, (W, H), R, T, alpha=0)
        m1x, m1y = cv2.initUndistortRectifyMap(K1, D1, R1, P1, (W, H), cv2.CV_32FC1)
        m2x, m2y = cv2.initUndistortRectifyMap(K2, D2, R2, P2, (W, H), cv2.CV_32FC1)
        return (lambda a, b: (cv2.remap(a, m1x, m1y, cv2.INTER_LINEAR), cv2.remap(b, m2x, m2y, cv2.INTER_LINEAR)), auto_swap, chosen)
    except Exception as e:
        print(f"[WARN] 无法解析标定文件 {chosen}: {e}")
        return None


def compute_epipolar_stats(ga: np.ndarray, gb: np.ndarray) -> dict:
    orb = cv2.ORB_create(nfeatures=600)
    kpa, desa = orb.detectAndCompute(ga, None)
    kpb, desb = orb.detectAndCompute(gb, None)
    bands = {"top": [], "mid": [], "bot": []}
    dxs = []
    if desa is not None and desb is not None and len(kpa) >= 8 and len(kpb) >= 8:
        bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        for m in sorted(bf.match(desa, desb), key=lambda m: m.distance)[:180]:
            if m.distance > 48:
                continue
            xa, ya = kpa[m.queryIdx].pt
            xb, yb = kpb[m.trainIdx].pt
            dy, dx = yb - ya, xa - xb
            if abs(dy) <= 40 and abs(dx) <= 160:
                dxs.append(dx)
                if 30 <= ya < 160:
                    bands["top"].append(dy)
                elif 160 <= ya < 320:
                    bands["mid"].append(dy)
                elif 320 <= ya < 450:
                    bands["bot"].append(dy)

    def fmt(arr):
        return f"{np.median(arr):+.1f}px" if len(arr) >= 3 else "n/a"

    return dict(
        top=fmt(bands["top"]),
        mid=fmt(bands["mid"]),
        bot=fmt(bands["bot"]),
        dx_med=float(np.median(dxs)) if len(dxs) >= 5 else float("nan"),
        dx_p10=float(np.percentile(dxs, 10)) if len(dxs) >= 5 else float("nan"),
        dx_p90=float(np.percentile(dxs, 90)) if len(dxs) >= 5 else float("nan"),
        n=len(dxs),
    )


def compute_sgbm(gl: np.ndarray, gr: np.ndarray, num_disp: int = 64):
    sgbm = cv2.StereoSGBM_create(
        minDisparity=0,
        numDisparities=num_disp,
        blockSize=5,
        P1=8 * 5 * 5,
        P2=32 * 5 * 5,
        disp12MaxDiff=2,
        uniquenessRatio=10,
        speckleWindowSize=50,
        speckleRange=2,
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
    )
    disp = sgbm.compute(gl, gr).astype(np.float32) / 16.0
    roi = disp[20:H - 20, num_disp:W - 16]
    valid_pct = float((roi > 1.0).mean() * 100.0)
    med = float(np.median(roi[roi > 1.0])) if (roi > 1.0).any() else 0.0
    vis = np.clip(disp * (255.0 / (num_disp - 1)), 0, 255).astype(np.uint8)
    color = cv2.applyColorMap(vis, cv2.COLORMAP_TURBO)
    color[disp <= 0.5] = (0, 0, 0)
    return disp, color, valid_pct, med


def compute_census_5x5_wta(gl: np.ndarray, gr: np.ndarray, num_disp: int = 64):
    """快速向量化 5x5 16-bit Census + 5x5 Box 聚合（与 FPGA 逻辑同构，便于快速验证代价质量）"""
    # 16 个对称采样点 (dy, dx)，与 stereo_depth_eng.v 一致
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

    cl = census16(gl)
    cr = census16(gr)
    # popcount LUT for 16-bit
    lut = np.array([bin(i).count("1") for i in range(65536)], dtype=np.uint8)
    best_cost = np.full((H, W), 1e9, dtype=np.float32)
    second_cost = np.full((H, W), 1e9, dtype=np.float32)
    best_d = np.zeros((H, W), dtype=np.uint8)

    for d in range(num_disp):
        if d == 0:
            xor_v = cl ^ cr
        else:
            xor_v = np.zeros_like(cl)
            xor_v[:, d:] = cl[:, d:] ^ cr[:, :-d]
        ham = lut[xor_v].astype(np.float32)
        agg = cv2.boxFilter(ham, -1, (5, 5), normalize=False)
        if d > 0:
            agg[:, :d] = 1e6
        better = agg < best_cost
        second_cost = np.where(better, best_cost, np.minimum(second_cost, agg))
        best_cost = np.where(better, agg, best_cost)
        best_d = np.where(better, d, best_d)

    # 简单唯一性过滤 + 3x3 中值
    uniq_ok = (second_cost - best_cost) >= (best_cost * 0.08 + 1.0)
    disp = np.where(uniq_ok & (best_d > 0), best_d, 0).astype(np.uint8)
    disp = cv2.medianBlur(disp, 3)
    roi = disp[20:H - 20, num_disp:W - 16]
    valid_pct = float((roi > 0).mean() * 100.0)
    vis = np.clip(disp.astype(np.float32) * (255.0 / (num_disp - 1)), 0, 255).astype(np.uint8)
    color = cv2.applyColorMap(vis, cv2.COLORMAP_TURBO)
    color[disp == 0] = (0, 0, 0)
    return disp, color, valid_pct


def draw_epipolar_lines(img: np.ndarray) -> np.ndarray:
    out = img.copy()
    for y in (96, 192, 288, 384):
        cv2.line(out, (0, y), (W - 1, y), (0, 255, 0), 1)
    return out


def render_view(mode, raw_a, raw_b, fpga_d, use_calib, calib_maps, swap_lr, info_line):
    ia, ib = raw_a, raw_b
    if use_calib and calib_maps is not None:
        rect_fn, _, _ = calib_maps
        ia, ib = rect_fn(raw_a, raw_b)

    gl_src, gr_src = (ib, ia) if swap_lr else (ia, ib)
    gl = cv2.cvtColor(gl_src, cv2.COLOR_BGR2GRAY)
    gr = cv2.cvtColor(gr_src, cv2.COLOR_BGR2GRAY)
    lr_tag = "B=L,A=R" if swap_lr else "A=L,B=R"
    cal_tag = "+Calib" if (use_calib and calib_maps is not None) else "Raw"

    if mode == 1:
        a_v = draw_epipolar_lines(ia)
        b_v = draw_epipolar_lines(ib)
        cv2.putText(a_v, f"Raw A ({cal_tag}) | {info_line}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 255), 1)
        cv2.putText(b_v, "Raw B | keys: 1=Raw 2=SGBM 3=Census 4=2x2 r=Rec s=Snap", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 255, 255), 1)
        return np.hstack([a_v, b_v]), None

    ep = compute_epipolar_stats(gl, gr)
    _, sgbm_col, val_pct, med_d = compute_sgbm(gl, gr, 64)

    if mode == 2:
        # 自动再测反序，方便一眼发现相机是否左右接反
        _, _, val_rev, _ = compute_sgbm(gr, gl, 64)
        a_v = draw_epipolar_lines(gl_src)
        cv2.putText(a_v, f"Left ({lr_tag} {cal_tag}) dy T:{ep['top']} M:{ep['mid']} B:{ep['bot']}",
                    (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1)
        cv2.putText(sgbm_col, f"PC SGBM ({lr_tag}) valid={val_pct:.0f}% (rev={val_rev:.0f}%) med={med_d:.1f}",
                    (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)
        cv2.putText(sgbm_col, f"dx_med={ep['dx_med']:+.1f} [{ep['dx_p10']:+.0f}..{ep['dx_p90']:+.0f}] | f=swap c=calib",
                    (8, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1)
        return np.hstack([a_v, sgbm_col]), ep

    if mode == 3:
        _, cen_col, cen_val = compute_census_5x5_wta(gl, gr, 64)
        cv2.putText(cen_col, f"Python 5x5 Census+Box ({lr_tag} {cal_tag}) valid={cen_val:.0f}%",
                    (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)
        cv2.putText(sgbm_col, f"Python OpenCV SGBM valid={val_pct:.0f}% med={med_d:.1f}",
                    (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)
        return np.hstack([cen_col, sgbm_col]), ep

    # mode == 4: 2x2 compare
    a_v = draw_epipolar_lines(ia)
    b_v = draw_epipolar_lines(ib)
    d_v = fpga_d.copy() if fpga_d is not None else np.zeros((H, W, 3), dtype=np.uint8)
    cv2.putText(a_v, f"Raw A ({cal_tag}) {info_line}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
    cv2.putText(b_v, f"Raw B | dy T:{ep['top']} M:{ep['mid']} B:{ep['bot']}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1)
    cv2.putText(d_v, "FPGA Depth (DDR3)", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1)
    cv2.putText(sgbm_col, f"PC SGBM ({lr_tag}) valid={val_pct:.0f}% dx={ep['dx_med']:+.1f}",
                (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)
    return np.vstack([np.hstack([a_v, b_v]), np.hstack([d_v, sgbm_col])]), ep


def run_replay(replay_dir: str, calib_maps):
    fa = sorted(glob.glob(os.path.join(replay_dir, "raw_a_*.png")))
    if not fa:
        print(f"[ERROR] 在 {replay_dir} 中找不到 raw_a_*.png")
        return
    print(f"离线回放 {len(fa)} 帧 ({replay_dir})：空格暂停，n/p 切帧，1/2/3/4 切算法，c 标定，f 换左右，q 退出")
    idx, mode, use_calib, swap_lr, paused = 0, 2, False, False, False
    while True:
        pa = fa[idx]
        pb = pa.replace("raw_a_", "raw_b_")
        pd = pa.replace("raw_a_", "fpga_d_")
        raw_a = cv2.imread(pa)
        raw_b = cv2.imread(pb)
        fpga_d = cv2.imread(pd) if os.path.exists(pd) else None
        vis, _ = render_view(mode, raw_a, raw_b, fpga_d, use_calib, calib_maps, swap_lr, f"frame {idx+1}/{len(fa)}")
        cv2.imshow("FPGA Raw Stereo Lab (Replay)", vis)
        k = cv2.waitKey(30 if paused else 250) & 0xFF
        if k == ord("q"):
            break
        elif k in (ord("1"), ord("2"), ord("3"), ord("4")):
            mode = int(chr(k))
        elif k == ord("c"):
            use_calib = not use_calib
        elif k == ord("f"):
            swap_lr = not swap_lr
        elif k == ord(" "):
            paused = not paused
        elif k == ord("n"):
            idx = (idx + 1) % len(fa)
        elif k == ord("p"):
            idx = (idx - 1) % len(fa)
        elif not paused:
            idx = (idx + 1) % len(fa)
    cv2.destroyAllWindows()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=PORT)
    ap.add_argument("--calib", default="calibration/eth_auto_calib.json")
    ap.add_argument("--replay", default="", help="离线回放录制目录")
    ap.add_argument("--out", default="captures", help="录制/截图保存根目录")
    args = ap.parse_args()

    if not HAS_CV2:
        print("[ERROR] 请先安装依赖: pip3 install opencv-python numpy")
        return

    calib_maps = load_calib_maps(args.calib)
    if calib_maps is not None:
        print(f"[INFO] 已加载标定文件 {calib_maps[2]} (建议 swap_lr={calib_maps[1]}，按 c 开关校正，按 f 换左右)")

    if args.replay:
        run_replay(args.replay, calib_maps)
        return

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 * 1024 * 1024)
    sock.bind(("0.0.0.0", args.port))
    sock.settimeout(0.03)

    print(f"监听 UDP 0.0.0.0:{args.port}，等待 FPGA 原始视频流 (Raw A=sid3, Raw B=sid4)...")
    print("快捷键: 1=原始双目  2=Python SGBM  3=Python Census对比  4=2x2全对比  c=标定开关  f=左右互换  r=录制  s=单帧保存  q=退出")

    bufs = [np.zeros((H, W), dtype=np.uint16) for _ in range(5)]
    masks = [np.zeros(H, dtype=bool) for _ in range(5)]
    last_fid = -1
    mode = 1
    use_calib = False
    swap_lr = False
    rec_dir = None
    rec_idx = 0
    last_rec_fid = -1
    last_draw = 0.0
    fps_cnt = 0
    fps_t0 = time.time()
    fps_val = 0.0

    while True:
        t0 = time.time()
        while time.time() - t0 < 0.04:
            try:
                data, _ = sock.recvfrom(2048)
            except socket.timeout:
                break
            if len(data) == 816 and data[:4] == b"MAXI":
                fid, sid, flg, row_y, w, st = struct.unpack("!HBBHHI", data[4:16])
                if sid < 5 and row_y < H and w == W:
                    if fid != last_fid and sid == 3 and row_y == 0:
                        last_fid = fid
                        fps_cnt += 1
                        for m in masks:
                            m[:] = False
                    bufs[sid][row_y, :] = np.frombuffer(data[16:816], dtype="<u2")
                    masks[sid][row_y] = True

        now = time.time()
        if now - fps_t0 >= 2.0:
            fps_val = fps_cnt / (now - fps_t0)
            fps_cnt = 0
            fps_t0 = now

        c_ra, c_rb = int(masks[3].sum()), int(masks[4].sum())
        c_d = int(masks[2].sum())

        if c_ra >= 400 and c_rb >= 400 and (now - last_draw >= 0.25):
            last_draw = now
            raw_a = rgb565_to_bgr(bufs[3])
            raw_b = rgb565_to_bgr(bufs[4])
            fpga_d = rgb565_to_bgr(bufs[2]) if c_d >= 400 else None

            if rec_dir is not None and last_fid != last_rec_fid and c_ra >= 470 and c_rb >= 470:
                last_rec_fid = last_fid
                rec_idx += 1
                cv2.imwrite(os.path.join(rec_dir, f"raw_a_{rec_idx:04d}.png"), raw_a)
                cv2.imwrite(os.path.join(rec_dir, f"raw_b_{rec_idx:04d}.png"), raw_b)
                if fpga_d is not None:
                    cv2.imwrite(os.path.join(rec_dir, f"fpga_d_{rec_idx:04d}.png"), fpga_d)
                if rec_idx % 5 == 0:
                    print(f"[录制中] 已保存 {rec_idx} 帧 -> {rec_dir}")

            rec_tag = f"REC:{rec_idx}" if rec_dir else ""
            info = f"fid={last_fid} {fps_val:.1f}fps rows={c_ra}/{c_rb} {rec_tag}"
            vis, ep = render_view(mode, raw_a, raw_b, fpga_d, use_calib, calib_maps, swap_lr, info)
            if ep is not None:
                print(f"[{info}] dy(T/M/B)={ep['top']}/{ep['mid']}/{ep['bot']} dx_med={ep['dx_med']:+.1f}px [{ep['dx_p10']:+.0f}..{ep['dx_p90']:+.0f}]")
            cv2.imshow("FPGA Raw Stereo Lab", vis)

        k = cv2.waitKey(10) & 0xFF
        if k == ord("q"):
            break
        elif k in (ord("1"), ord("2"), ord("3"), ord("4")):
            mode = int(chr(k))
            print(f"[切换模式] mode={mode}")
        elif k == ord("c"):
            use_calib = not use_calib
            print(f"[标定校正] {'ON' if use_calib else 'OFF'}")
        elif k == ord("f"):
            swap_lr = not swap_lr
            print(f"[左右顺序] {'B=左, A=右' if swap_lr else 'A=左, B=右'}")
        elif k == ord("r"):
            if rec_dir is None:
                ts = time.strftime("%Y%m%d_%H%M%S")
                rec_dir = os.path.join(args.out, f"run_{ts}")
                os.makedirs(rec_dir, exist_ok=True)
                rec_idx = 0
                print(f"[开始录制] 保存目录: {rec_dir}")
            else:
                print(f"[停止录制] 共保存 {rec_idx} 帧 -> {rec_dir}")
                rec_dir = None
        elif k == ord("s") and c_ra >= 400 and c_rb >= 400:
            snap_dir = os.path.join(args.out, "snap")
            os.makedirs(snap_dir, exist_ok=True)
            cv2.imwrite(os.path.join(snap_dir, "raw_a.png"), rgb565_to_bgr(bufs[3]))
            cv2.imwrite(os.path.join(snap_dir, "raw_b.png"), rgb565_to_bgr(bufs[4]))
            if c_d >= 400:
                cv2.imwrite(os.path.join(snap_dir, "fpga_depth.png"), rgb565_to_bgr(bufs[2]))
            print(f"[已保存单帧] {snap_dir}/raw_a.png, raw_b.png")

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
