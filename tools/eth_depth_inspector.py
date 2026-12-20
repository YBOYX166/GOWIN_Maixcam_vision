#!/usr/bin/env python3
"""
FPGA 千兆网口实时双目深度诊断工具 (MAXI 图像流 + OpenCV SGBM 对比)
用法:
  python3 tools/eth_depth_inspector.py            # 实时 2x2 窗口 + 终端诊断
  python3 tools/eth_depth_inspector.py --headless # 无窗口模式，收满一帧自动保存并打印诊断
按键:
  s : 保存当前 Rect A / Rect B / FPGA Depth / PC SGBM 截图到 debug_snap/
  q : 退出
"""
import argparse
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
    """将 480x400 小端 uint16 RGB565 转为 BGR888"""
    r = ((u16 >> 11) & 0x1F).astype(np.uint8)
    g = ((u16 >> 5) & 0x3F).astype(np.uint8)
    b = (u16 & 0x1F).astype(np.uint8)
    r = (r << 3) | (r >> 2)
    g = (g << 2) | (g >> 4)
    b = (b << 3) | (b >> 2)
    return np.stack([b, g, r], axis=-1)


def decode_status(st: int) -> dict:
    cal_locked = (st >> 31) & 1
    disp_mode = (st >> 29) & 3
    proc_ready = (st >> 28) & 1
    cmap_sel = (st >> 26) & 3
    invalid_pct = (st >> 18) & 0xFF
    dy_raw = (st >> 10) & 0xFF
    cal_dy_px = dy_raw - 256 if dy_raw >= 128 else dy_raw
    dyl_raw = (st >> 5) & 0x1F
    dy_l = dyl_raw - 32 if dyl_raw >= 16 else dyl_raw
    dyr_raw = st & 0x1F
    dy_r = dyr_raw - 32 if dyr_raw >= 16 else dyr_raw
    return dict(
        cal_locked=cal_locked,
        disp_mode=disp_mode,
        proc_ready=proc_ready,
        cmap_sel=cmap_sel,
        invalid_pct=invalid_pct,
        cal_dy_px=cal_dy_px,
        dy_l=dy_l,
        dy_r=dy_r,
    )


def run_stereo_diag(img_a: np.ndarray, img_b: np.ndarray):
    """自动诊断极线垂直误差 (上/中/下)、左右视差符号 (+/-)、以及 PC OpenCV SGBM 参考深度"""
    ga = cv2.cvtColor(img_a, cv2.COLOR_BGR2GRAY)
    gb = cv2.cvtColor(img_b, cv2.COLOR_BGR2GRAY)

    # 1. 亮度/对比度统计
    luma_info = (float(ga.mean()), float(ga.std()), float(gb.mean()), float(gb.std()))

    # 2. ORB 特征匹配测上/中/下极线 dy 与水平视差 dx = xA - xB
    orb = cv2.ORB_create(nfeatures=800)
    kpa, desa = orb.detectAndCompute(ga, None)
    kpb, desb = orb.detectAndCompute(gb, None)
    bands = {"top": [], "mid": [], "bot": []}
    dxs_all = []
    if desa is not None and desb is not None and len(kpa) >= 10 and len(kpb) >= 10:
        bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        matches = sorted(bf.match(desa, desb), key=lambda m: m.distance)[:200]
        for m in matches:
            if m.distance > 48:
                continue
            xa, ya = kpa[m.queryIdx].pt
            xb, yb = kpb[m.trainIdx].pt
            dy = yb - ya
            dx = xa - xb
            if abs(dy) <= 40 and abs(dx) <= 160:
                dxs_all.append(dx)
                if 30 <= ya < 160:
                    bands["top"].append(dy)
                elif 160 <= ya < 320:
                    bands["mid"].append(dy)
                elif 320 <= ya < 450:
                    bands["bot"].append(dy)

    def med_str(arr):
        if len(arr) < 3:
            return f"n={len(arr)}"
        return f"{np.median(arr):+.1f}px(n={len(arr)})"

    epipolar = {
        "top": med_str(bands["top"]),
        "mid": med_str(bands["mid"]),
        "bot": med_str(bands["bot"]),
        "dx_med": float(np.median(dxs_all)) if len(dxs_all) >= 5 else float("nan"),
        "dx_p10": float(np.percentile(dxs_all, 10)) if len(dxs_all) >= 5 else float("nan"),
        "dx_p90": float(np.percentile(dxs_all, 90)) if len(dxs_all) >= 5 else float("nan"),
        "n_match": len(dxs_all),
    }

    # 3. 双向 OpenCV SGBM 对比：正序 (A=左, B=右 -> xB=xA-d) vs 反序 (B=左, A=右 -> xB=xA+d)
    sgbm = cv2.StereoSGBM_create(
        minDisparity=0,
        numDisparities=64,
        blockSize=5,
        P1=8 * 5 * 5,
        P2=32 * 5 * 5,
        disp12MaxDiff=2,
        uniquenessRatio=10,
        speckleWindowSize=50,
        speckleRange=2,
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
    )
    disp_ab = sgbm.compute(ga, gb).astype(np.float32) / 16.0
    disp_ba = sgbm.compute(gb, ga).astype(np.float32) / 16.0

    # 只统计重叠有效区域 (避开 64px 边界)
    roi_ab = disp_ab[20:H - 20, 64:W - 16]
    roi_ba = disp_ba[20:H - 20, 64:W - 16]
    val_ab = float((roi_ab > 1.0).mean() * 100.0)
    val_ba = float((roi_ba > 1.0).mean() * 100.0)
    med_ab = float(np.median(roi_ab[roi_ab > 1.0])) if (roi_ab > 1.0).any() else 0.0
    med_ba = float(np.median(roi_ba[roi_ba > 1.0])) if (roi_ba > 1.0).any() else 0.0

    best_is_ab = val_ab >= val_ba
    best_disp = disp_ab if best_is_ab else disp_ba
    best_label = "PC SGBM (A=L, B=R)" if best_is_ab else "PC SGBM (B=L, A=R SWAPPED!)"

    vis_u8 = np.clip(best_disp * (255.0 / 63.0), 0, 255).astype(np.uint8)
    pc_color = cv2.applyColorMap(vis_u8, cv2.COLORMAP_TURBO)
    pc_color[best_disp <= 0.5] = (0, 0, 0)

    return dict(
        luma=luma_info,
        epipolar=epipolar,
        val_ab=val_ab,
        med_ab=med_ab,
        val_ba=val_ba,
        med_ba=med_ba,
        best_is_ab=best_is_ab,
        best_label=best_label,
        pc_color=pc_color,
    )


def draw_panel(img_a, img_b, img_d, diag, st_info, loss_str):
    a_vis = img_a.copy()
    b_vis = img_b.copy()
    for y in (120, 240, 360):
        cv2.line(a_vis, (0, y), (W - 1, y), (0, 255, 0), 1)
        cv2.line(b_vis, (0, y), (W - 1, y), (0, 255, 0), 1)

    cv2.putText(a_vis, "Rect A (FPGA)", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    cv2.putText(b_vis, f"Rect B | dy T:{diag['epipolar']['top']} M:{diag['epipolar']['mid']} B:{diag['epipolar']['bot']}",
                (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1)

    d_vis = img_d.copy()
    cv2.putText(d_vis, f"FPGA Depth | inv={st_info['invalid_pct']}% lock={st_info['cal_locked']} dy={st_info['cal_dy_px']}px",
                (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (255, 255, 255), 1)

    pc_vis = diag["pc_color"].copy()
    cv2.putText(pc_vis, f"{diag['best_label']} | AB:{diag['val_ab']:.0f}% BA:{diag['val_ba']:.0f}%",
                (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (255, 255, 255), 1)
    cv2.putText(pc_vis, f"dx_med={diag['epipolar']['dx_med']:+.1f}px {loss_str}",
                (8, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (0, 255, 255), 1)

    top_row = np.hstack([a_vis, b_vis])
    bot_row = np.hstack([d_vis, pc_vis])
    return np.vstack([top_row, bot_row])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=PORT)
    ap.add_argument("--headless", action="store_true", help="无 GUI 模式：收满帧后自动保存并打印诊断")
    ap.add_argument("--out", default="debug_snap", help="截图输出目录")
    args = ap.parse_args()

    if not HAS_CV2:
        print("[ERROR] 需要安装 opencv-python 与 numpy: pip3 install opencv-python numpy")
        return

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 * 1024 * 1024)
    sock.bind(("0.0.0.0", args.port))
    sock.settimeout(0.05)

    print(f"监听 UDP 0.0.0.0:{args.port}，等待 FPGA MAXI 图像流...")
    print("提示：按 s 保存当前 4 图快照，按 q 退出。")

    bufs = [np.zeros((H, W), dtype=np.uint16) for _ in range(3)]
    row_mask = [np.zeros(H, dtype=bool) for _ in range(3)]
    last_fid = -1
    last_status = 0
    last_diag_t = 0.0
    last_diag = None
    saved_once = False
    pkt_maxi = 0
    pkt_max1 = 0

    while True:
        # 尽量一口气把内核缓冲里的行包读空，避免延迟
        t_drain = time.time()
        while time.time() - t_drain < 0.04:
            try:
                data, _ = sock.recvfrom(2048)
            except socket.timeout:
                break
            if len(data) == 816 and data[:4] == b"MAXI":
                fid, sid, flg, row_y, w, st = struct.unpack("!HBBHHI", data[4:16])
                if sid < 3 and row_y < H and w == W:
                    if fid != last_fid and sid == 0 and row_y == 0:
                        last_fid = fid
                        for m in row_mask:
                            m[:] = False
                    bufs[sid][row_y, :] = np.frombuffer(data[16:816], dtype="<u2")
                    row_mask[sid][row_y] = True
                    last_status = st
                    pkt_maxi += 1
            elif len(data) >= 16 and data[:4] == b"MAX1":
                _, st, _ = struct.unpack("!III", data[4:16])
                last_status = st
                pkt_max1 += 1

        now = time.time()
        c0, c1, c2 = int(row_mask[0].sum()), int(row_mask[1].sum()), int(row_mask[2].sum())

        if now - last_diag_t >= 0.8:
            last_diag_t = now
            if c0 < 400 or c1 < 400:
                print(f"[等待图像] MAXI={pkt_maxi} MAX1={pkt_max1} rows=(A:{c0}, B:{c1}, D:{c2})")
            else:
                img_a = rgb565_to_bgr(bufs[0])
                img_b = rgb565_to_bgr(bufs[1])
                img_d = rgb565_to_bgr(bufs[2])
                st_info = decode_status(last_status)
                diag = run_stereo_diag(img_a, img_b)
                last_diag = (img_a, img_b, img_d, diag, st_info)
                ep = diag["epipolar"]
                la, sa, lb, sb = diag["luma"]
                loss_str = f"rows={c0}/{c1}/{c2}"

                print(
                    f"[fid={last_fid}] {loss_str} | FPGA: lock={st_info['cal_locked']} dy={st_info['cal_dy_px']:+d}px "
                    f"(L={st_info['dy_l']:+d},R={st_info['dy_r']:+d}) inv={st_info['invalid_pct']}% | "
                    f"ORB dy(T/M/B)={ep['top']}/{ep['mid']}/{ep['bot']} dx_med={ep['dx_med']:+.1f}px "
                    f"[{ep['dx_p10']:+.0f}..{ep['dx_p90']:+.0f}] | "
                    f"SGBM valid: A=L:{diag['val_ab']:.1f}%(med={diag['med_ab']:.1f}) "
                    f"vs B=L:{diag['val_ba']:.1f}%(med={diag['med_ba']:.1f}) | "
                    f"Luma A={la:.0f}±{sa:.0f} B={lb:.0f}±{sb:.0f}"
                )

                panel = draw_panel(img_a, img_b, img_d, diag, st_info, loss_str)
                if args.headless:
                    if not saved_once and c0 >= 470 and c1 >= 470 and c2 >= 470:
                        os.makedirs(args.out, exist_ok=True)
                        cv2.imwrite(os.path.join(args.out, "rect_a.png"), img_a)
                        cv2.imwrite(os.path.join(args.out, "rect_b.png"), img_b)
                        cv2.imwrite(os.path.join(args.out, "fpga_depth.png"), img_d)
                        cv2.imwrite(os.path.join(args.out, "pc_sgbm.png"), diag["pc_color"])
                        cv2.imwrite(os.path.join(args.out, "panel_2x2.png"), panel)
                        print(f"[已保存快照] {args.out}/panel_2x2.png 等 5 张图")
                        saved_once = True
                        break
                else:
                    cv2.imshow("FPGA Stereo Depth Inspector (s=save, q=quit)", panel)

        if not args.headless:
            key = cv2.waitKey(10) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("s") and last_diag is not None:
                img_a, img_b, img_d, diag, st_info = last_diag
                os.makedirs(args.out, exist_ok=True)
                cv2.imwrite(os.path.join(args.out, "rect_a.png"), img_a)
                cv2.imwrite(os.path.join(args.out, "rect_b.png"), img_b)
                cv2.imwrite(os.path.join(args.out, "fpga_depth.png"), img_d)
                cv2.imwrite(os.path.join(args.out, "pc_sgbm.png"), diag["pc_color"])
                panel = draw_panel(img_a, img_b, img_d, diag, st_info, f"rows={c0}/{c1}/{c2}")
                cv2.imwrite(os.path.join(args.out, "panel_2x2.png"), panel)
                print(f"[已保存快照] {args.out}/panel_2x2.png 等 5 张图")

    if not args.headless:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
