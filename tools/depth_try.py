#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""跳过标定，直接用一对左右图试深度（视差）估计。

流程（不需要内参/棋盘格）：
  1. SIFT 特征匹配 + ratio test
  2. findFundamentalMat (RANSAC) 求基础矩阵 F
  3. stereoRectifyUncalibrated(F) 得到两幅图的单应矩阵 H1/H2，把极线对齐到水平
  4. 对校正后的灰度图跑 StereoSGBM 得到视差图
  5. 可选：给 --hfov 和 --baseline（mm），用 f=(W/2)/tan(hfov/2) 把视差换算成深度 Z=f*B/d

用法：
  .venv-cv/bin/python tools/depth_try.py left.png right.png [--hfov 60] [--baseline 60] [--out /tmp]
"""
import argparse, os, sys
import numpy as np
import cv2


def match_features(g1, g2):
    sift = cv2.SIFT_create(nfeatures=4000)
    k1, d1 = sift.detectAndCompute(g1, None)
    k2, d2 = sift.detectAndCompute(g2, None)
    if d1 is None or d2 is None or len(k1) < 10 or len(k2) < 10:
        return None, None, 0
    bf = cv2.BFMatcher()
    raw = bf.knnMatch(d1, d2, k=2)
    good = []
    for m in raw:
        if len(m) == 2 and m[0].distance < 0.75 * m[1].distance:
            good.append(m[0])
    if len(good) < 20:
        return None, None, len(good)
    p1 = np.float32([k1[m.queryIdx].pt for m in good])
    p2 = np.float32([k2[m.trainIdx].pt for m in good])
    return p1, p2, len(good)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("left"); ap.add_argument("right")
    ap.add_argument("--out", default="/tmp/depth_try")
    ap.add_argument("--hfov", type=float, default=0, help="水平视场角（度），用于估 f；0=只出视差")
    ap.add_argument("--baseline", type=float, default=0, help="基线（mm），用于换算深度")
    ap.add_argument("--ndisp", type=int, default=64, help="视差搜索范围（16 的倍数）")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    L = cv2.imread(args.left)
    R = cv2.imread(args.right)
    if L is None or R is None:
        print("读图失败", args.left, args.right); sys.exit(1)
    if L.shape != R.shape:
        print("尺寸不一致", L.shape, R.shape); sys.exit(1)
    H, W = L.shape[:2]
    gL = cv2.cvtColor(L, cv2.COLOR_BGR2GRAY)
    gR = cv2.cvtColor(R, cv2.COLOR_BGR2GRAY)

    p1, p2, ngood = match_features(gL, gR)
    print("SIFT 匹配点数:", ngood)
    rect_ok = False
    if p1 is not None:
        F, inl = cv2.findFundamentalMat(p1, p2, cv2.FM_RANSAC, 2.0, 0.999)
        if F is not None and inl is not None and inl.sum() >= 30:
            print("F 内点数:", int(inl.sum()))
            ok, H1, H2 = cv2.stereoRectifyUncalibrated(p1, p2, F, (W, H), 5.0)
            if ok:
                gLw = cv2.warpPerspective(gL, H1, (W, H))
                gRw = cv2.warpPerspective(gR, H2, (W, H))
                rect_ok = True
                cv2.imwrite(os.path.join(args.out, "rect_left.png"), gLw)
                cv2.imwrite(os.path.join(args.out, "rect_right.png"), gRw)
                print("极线校正(H1/H2): OK")
    if not rect_ok:
        print("极线校正失败，直接用原图跑 SGBM（效果会差）")
        gLw, gRw = gL, gR

    # SGBM 只会找 x_left - x_right > 0 的视差；先看 SIFT 匹配的平均水平差，
    # 负数说明左右图顺序反了（或者校直把图像推到了另一边），交换左右再算
    if p1 is not None:
        dxm = float((p1[:, 0] - p2[:, 0]).mean())
        if dxm < 0:
            print("特征平均水平差 %.1f px < 0，交换左右再跑 SGBM" % dxm)
            gLw, gRw = gRw, gLw

    nd = ((args.ndisp + 15) // 16) * 16
    sgbm = cv2.StereoSGBM_create(minDisparity=0, numDisparities=nd, blockSize=5,
                                 P1=8 * 3 * 25, P2=32 * 3 * 25, uniquenessRatio=10,
                                 speckleWindowSize=100, speckleRange=32)
    disp = sgbm.compute(gLw, gRw).astype(np.float32) / 16.0
    # 极线校正偶尔会把图扭坏（合成数据/弱纹理），有效视差太少就退回原图直接 SGBM
    if rect_ok and (disp > 0.5).mean() < 0.10:
        print("校正后视差有效像素太少，退回原图 SGBM")
        disp = sgbm.compute(gL, gR).astype(np.float32) / 16.0
        gLw, gRw = gL, gR
    valid = disp > 0.5
    print("视差有效像素: %.1f%%  min=%.1f max=%.1f median=%.1f" %
          (100.0 * valid.mean(), disp[valid].min() if valid.any() else 0,
           disp[valid].max() if valid.any() else 0,
           np.median(disp[valid]) if valid.any() else 0))

    dn = np.clip(disp, 0, nd)
    vis = cv2.applyColorMap((dn / nd * 255).astype(np.uint8), cv2.COLORMAP_JET)
    cv2.imwrite(os.path.join(args.out, "disparity.png"), vis)
    cv2.imwrite(os.path.join(args.out, "disparity_raw16.png"), (np.clip(disp, 0, 255) * 16).astype(np.uint16))

    if args.hfov > 0 and args.baseline > 0:
        f = (W / 2.0) / np.tan(np.radians(args.hfov / 2.0))
        with np.errstate(divide="ignore", invalid="ignore"):
            Z = f * args.baseline / np.where(valid, disp, np.nan)
        print("f=%.1f px  基线=%.1f mm" % (f, args.baseline))
        if valid.any():
            print("深度: median=%.1f mm  p10=%.1f  p90=%.1f" %
                  (np.nanmedian(Z), np.nanpercentile(Z, 10), np.nanpercentile(Z, 90)))
            zv = np.clip(Z, 0, np.nanpercentile(Z, 95) * 1.5)
            zv = np.nan_to_num(zv, nan=0)
            dvis = cv2.applyColorMap((255 - (zv / (zv.max() + 1e-6) * 255)).astype(np.uint8), cv2.COLORMAP_TURBO)
            cv2.imwrite(os.path.join(args.out, "depth.png"), dvis)
    print("输出:", args.out)


if __name__ == "__main__":
    main()
