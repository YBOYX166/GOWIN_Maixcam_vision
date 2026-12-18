#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""用已知内参 f + 基线，从 SIFT 匹配估计外参，stereoRectify -> SGBM -> 深度。

内参来自 OS04D10 规格：2568x1448, 2.0um 像素, 镜头 3.05mm, V 51°；400x480 输出是中心裁宽，
所以 f = 240/tan(25.5°) ≈ 505 px（无畸变 D=0）。

用法: .venv-cv/bin/python tools/stereo_depth.py A.png B.png [--f 505] [--baseline 39]
"""
import argparse, os
import numpy as np
import cv2

W, H = 400, 480


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("left"); ap.add_argument("right")
    ap.add_argument("--f", type=float, default=505.0)
    ap.add_argument("--cx", type=float, default=W / 2.0)
    ap.add_argument("--cy", type=float, default=H / 2.0)
    ap.add_argument("--baseline", type=float, default=39.0)
    ap.add_argument("--ndisp", type=int, default=128)
    ap.add_argument("--out", default="/tmp/stereo_depth")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    L = cv2.imread(args.left); R = cv2.imread(args.right)
    gL = cv2.cvtColor(L, cv2.COLOR_BGR2GRAY); gR = cv2.cvtColor(R, cv2.COLOR_BGR2GRAY)
    K = np.array([[args.f, 0, args.cx], [0, args.f, args.cy], [0, 0, 1]], np.float64)
    D = np.zeros((1, 5), np.float64)

    sift = cv2.SIFT_create(nfeatures=4000)
    k1, d1 = sift.detectAndCompute(gL, None); k2, d2 = sift.detectAndCompute(gR, None)
    raw = cv2.BFMatcher().knnMatch(d1, d2, k=2)
    good = [m[0] for m in raw if len(m) == 2 and m[0].distance < 0.75 * m[1].distance]
    p1 = np.float32([k1[m.queryIdx].pt for m in good]); p2 = np.float32([k2[m.trainIdx].pt for m in good])
    E, mask = cv2.findEssentialMat(p1, p2, K, cv2.RANSAC, 0.999, 1.0)
    n, R, t, mask2 = cv2.recoverPose(E, p1, p2, K)
    t = t.ravel(); t /= np.linalg.norm(t)
    print("matches %d, E inliers %d, recoverPose %d" % (len(p1), int(mask.sum()), n))
    print("R (cam1->cam2):\n%s" % np.round(R, 4))
    print("t dir:", np.round(t, 4))
    ang = np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))
    print("相对旋转角: %.2f deg" % ang)

    T = (t * args.baseline).reshape(3, 1)
    R1, R2, P1, P2, Q, roi1, roi2 = cv2.stereoRectify(K, D, K, D, (W, H), R, T,
                                                      flags=cv2.CALIB_ZERO_DISPARITY, alpha=0)
    m1x, m1y = cv2.initUndistortRectifyMap(K, D, R1, P1, (W, H), cv2.CV_32FC1)
    m2x, m2y = cv2.initUndistortRectifyMap(K, D, R2, P2, (W, H), cv2.CV_32FC1)
    rL = cv2.remap(gL, m1x, m1y, cv2.INTER_LINEAR)
    rR = cv2.remap(gR, m2x, m2y, cv2.INTER_LINEAR)
    cv2.imwrite(os.path.join(args.out, "rect_left.png"), rL)
    cv2.imwrite(os.path.join(args.out, "rect_right.png"), rR)
    print("rectified fx=%.1f  baseline=%.1f mm" % (P1[0, 0], args.baseline))

    # 用校直后图像的特征匹配判断视差符号：dx = xL - xR，负说明左右顺序反了
    k1r, d1r = sift.detectAndCompute(rL, None)
    k2r, d2r = sift.detectAndCompute(rR, None)
    rawr = cv2.BFMatcher().knnMatch(d1r, d2r, k=2)
    goodr = [m[0] for m in rawr if len(m) == 2 and m[0].distance < 0.75 * m[1].distance]
    q1 = np.float32([k1r[m.queryIdx].pt for m in goodr])
    q2 = np.float32([k2r[m.trainIdx].pt for m in goodr])
    dxr = q1[:, 0] - q2[:, 0]
    dyr = q1[:, 1] - q2[:, 1]
    print("rect SIFT %d: dx med %.1f  dy med %.1f (std %.1f)" % (len(dxr), np.median(dxr), np.median(dyr), dyr.std()))
    if np.median(dxr) < 0:
        print("校直后视差为负，交换左右")
        rL, rR = rR, rL

    nd = ((args.ndisp + 15) // 16) * 16
    sgbm = cv2.StereoSGBM_create(0, nd, 5, P1=8 * 3 * 25, P2=32 * 3 * 25, uniquenessRatio=10,
                                 speckleWindowSize=100, speckleRange=32)
    d = sgbm.compute(rL, rR).astype(np.float32) / 16.0
    valid = d > 0.5
    f = P1[0, 0]
    Z = np.full_like(d, np.nan)
    Z[valid] = f * args.baseline / d[valid]
    print("disp valid %.1f%% median %.1f | Z median %.1f mm" % (100 * valid.mean(),
          np.median(d[valid]) if valid.any() else -1, np.nanmedian(Z) if valid.any() else -1))
    dn = np.clip(d, 0, nd)
    cv2.imwrite(os.path.join(args.out, "disparity.png"),
                cv2.applyColorMap((dn / nd * 255).astype(np.uint8), cv2.COLORMAP_JET))
    if valid.any():
        zv = np.clip(Z, 0, np.nanpercentile(Z, 95) * 1.2)
        zv = np.nan_to_num(zv, nan=0)
        vis = cv2.applyColorMap((255 - zv / (zv.max() + 1e-6) * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
        cv2.imwrite(os.path.join(args.out, "depth.png"), vis)
    np.save(os.path.join(args.out, "depth_mm.npy"), Z)
    print("out:", args.out)


if __name__ == "__main__":
    main()
