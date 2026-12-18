#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""用标定结果跑深度：加载 calibration/result.json，对 captures/AB 里的一对做
stereoRectify -> remap -> SGBM -> Z = f_rect * baseline / d。
用法: .venv-cv/bin/python tools/depth_calib.py [--idx 1] [--ndisp 128] [--out depth_out]
"""
import argparse, glob, json, os
import numpy as np, cv2

HERE=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--idx",type=int,default=1)
    ap.add_argument("--ndisp",type=int,default=128)
    ap.add_argument("--out",default=os.path.join(HERE,"depth_out"))
    args=ap.parse_args()
    cal=json.load(open(os.path.join(HERE,'calibration/result.json')))
    KA=np.array(cal['K_A']); DA=np.array(cal['D_A']); KB=np.array(cal['K_B']); DB=np.array(cal['D_B'])
    R=np.array(cal['R']); T=np.array(cal['T_mm']).reshape(3,1)
    A=sorted(glob.glob(os.path.join(HERE,'captures/AB/A/*.jpg')))
    B=sorted(glob.glob(os.path.join(HERE,'captures/AB/B/*.jpg')))
    i=args.idx-1
    gA=cv2.imread(A[i],0); gB=cv2.imread(B[i],0)
    W,H=gA.shape[1],gA.shape[0]
    R1,R2,P1,P2,Q,roi1,roi2=cv2.stereoRectify(KA,DA,KB,DB,(W,H),R,T,flags=cv2.CALIB_ZERO_DISPARITY,alpha=0)
    m1=cv2.initUndistortRectifyMap(KA,DA,R1,P1,(W,H),cv2.CV_32FC1)
    m2=cv2.initUndistortRectifyMap(KB,DB,R2,P2,(W,H),cv2.CV_32FC1)
    rL=cv2.remap(gA,m1[0],m1[1],cv2.INTER_LINEAR); rR=cv2.remap(gB,m2[0],m2[1],cv2.INTER_LINEAR)
    nd=((args.ndisp+15)//16)*16
    sgbm=cv2.StereoSGBM_create(0,nd,5,P1=8*3*25,P2=32*3*25,uniquenessRatio=10,speckleWindowSize=100,speckleRange=32)
    d=sgbm.compute(rL,rR).astype(np.float32)/16.0
    # 视差符号：标定外参下 T 约 +x，d 应为正；若整体为负则交换
    if (d>0.5).mean()<0.02 and (d<-0.5).mean()>0.05:
        d=sgbm.compute(rR,rL).astype(np.float32)/16.0; rL,rR=rR,rL
    v=d>0.5
    f=P1[0,0]; Bn=float(np.linalg.norm(T))
    Z=np.full_like(d,np.nan); Z[v]=f*Bn/d[v]
    os.makedirs(args.out,exist_ok=True)
    print("pair %d: f=%.1f B=%.1f mm valid=%.1f%% disp_med=%.1f Z_med=%.0f mm"%(
        args.idx,f,Bn,100*v.mean(),np.median(d[v]) if v.any() else -1,np.nanmedian(Z) if v.any() else -1))
    cv2.imwrite(os.path.join(args.out,'disp_%03d.png'%args.idx),cv2.applyColorMap((np.clip(d,0,nd)/nd*255).astype(np.uint8),cv2.COLORMAP_JET))
    if v.any():
        zv=np.clip(Z,0,np.nanpercentile(Z,95)*1.2); zv=np.nan_to_num(zv,nan=0)
        cv2.imwrite(os.path.join(args.out,'depth_%03d.png'%args.idx),cv2.applyColorMap((255-zv/(zv.max()+1e-6)*255).astype(np.uint8),cv2.COLORMAP_TURBO))
    np.save(os.path.join(args.out,'depth_%03d_mm.npy'%args.idx),Z)

if __name__=="__main__":
    main()
