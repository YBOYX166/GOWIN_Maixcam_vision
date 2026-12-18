#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""用棋盘格 PnP 求外参（内参固定 f）→ stereoRectify → SGBM → 深度。
配对用 AB_clean 里 012-014（两路都拍到完整 9x6 棋盘格的那几对）。
用法: .venv-cv/bin/python tools/depth_pnp.py --f 505 --out /tmp/depth_pnp
"""
import argparse, os, glob
import numpy as np, cv2

PAT=(9,6); SQ=25.0
def Kmat(f,cx=200.0,cy=240.0):
    return np.array([[f,0,cx],[0,f,cy],[0,0,1]],np.float64)
def corners(f,pat=PAT):
    im=cv2.imread(f,0)
    ok,c=cv2.findChessboardCornersSB(im,pat,None)
    if not ok: return None
    return cv2.cornerSubPix(im,c,(5,5),(-1,-1),(cv2.TERM_CRITERIA_EPS+cv2.TERM_CRITERIA_MAX_ITER,30,0.01)).reshape(-1,2)
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--f",type=float,default=505.0)
    ap.add_argument("--out",default="/tmp/depth_pnp")
    ap.add_argument("--ndisp",type=int,default=128)
    ap.add_argument("--pairs",default="012,013,014")
    args=ap.parse_args()
    os.makedirs(args.out,exist_ok=True)
    objp=np.zeros((PAT[0]*PAT[1],3),np.float64)
    objp[:,:2]=np.mgrid[0:PAT[0],0:PAT[1]].T.reshape(-1,2)*SQ
    K=Kmat(args.f); D=np.zeros(5)
    W,H=400,480
    for idx in args.pairs.split(","):
        a=sorted(glob.glob('captures/AB_clean/A/%s_*'%idx)); b=sorted(glob.glob('captures/AB_clean/B/%s_*'%idx))
        if not a or not b: print(idx,"missing"); continue
        ca,cb=corners(a[0]),corners(b[0])
        if ca is None or cb is None: print(idx,"no board in both"); continue
        _,r1,t1=cv2.solvePnP(objp,ca,K,D); _,r2,t2=cv2.solvePnP(objp,cb,K,D)
        R1,_=cv2.Rodrigues(r1); R2,_=cv2.Rodrigues(r2)
        R=R2@R1.T; T=(t2.ravel()-R@t1.ravel()).reshape(3,1)
        R1r,R2r,P1,P2,Q,roi1,roi2=cv2.stereoRectify(K,D,K,D,(W,H),R,T,flags=cv2.CALIB_ZERO_DISPARITY,alpha=0)
        m1x,m1y=cv2.initUndistortRectifyMap(K,D,R1r,P1,(W,H),cv2.CV_32FC1)
        m2x,m2y=cv2.initUndistortRectifyMap(K,D,R2r,P2,(W,H),cv2.CV_32FC1)
        g1=cv2.imread(a[0],0); g2=cv2.imread(b[0],0)
        rL=cv2.remap(g1,m1x,m1y,cv2.INTER_LINEAR); rR=cv2.remap(g2,m2x,m2y,cv2.INTER_LINEAR)
        # 视差符号
        k1,d1=cv2.SIFT.create().detectAndCompute(rL,None) if hasattr(cv2,'SIFT') else (None,None)
        sift=cv2.SIFT_create(); k1,d1=sift.detectAndCompute(rL,None); k2,d2=sift.detectAndCompute(rR,None)
        raw=cv2.BFMatcher().knnMatch(d1,d2,k=2)
        good=[m[0] for m in raw if len(m)==2 and m[0].distance<0.75*m[1].distance]
        p1=np.float32([k1[m.queryIdx].pt for m in good]); p2=np.float32([k2[m.trainIdx].pt for m in good])
        if len(p1): dxmed=float(np.median(p1[:,0]-p2[:,0]))
        else: dxmed=1
        if dxmed<0: rL,rR=rR,rL
        nd=((args.ndisp+15)//16)*16
        sgbm=cv2.StereoSGBM_create(0,nd,5,P1=8*3*25,P2=32*3*25,uniquenessRatio=10,speckleWindowSize=100,speckleRange=32)
        d=sgbm.compute(rL,rR).astype(np.float32)/16.0
        v=d>0.5
        f_rect=P1[0,0]; B=float(np.linalg.norm(T))
        Z=np.full_like(d,np.nan); Z[v]=f_rect*B/d[v]
        print("%s: B=%.1f mm f_rect=%.1f rect_dx=%.1f valid=%.1f%% disp_med=%.1f Z_med=%.0f mm"%(
            idx,B,f_rect,dxmed,100*v.mean(),np.median(d[v]) if v.any() else -1, np.nanmedian(Z) if v.any() else -1))
        cv2.imwrite(os.path.join(args.out,"disp_%s.png"%idx), cv2.applyColorMap((np.clip(d,0,nd)/nd*255).astype(np.uint8),cv2.COLORMAP_JET))
        if v.any():
            zv=np.clip(Z,0,np.nanpercentile(Z,95)*1.2); zv=np.nan_to_num(zv,nan=0)
            cv2.imwrite(os.path.join(args.out,"depth_%s.png"%idx), cv2.applyColorMap((255-zv/(zv.max()+1e-6)*255).astype(np.uint8),cv2.COLORMAP_TURBO))
        np.save(os.path.join(args.out,"depth_%s_mm.npy"%idx), Z)
if __name__=="__main__":
    main()
