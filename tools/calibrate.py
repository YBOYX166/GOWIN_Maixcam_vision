#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""用 captures/AB 的配对棋盘格做标定：单目内参 + 逐对相对位姿中位数。

输出 calibration/result.json: K_A/D_A, K_B/D_B, R, T, baseline, 旋转角。
用法: .venv-cv/bin/python tools/calibrate.py
"""
import glob, os, json
import numpy as np, cv2

PAT=(9,6); SQ=25.0; W,H=400,480
HERE=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
A=sorted(glob.glob(os.path.join(HERE,'captures/AB/A/*.jpg')))
B=sorted(glob.glob(os.path.join(HERE,'captures/AB/B/*.jpg')))
objp=np.zeros((PAT[0]*PAT[1],3),np.float64)
objp[:,:2]=np.mgrid[0:PAT[0],0:PAT[1]].T.reshape(-1,2)*SQ

def corners(f):
    im=cv2.imread(f,0)
    ok,c=cv2.findChessboardCornersSB(im,PAT,None)
    if not ok: return None
    return cv2.cornerSubPix(im,c,(5,5),(-1,-1),(cv2.TERM_CRITERIA_EPS+cv2.TERM_CRITERIA_MAX_ITER,30,0.01))

def main():
    pairs=[]
    for a,b in zip(A,B):
        ca,cb=corners(a),corners(b)
        if ca is None or cb is None: continue
        pairs.append((a,b,ca,cb))
    print("usable pairs:",len(pairs))
    K0=np.array([[505,0,200],[0,505,240],[0,0,1]],np.float64); d0=np.zeros(5)
    fl=cv2.CALIB_USE_INTRINSIC_GUESS|cv2.CALIB_FIX_PRINCIPAL_POINT
    rmsA,KA,dA,_,_=cv2.calibrateCamera([objp]*len(pairs),[p[2] for p in pairs],(W,H),K0.copy(),d0.copy(),flags=fl)
    rmsB,KB,dB,_,_=cv2.calibrateCamera([objp]*len(pairs),[p[3] for p in pairs],(W,H),K0.copy(),d0.copy(),flags=fl)
    Rs=[];Ts=[]
    for a,b,ca,cb in pairs:
        _,r1,t1=cv2.solvePnP(objp,ca,KA,dA); _,r2,t2=cv2.solvePnP(objp,cb,KB,dB)
        R1,_=cv2.Rodrigues(r1); R2,_=cv2.Rodrigues(r2)
        R=R2@R1.T; T=t2.ravel()-R@t1.ravel()
        Rs.append(R); Ts.append(T)
    Rs=np.array(Rs); Ts=np.array(Ts); medT=np.median(Ts,axis=0)
    U,_,Vt=np.linalg.svd(Rs.mean(axis=0)); Rmed=U@Vt
    if np.linalg.det(Rmed)<0: Rmed=U@np.diag([1,1,-1])@Vt
    ang=float(np.degrees(np.arccos(np.clip((np.trace(Rmed)-1)/2,-1,1))))
    res={"pairs":len(pairs),
         "board":{"cols":PAT[0]+1,"rows":PAT[1]+1,"square_mm":SQ},
         "K_A":KA.tolist(),"D_A":np.ravel(dA).tolist(),"rms_A":float(rmsA),
         "K_B":KB.tolist(),"D_B":np.ravel(dB).tolist(),"rms_B":float(rmsB),
         "R":Rmed.tolist(),"T_mm":medT.tolist(),
         "baseline_mm":float(np.linalg.norm(medT)),"rot_deg":ang,
         "T_spread_mm":float(np.median(np.linalg.norm(Ts-medT,axis=1))),
         "R_spread_deg":float(np.median([np.degrees(np.arccos(np.clip((np.trace(R@Rmed.T)-1)/2,-1,1))) for R in Rs])),
         "pair_files":[[os.path.basename(a),os.path.basename(b)] for a,b,_,_ in pairs]}
    os.makedirs(os.path.join(HERE,'calibration'),exist_ok=True)
    json.dump(res,open(os.path.join(HERE,'calibration/result.json'),'w'),indent=1)
    print("A: fx=%.2f fy=%.2f rms=%.3f k1=%.4f"%(KA[0,0],KA[1,1],rmsA,np.ravel(dA)[0]))
    print("B: fx=%.2f fy=%.2f rms=%.3f k1=%.4f"%(KB[0,0],KB[1,1],rmsB,np.ravel(dB)[0]))
    print("baseline=%.2f mm  rot=%.2f deg  Tspread=%.2f mm  Rspread=%.2f deg"%(res['baseline_mm'],ang,res['T_spread_mm'],res['R_spread_deg']))
    print("saved calibration/result.json")

if __name__=="__main__":
    main()
