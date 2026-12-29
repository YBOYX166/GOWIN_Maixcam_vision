"""Standalone VGA test. Use only the first three E97 Q6/confidence fields.

The registered full VGA stream also has bit 6. Never fabricate it on
720p LIVE, which carries a smaller set of flags. This is not a fallback
for a lost support plane partway through a tracking session.
"""
import cv2
import numpy as np

from ... import field_support, panels
from ...panels import need
from .. import wire
from . import build


def fit(frames,cam):
    need(len(frames)==3 and all(f.shape==(480,640) and f.dtype==wire.DTYPE
                                 and not f.flags.writeable for f in frames),"three_vga")
    code=np.stack([f["disp_q"] for f in frames])
    flag=np.stack([f["conf"] for f in frames])
    p,quality=field_support.one(code,flag,cam)
    # Choose a physical sample from the current exposure for each cell.
    # Pooled positions determine connectivity only, never wall coordinates.
    ok=wire.reliable(code,flag)
    votes=(ok & (np.abs(code.astype("i4")-code[-1])<16)).sum(axis=0,dtype="u1")
    stable=ok[-1] & (votes>=2)
    y,x=np.nonzero(stable)
    d=code[-1,y,x]/64.-cam["d_cx"]
    terrain=panels.rays(np.column_stack((x,y)),cam)@p
    good=((d>2.) & (x>=d+cam["d_cx"]+5.) &
          (d-terrain>max(.55,6.*quality["sigma_px"])))
    cell=(y[good]//4)*160+x[good]//4
    # Per-cell coverage and disparity continuity both matter. A cable,
    # wall behind the horizon or narrow seam is not a stable object.
    count=np.bincount(cell,minlength=19200)
    centers=np.bincount(cell,d[good],minlength=19200)/np.maximum(count,1)
    cent=centers.reshape((120,160)).astype("f")
    area=(count>=4).reshape(cent.shape)
    flood=np.pad((~area).view("u1"),1,constant_values=1)
    remaining=cv2.erode(area.view("u1"),np.ones((3,3),"u1"))
    step=float(np.clip(4.*np.linalg.norm(p[:2])/cam["fy"]+4.*quality["sigma_px"],.8,1.6))
    items=[]
    for _ in range(96):
        if not cv2.countNonZero(remaining):
            break
        start=cv2.minMaxLoc(remaining)[3]
        n,_,_,(a,b,w,h)=cv2.floodFill(cent,flood,start,0.,step,step,
                                     8|cv2.FLOODFILL_MASK_ONLY|(2<<8))
        member=flood[1:-1,1:-1]==2
        remaining[member]=0
        flood[1:-1,1:-1][member]=1
        if (n>=max(48,.2*w*h) and min(w,h)>=6 and min(a,b)>=2 and a+w<=158 and b+h<=118):
            cy,cx=np.nonzero(member)
            if np.all(cx*4-cent[cy,cx]-cam["d_cx"]>=5):
                items.append((n,member))
    else:
        raise ValueError("clutter")
    items.sort(key=lambda z:-z[0])
    need(items and (len(items)==1 or items[0][0]>=2*items[1][0]),"no_target")
    candidate=build(cam,p,items[0][1],code[-1],flag[-1])
    for k in (0,1):
        candidate.confirm(code[k],flag[k])
    return candidate
