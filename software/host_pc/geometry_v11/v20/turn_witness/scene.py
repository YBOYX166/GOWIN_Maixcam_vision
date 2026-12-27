"""A coarse support plane and a single observable foreground. No model priors."""

from dataclasses import dataclass

import cv2
import numpy as np

from .. import wire


class Lost(ValueError):
    pass


def need(ok, reason):
    if not ok:
        raise Lost(reason)


# Integer centres. No upsampling or interpolation of a disparity observation.
STEP = 8
H,W = wire.HEIGHT,wire.WIDTH
Y,X = np.mgrid[STEP//2:H:STEP,STEP//2:W:STEP]
G = np.stack([X/W-.5,Y/H-.5,np.ones(X.shape)],axis=2)
K = np.ones((3,3),"u1")
MASK = np.s_[STEP//2:H:STEP,STEP//2:W:STEP]


@dataclass(frozen=True)
class Plane:
    normal: np.ndarray
    expected: np.ndarray
    tolerance: float
    back: float

    def observed(self,x):
        support=(x>0.) & (abs(x-self.expected)<self.tolerance)
        rows,cols=np.nonzero(support & (Y>H*.45))
        return (len(cols)>=64 and np.ptp(cols)*STEP>W*.42 and
                np.ptp(rows)*STEP>H*.19)


def plane(d,cam):
    # A wall cannot qualify as the upward support. Sample the lower field
    # and require a spatially broad plane with the right normal in camera space.
    ok=(d>0.) & (Y>H*.45)
    data=G[ok]
    obs=d[ok]
    need(len(obs)>=64,"missing_floor")
    rng=np.random.default_rng(17)
    use=rng.choice(len(obs),min(len(obs),1024),replace=False)
    sets=rng.integers(len(obs),size=(96,3))
    tri=data[sets]
    valid=np.abs(np.linalg.det(tri))>.012
    need(valid.any(),"floor_rank")
    options=np.linalg.solve(tri[valid],obs[sets[valid],None])[...,0]
    normal=options@np.array([[cam["fx"]/W,0.,cam["cx"]/W-.5],
                             [0.,cam["fy"]/H,cam["cy"]/H-.5],[0.,0.,1.]])
    norm=np.linalg.norm(normal,axis=1)
    plausible=((normal[:,1]>.45*norm)&(normal[:,2]>.04*norm)&(abs(normal[:,0])<.45*norm))
    p=options[plausible]
    need(len(p)>0,"no_sloping_support")
    votes=(abs(data[use]@p.T-obs[use,None])<.5).sum(0)
    coeff=p[votes.argmax()]
    for _ in range(3):
        keep=abs(data@coeff-obs)<.5
        need(keep.sum()>=64,"weak_floor")
        coeff=np.linalg.lstsq(data[keep],obs[keep],rcond=None)[0]
    u,v,w=coeff
    normal=np.array([u*cam["fx"]/W,v*cam["fy"]/H,
                     w+u*(cam["cx"]/W-.5)+v*(cam["cy"]/H-.5)])
    normal /= np.linalg.norm(normal)
    need(normal[1]>.45 and normal[2]>.04 and abs(normal[0])<.45,"support_rotation")
    expected=G@coeff
    scatter=1.4826*np.median(abs(data[keep]@coeff-obs[keep]))
    tolerance=max(.75,4.*float(scatter))
    # Require front returns to lie beyond the uncertainty of the farthest
    # useful floor samples. A constant disparity on the rear wall otherwise
    # connects to the top of the box as soon as Q6 noise is introduced.
    value=d[(d>0.) & (abs(d-expected)<tolerance)]
    need(len(value)>=64,"no_floor_returns")
    ref=Plane(normal,expected,tolerance,float(np.percentile(value,1))+tolerance)
    need(ref.observed(d),"incomplete_floor")
    return ref


@dataclass
class Region:
    mask: np.ndarray
    box: tuple
    distance_code: float
    coverage: int

    def contains(self,xy):
        ix,iy=np.floor((xy*2.+.5)/STEP).astype(int).T
        return self.mask[iy.clip(0,self.mask.shape[0]-1),
                         ix.clip(0,self.mask.shape[1]-1)]!=0


def native(raw,conf,cam,x,y):
    # The 11x11 neighbourhood must fit both eyes. No projected point may
    # borrow a disparity from outside the stereo overlap or behind the rig.
    code=raw.astype("f")/64.
    valid=(wire.reliable(raw,conf) & (code>cam["d_cx"]) & (x-code>=5.)
           & (x<W-5) & (y>=5) & (y<H-5))
    return code-cam["d_cx"],valid


def support(q,conf,cam,prior):
    sampled=q[MASK]
    d,valid=native(sampled,conf[MASK],cam,X,Y)
    d=np.where(valid,d,0.)
    ground=plane(d,cam) if prior is None else prior
    need(ground.observed(d),"floor_lost")
    return ground,d,valid


def foreground(ground,d,valid):
    candidate=((d>ground.expected+ground.tolerance)&(d>ground.back)
               &(d>0.) & valid)
    # Suppress isolated trusted outliers before closing. A synthetic bridge
    # in this coarse mask must never count as a measured depth observation.
    local=cv2.filter2D(candidate.astype("u1"),-1,K,borderType=cv2.BORDER_CONSTANT)
    candidate &= local>=3
    surface=cv2.morphologyEx(candidate.astype("u1"),cv2.MORPH_CLOSE,K)
    surface=cv2.medianBlur(surface,3)
    _,labels,stats,_=cv2.connectedComponentsWithStats(surface)
    candidates=[]
    for index,(x,y,w,h,area) in enumerate(stats[1:],1):
        if (min(w,h)<5 or area<20 or x<1 or y<1 or
              x+w>=surface.shape[1] or y+h>=surface.shape[0]):
            continue
        sel=(labels==index)&candidate
        n=int(sel.sum())
        if n>=20 and n>=area*.15:
            candidates.append((n,index,tuple(int(a)*STEP for a in (x,y,x+w,y+h))))
    need(candidates,"no_foreground")
    candidates.sort(reverse=True)
    n,index,box=candidates[0]
    need(len(candidates)==1 or candidates[1][0]<.4*n,"multiple_foregrounds")
    mask=(labels==index).astype("u1")
    center=float(np.median(d[(mask!=0)&candidate]))
    return Region(mask,box,center,n)
