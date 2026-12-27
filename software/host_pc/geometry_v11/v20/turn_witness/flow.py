"""Short-baseline visual links. Track numbers are never reused after a break."""
from dataclasses import dataclass

import cv2
import numpy as np

from .scene import H,W,STEP,K,need,native

CAP=112
MIN_TRACKS=12
KPATCH=np.stack(np.mgrid[-4:5,-4:5],axis=2).reshape(-1,2).astype("f")
DZ=np.stack(np.mgrid[-2:3:2,-2:3:2],axis=2).reshape(-1,2)
LK=dict(winSize=(13,13),maxLevel=1,criteria=(
    cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,14,.02),minEigThreshold=1.e-4)


@dataclass(frozen=True)
class Step:
    seq: int
    chain: int
    normal: np.ndarray
    box: tuple
    center_d: float
    ids: np.ndarray
    xy: np.ndarray
    patch: np.ndarray
    depth: np.ndarray
    linked: int
    coherent: int
    stable: bool
    motion: float
    support: int
    support_tracks: int


def reference(gray,ground,d):
    """Optional residual-motion veto using print on the supporting surface."""
    floor=((d>0.) & (abs(ground.expected-d)<ground.tolerance)).astype("u1")
    mask=cv2.erode(cv2.medianBlur(floor,3),K)
    mask=cv2.resize(mask,(W//2,H//2),interpolation=cv2.INTER_NEAREST)
    points=cv2.goodFeaturesToTrack(gray,0,.05,20.,mask=mask,blockSize=5)
    if points is None:
        return None
    # Equally strong corners (tiles, a floor grid) can all sort onto one
    # scanline. Choose the best in each image cell first, then fill free
    # slots by strength. The LK cost remains bounded at 48 anchors.
    if len(points)>48:
        grid=np.floor(points.reshape(-1,2)*[16./W,12./H]).astype(int)
        _,best=np.unique(grid[:,1]*8+grid[:,0],return_index=True)
        other=np.setdiff1d(np.arange(len(points)),best,assume_unique=True)
        points=points[np.r_[best,other][:48]]
    span=np.ptp(points.reshape(-1,2),axis=0)*2.
    if len(points)<MIN_TRACKS or span[0]<W*.35 or span[1]<H*.15:
        return None
    return gray,points


def camera_guard(anchor,gray,ground,d):
    """Use an immutable reference. Never integrate apparent motion at rest."""
    if anchor is None:
        return 0
    ref,p=anchor
    if ref is gray:
        return len(p)
    found,ok,err=cv2.calcOpticalFlowPyrLK(ref,gray,p,None,**LK)
    x,y=(p.reshape(-1,2)*2./STEP).astype(int).T
    code=d[y,x]
    on_plane=(code>0.) & (abs(ground.expected[y,x]-code)<ground.tolerance)
    sel=(ok.ravel()!=0)&(err.ravel()<15.)&on_plane
    if sel.sum()<MIN_TRACKS:
        return 0
    flow=(found-p).reshape(-1,2)[sel]*2.
    common=np.median(flow,axis=0)
    agree=np.linalg.norm(flow-common,axis=1)<1.5
    need(np.linalg.norm(common)<1.5 or agree.mean()<.7,"camera_moved")
    return int(agree.sum())


def _patch(gray,xy):
    uv=(xy[:,None,:]+KPATCH)
    return cv2.remap(gray,uv,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)


def appearance(patch):
    z=patch.astype("f")
    z-=z.mean(axis=1,keepdims=True)
    normal=np.linalg.norm(z,axis=1)
    return z/np.maximum(normal[:,None],1.),normal>5.*np.sqrt(z.shape[1])


def disparity(xy,ground,q,conf,camera):
    """A 3x3 grid of native observations. No depth synthesis across holes."""
    pos=np.rint(2.*xy+.5).astype(int)
    x,y=(pos[:,None,:]+DZ).transpose(2,0,1)
    raw=q[y,x]
    d,valid=native(raw,conf[y,x],camera,x,y)
    baseline=ground.expected[(pos[:,1]//STEP),(pos[:,0]//STEP)]
    valid &= ((d>baseline[:,None]+ground.tolerance)&(d>ground.back))
    order=np.sort(np.where(valid,d,np.inf),axis=1)
    n=valid.sum(1)
    observations=order[np.arange(len(n)),n//2]
    return np.where(n>=3,observations,np.nan)


def _enough(xy,bounds):
    x,y,u,v=bounds
    if len(xy)<MIN_TRACKS:
        return False
    # A single text glyph or edge is not a spatially distributed witness.
    spread=np.ptp(xy,axis=0)*2.
    return min(spread[0]/(u-x),spread[1]/(v-y))>=.28


def _follow(prev_img,gray,last,region):
    seed=last.xy.reshape(-1,1,2)
    found,ok,photo=cv2.calcOpticalFlowPyrLK(prev_img,gray,seed,None,**LK)
    reverse,back,_=cv2.calcOpticalFlowPyrLK(gray,prev_img,found,None,**LK)
    found=found.reshape(-1,2)
    error=np.linalg.norm(reverse.reshape(-1,2)-last.xy,axis=1)
    safety=((found>=5.)&(found<[W//2-5,H//2-5])).all(1)
    filtered=(safety&(ok.ravel()!=0)&(back.ravel()!=0)&(error<.75)
              &(photo.ravel()<18.)&region.contains(found))
    ii=np.flatnonzero(filtered)
    need(len(ii)>=MIN_TRACKS,"lost_bidirectional_flow")
    old,old_ok=appearance(last.patch[ii])
    step,new_ok=appearance(_patch(gray,found[ii]))
    good=old_ok & new_ok & ((old*step).sum(1)>.55)
    ii=ii[good]
    xy=found[ii]
    need(len(ii)>=max(MIN_TRACKS,len(last.ids)*.40) and _enough(xy,region.box),
         "lost_texture_tracks")
    travel=np.linalg.norm(xy-last.xy[ii],axis=1)
    # Stop test applies to the observed flow BEFORE any noise stabilization.
    still=bool(np.median(travel)<.18 and np.mean(travel<.4)>=.80)
    x,y,r,b=region.box
    need(np.median(travel)*2.<np.hypot(r-x,b-y)*.12,"nonlocal_jump")
    if still:
        # LK has validated the old landmarks under both views. Freeze their
        # coordinates to avoid integrating random Q4 quantisation at rest.
        xy=last.xy[ii]
    return ii,xy.copy(),still,float(2.*np.median(travel))


def _new(gray,region,xy):
    if len(xy)>=CAP*.85:
        return np.empty((0,2),"f")
    x,y,r,b=[a//2 for a in region.box]
    mask=cv2.erode(region.mask,K)
    allow=cv2.resize(mask,(W//2,H//2),interpolation=cv2.INTER_NEAREST)[y:b,x:r].copy()
    for i,j in np.rint(xy).astype(int):
        cv2.circle(allow,(int(i-x),int(j-y)),5,0,-1)
    pts=cv2.goodFeaturesToTrack(gray[y:b,x:r],CAP-len(xy),.025,5.,
                                mask=allow,blockSize=5)
    if pts is None:
        return np.empty((0,2),"f")
    out=pts.reshape(-1,2)+np.array([x,y],"f")
    return out[((out>=6.)&(out<[W//2-6,H//2-6])).all(1)]


def update(seq,chain,serial,ground,region,gray,q,conf,camera,anchors,last=None,prev=None):
    if last is None:
        xy=np.empty((0,2),"f")
        ids=np.empty(0,"i8")
        static=False
        travel=0.
    else:
        ii,xy,static,travel=_follow(prev,gray,last,region)
        ids=last.ids[ii]
    linked=len(xy)
    new=_new(gray,region,xy)
    xy=np.concatenate([xy,new])
    need(len(xy)>=MIN_TRACKS,"not_enough_corners")
    # New tracks cannot fill a gap between two older exposures.
    ids=np.r_[ids,np.arange(serial,serial+len(new),dtype="i8")]
    depth=disparity(xy,ground,q,conf,camera)
    patches=_patch(gray,xy)
    _,contrast=appearance(patches)
    valid=contrast & np.isfinite(depth)
    need(_enough(xy[valid],region.box),"local_q6_missing")
    agreement=0
    if last is not None:
        # Each step needs both optical links and simultaneous stereo support.
        # Existing optical points can cross a local Q6 hole, but they never
        # count as direct stereo witnesses until depth is observable again.
        gap=abs(depth[:linked]-last.depth[ii])
        observed=np.isfinite(gap)&contrast[:linked]
        matches=observed & (gap<1.5)
        agreement=int(matches.sum())
        need(agreement>=max(MIN_TRACKS,observed.sum()*.65)
             and _enough(xy[:linked][matches],region.box), "step_depth_disagrees")
    # Retain visibly trackable points even when their instantaneous
    # disparity is missing. Keep this explicit as NaN in the private state.
    return Step(seq,chain,ground.normal,region.box,region.distance_code,ids[contrast],
                xy[contrast],patches[contrast],depth[contrast],linked,agreement,
                static,travel,region.coverage,anchors),serial+len(new)
