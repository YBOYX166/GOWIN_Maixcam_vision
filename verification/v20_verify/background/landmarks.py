"""Sparse background observations, in memory only. No semantic classifiers or object sizes.

Four directed, mutual descriptor matches are needed to form a temporal stereo
cycle. Neither native disparity nor box dimensions initialize the matches.
"""
from dataclasses import dataclass
import cv2
import numpy as np


@dataclass(frozen=True)
class Eyes:
    xy: np.ndarray             # [n,eye,(u,v)]
    descriptor: np.ndarray     # [eye,n,128]


def backwards(a,b):
    """Mutual two-neighbour ratio test. -1 for no unique target."""
    out = np.full(len(a), -1, dtype=int)
    if min(len(a), len(b)) < 2:
        return out
    def one(left,right):
        pairs = cv2.BFMatcher(cv2.NORM_L2).knnMatch(left,right,k=2)
        return np.array([x.trainIdx if x.distance<.8*y.distance else -1 for x,y in pairs])
    f,g = one(a,b),one(b,a)
    valid = (f>=0)&(g[f]==np.arange(len(f)))
    out[valid] = f[valid]
    return out


def background(shape, poly):
    """Reject the entire image edge and a padded silhouette in each eye."""
    h,w = shape
    mask = np.zeros(shape,np.uint8)
    mask[16:h-16,16:w-16] = 255
    if poly is not None:
        p = np.asarray(poly)
        if p.shape!=(8,2) or not np.isfinite(p).all():
            raise ValueError("invalid_projection")
        x0,y0 = np.maximum(0,np.floor(p.min(0)).astype(int)-24)
        x1,y1 = np.ceil(p.max(0)).astype(int)+25
        mask[y0:y1,x0:x1] = 0
    else:
        # Treat EVERY missing model alike, including empty captures. Never
        # use a split name to tell a failed cuboid apart from an empty view.
        mask[h//6:5*h//6,w//6:5*w//6] = 0
    return mask


def corners(image,mask):
    # Order by response; retain at most one scale/orientation per location.
    detector = cv2.SIFT_create(nfeatures=800,contrastThreshold=.014)
    keys,raw = detector.detectAndCompute(image,mask)
    if raw is None:
        return np.empty((0,2),np.float32),np.empty((0,128),np.float32)
    ids = []
    space = mask.copy()
    for i in sorted(range(len(keys)),key=lambda i:-keys[i].response):
        k = keys[i]
        x,y = (int(round(v)) for v in k.pt)
        if k.size>14 or not space[y,x]:
            continue
        ids.append(i)
        cv2.circle(space,(x,y),6,0,-1)
    p = np.asarray([keys[i].pt for i in ids],np.float32).reshape(-1,2)
    desc = raw[ids]
    desc = np.sqrt(desc/np.maximum(1.,desc.sum(1,keepdims=True)))
    return p,desc


LK = dict(winSize=(15,15), maxLevel=0, flags=cv2.OPTFLOW_USE_INITIAL_FLOW,
          criteria=(cv2.TERM_CRITERIA_COUNT|cv2.TERM_CRITERIA_EPS,24,.005))


def pair(left,right,mask_left,mask_right,cx_delta):
    l,dl = corners(left,mask_left)
    r,dr = corners(right,mask_right)
    match = backwards(dl,dr)
    first = np.flatnonzero(match>=0)
    second = match[first]
    a,b = l[first],r[second]
    if not len(a):
        return Eyes(np.empty((0,2,2)),np.empty((2,0,128),np.float32))
    # Independent forward and reverse subpixel alignment. Descriptors supply
    # both starting locations, never a scale from a tracked object.
    c,valid1,_ = cv2.calcOpticalFlowPyrLK(left,right,a,b.copy(),**LK)
    d,valid2,_ = cv2.calcOpticalFlowPyrLK(right,left,b,a.copy(),**LK)
    err = np.linalg.norm(c-b,axis=1)+np.linalg.norm(d-a,axis=1)
    agreement = np.linalg.norm(c-b+d-a,axis=1)
    points = .5*np.stack((a+d,b+c),axis=1)
    du,dv = (points[:,0]-points[:,1]).T
    ok = ((valid1[:,0]!=0)&(valid2[:,0]!=0)&(agreement<.30)&(err<=5.)
          &(np.abs(dv)<1.25)&(du>1.)&(du<94.)&(du-cx_delta>1.))
    return Eyes(points[ok].astype(float),
                np.stack((dl[first[ok]],dr[second[ok]])))


def extract(frames, model, cam):
    if len(frames)!=4:
        raise ValueError("half_window_required")
    images = []
    masks = []
    for eye in ("left","right"):
        total = np.zeros(frames[0].shape,np.uint16)
        for frame in frames:
            total += frame[eye]
        img = ((total+2)//4).astype(np.uint8)
        images.append(img)
        masks.append(background(img.shape,model.get(eye) if "dims" in model else None))
    return pair(*images,*masks,cam["d_cx"])


def matches(a,b):
    l,r = [backwards(x,y) for x,y in zip(a.descriptor,b.descriptor,strict=True)]
    at = np.flatnonzero((l>=0)&(l==r))
    return np.stack((a.xy[at],b.xy[l[at]]),axis=1)


def quadrants(points):
    # VGA has 8 x 6 such patches. One match cannot count as several votes.
    return len(np.unique((points//80).astype(int),axis=0))


def envelope(xy):
    if len(xy)==0:
        return 0.,0.,0
    widths,heights = np.ptp(xy,axis=0)
    return float(widths),float(heights),quadrants(xy)
