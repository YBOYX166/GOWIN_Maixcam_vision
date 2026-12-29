"""Independent vanishing families in a rectified monochrome view.

No native disparity, camera height, measured box size or prior vanishing
point is an input. The axes are camera x right, y down, z forward. Only
an observability diagnostic, never a camera calibration update.
"""
from dataclasses import dataclass

import cv2
import numpy as np

from ...panels import need


ENDPOINT_SIGMA = .25  # pixel, engineering sensitivity assumption, not measured
AXES = {"vertical": (0, 2, 1), "horizontal": (0, 1, 2)}


@dataclass(frozen=True)
class Family:
    mode: str
    direction: np.ndarray
    covariance: np.ndarray
    residual: float
    ids: tuple


def background_lines(image, exclude):
    """Reject any segment meeting the target rectangle, even at one end."""
    h,w = image.shape
    need(image.dtype==np.uint8 and len(exclude)==4, "bad_guide")
    detected = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(image)[0]
    if detected is None:
        return np.empty((0,2,2))
    p = np.array(detected, float).reshape(-1,2,2)
    length = np.linalg.norm(p[:,0]-p[:,1],axis=1)
    mask = ((length >= .14*min(h,w)) &
            ((p>=6.) & (p<[w-6.,h-6.])).all(axis=(1,2)))
    unique = []
    for i in np.argsort(-length,kind="stable"):
        if not mask[i]:
            continue
        pts = p[i]
        a,b = np.rint(pts).astype(int).tolist()
        if cv2.clipLine(exclude,a,b)[0]:
            continue
        # One line per physical seam. Two sides of a stripe or two
        # fragments of a single edge must not double our leverage.
        if unique:
            old = np.asarray(unique)
            delta = old[:,1]-old[:,0]
            normal = np.column_stack([delta[:,1],-delta[:,0]])
            normal /= np.linalg.norm(normal,axis=1)[:,None]
            distance = ((pts-old[:,:1])*normal[:,None,:]).sum(axis=2)
            if (np.max(abs(distance),axis=1)<6.).any():
                continue
        unique.append(pts)
        if len(unique)==48:
            break
    return np.asarray(unique,float).reshape((-1,2,2))


def _admissible(v,mode):
    # Declared acquisition envelope, not a room estimate. Near-infinite
    # horizontal vanishing points do not constrain an additive offset.
    if mode=="vertical":
        return (abs(v[...,0])<.75)&(v[...,2]>.04)&(v[...,2]<1.75)
    return (abs(v[...,0])<2.5)&(v[...,1]>-2.5)&(v[...,1]<.5)


def _equations(pts, focal):
    a,b = pts[:,0],pts[:,1]
    return np.column_stack([(a[:,1]-b[:,1])*focal[0], (b[:,0]-a[:,0])*focal[1],
                            a[:,0]*b[:,1]-b[:,0]*a[:,1]])


def _scale(pts,focal,v):
    # Norm of the derivative of the line equation with respect to its
    # four endpoint coordinates. No inappropriate 1/sqrt(length) factor.
    d = pts*v[2]-focal*v[:2]
    return np.maximum(1.e-9,np.sqrt(np.sum(d*d,axis=(1,2))))


def _propose(pts,lines,mode,focal,size):
    """Exhaustive two-line proposals, with a bounded working set."""
    k = AXES[mode][2]
    i,j = np.triu_indices(len(pts),1)
    raw = np.cross(lines[i],lines[j])
    candidates = raw[abs(raw[:,k])>1.e-8]
    candidates /= candidates[:,k,None]
    candidates = candidates[_admissible(candidates,mode)]
    best,score = None,(0,-np.inf)
    mid = pts.mean(axis=1)
    span = pts[:,1]-pts[:,0]
    for j in range(0,len(candidates),64):
        v = candidates[j:j+64]
        dist = mid[:,None]*v[:,2,None] - focal*v[None,:,:2]
        radial = (dist*dist).sum(axis=2)
        var = 2.*radial+.5*(span*span).sum(1)[:,None]*v[:,2]**2
        residual = abs(lines@v.T)/np.sqrt(np.maximum(var,1.e-18))
        # Reject corners that merely meet on a visible physical object.
        outside = radial > ((.5*np.linalg.norm(span,axis=1)[:,None]+.06*size)*v[:,2])**2
        support = (residual <= 3.*ENDPOINT_SIGMA) & outside
        count = support.sum(0)
        energy = np.sum(support*residual**2,axis=0)
        order = np.lexsort((energy,-count))[0]
        mark = int(count[order]),-float(energy[order])
        if mark>score:
            best,score = support[:,order],mark
    need(score[0]>=4,"no_vanishing_consensus")
    return best


def fit(segments,cam,eye,mode):
    """Fit optical direction with a full-rank two-parameter line system."""
    need(eye in (0,1) and mode in AXES,"vanishing_mode")
    f = np.asarray([cam["fx"],cam["fy"]])
    center = np.asarray([cam["cx"]-eye*cam["d_cx"],cam["cy"]])
    raw = np.asarray(segments,float)
    need(raw.ndim==3 and raw.shape[1:]==(2,2) and len(raw)<=48 and
         np.isfinite(raw).all(),"line_shape")
    width,height = cam["width"],cam["height"]
    a,b,k = AXES[mode]
    delta = abs(raw[:,1]-raw[:,0])
    length = np.linalg.norm(delta,axis=1)
    # Disjoint sectors. A single image line cannot certify both directions.
    mask = delta[:,1]>=.78*length if mode=="vertical" else delta[:,1]<.75*length
    ids = np.flatnonzero(mask & (length>=.14*min(width,height)))
    need(len(ids)>=4,"sparse_background_lines")
    pts = raw[ids]-center
    system = _equations(pts,f)
    chosen = _propose(pts,system,mode,f,min(width,height))
    marks = tuple(map(int,ids[chosen]))
    pts,system = pts[chosen],system[chosen]
    spread = np.ptp(pts.mean(1),axis=0)
    need(spread[0]>.25*width if mode=="vertical" else
         np.linalg.norm(spread/[width,height])>.25,"narrow_line_set")
    v = np.zeros(3)
    v[k] = 1.
    scale = np.linalg.norm(system[:,:2]/f,axis=1)
    for _ in range(5):
        weighted = system/scale[:,None]
        design = weighted[:,[a,b]]
        result,_,rank,_ = np.linalg.lstsq(design,-weighted[:,k],rcond=None)
        need(rank==2 and np.linalg.cond(design)<1.e4,"weak_direction")
        v[[a,b]] = result
        scale = _scale(pts,f,v)
    need(_admissible(v,mode),"outside_angular_envelope")
    norm = abs(system@v)/scale
    need(norm.max()<=4.*ENDPOINT_SIGMA,"inconsistent_lines")
    scatter = max(ENDPOINT_SIGMA,float(np.sqrt(norm@norm/(len(norm)-2))))
    jac = system[:,[a,b]]/scale[:,None]
    cov = np.zeros((3,3))
    cov[np.ix_([a,b],[a,b])] = np.linalg.inv(jac.T@jac)*scatter**2
    need(np.isfinite(cov).all(),"singular_direction")
    return Family(mode,v,cov,float(np.median(norm)),marks)
