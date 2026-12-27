"""Re-localize a previously measured rigid item under a different pose.

Research only. The input gallery is the set of complete automatic camera
estimates, never caliper labels. Every failed burst is searched equally. A
matching print or a single-plane fit cannot release a solid. A successful
transfer keeps the old dimensions and estimates a new pose on actual Q6
evidence. Even a perfect print cannot prove identity across identical SKUs.
"""
from collections import Counter
from dataclasses import dataclass

import cv2
import numpy as np

from geometry_v11 import burst, measure, panels
from geometry_v11.joint import lines
from geometry_v11.optics import native, support
from geometry_v11.panels import need
from geometry_v11.quality import solid_evidence, visibility
from geometry_v11.v19 import discover_planes as walls

_SIZE = 80
_PAD = np.array([42, 12])
_UNIT = np.float32([[0.,0.], [1.,0.], [1.,1.], [0.,1.]]) * (_SIZE-1)
_MASK = np.s_[9:-9,9:-9]


@dataclass(frozen=True, repr=False)
class Print:
    # Face-local coordinates relative to the centre of its lower edge.
    local: np.ndarray
    axis: int
    width: float
    height: float
    fields: tuple

    def __reduce__(self):
        raise TypeError("RAM-only template")


@dataclass(frozen=True, repr=False)
class Landing:
    support: np.ndarray
    up: np.ndarray
    p: np.ndarray
    t: np.ndarray
    normal: np.ndarray


def eyes(frames):
    # Left first half nominates. Right second half is never used to move a fit.
    return [sum(f[name].astype('f') for f in group) * .25
            for name,group in (("left",frames[:4]), ("right",frames[4:]))]


def _field(image, q, pad):
    h = cv2.getPerspectiveTransform(q.astype('f'), np.float32(_UNIT + pad))
    size = tuple(map(int, _SIZE + 2*pad))
    im = cv2.warpPerspective(image, h, size, flags=cv2.INTER_LINEAR)
    band = cv2.GaussianBlur(im,(0,0),1.) - cv2.GaussianBlur(im,(0,0),4.)
    return band / np.sqrt(cv2.GaussianBlur(band*band,(0,0),3.5) + 16.)


def _windows(index, cam, vertices):
    # Order the four corners in the upright frontal image, irrespective of
    # the (per-camera) choice of the measured cuboid's two horizontal axes.
    high, axis = index
    start = int(high*lines.BITS[axis])
    k = 4 if axis == 1 else 2
    ids = start + np.array([1,k+1,k,0])
    uv = lines.projection(vertices[ids],cam)
    if cv2.contourArea(np.float32(uv[0]), oriented=True) < 0.:
        ids = ids[[1,0,3,2]]
        uv = uv[:,[1,0,3,2]]
    return ids,uv


def enroll(frames, cam, model):
    pts = np.array(model["corners"],float)
    need(pts.shape == (8,3) and model["accuracy_verified"] is False, "bad_seed")
    images = eyes(frames)
    gallery = []
    for high,axis in np.argwhere(lines.facing(pts,cam)):
        if axis == 0:
            continue
        ids,uv = _windows((high,axis),cam,pts)
        length = np.linalg.norm(uv-np.roll(uv,1,axis=1),axis=2)
        if (length.min()<18. or min(cv2.contourArea(np.float32(q),oriented=True)
                                  for q in uv)<900.):
            continue
        fields = tuple(_field(im,q,np.array([0,0]))[_MASK].copy()
                       for im,q in zip(images,uv,strict=True))
        if min(float(m.std()) for m in fields)<.28:
            continue
        tl,tr,br,bl = pts[ids]
        tangent = panels.unit(br-bl)
        up = panels.unit(tl-bl)
        away = panels.unit(np.cross(up,tangent))
        local = (pts-.5*(br+bl)) @ np.array([tangent,up,away]).T
        if min(local[:,2]) < -.02:
            continue
        gallery.append(Print(local,int(axis),float(np.linalg.norm(br-bl)),
                             float(np.linalg.norm(tl-bl)),fields))
    return tuple(gallery)


def _uprights(ev, chart, cam):
    """Find independent upright planes above the ground before gallery search."""
    uv,rays,d = walls.tiles(ev,cam)
    fb = cam["fx"]*cam["baseline_mm"]
    up = chart.n
    valid = (rays @ up + chart.h*d/fb)*cam["fy"] > 5.
    uv,rays,d = uv[valid],rays[valid],d[valid]
    for group in walls.candidates(uv,rays,d):
        try:
            wall = walls.confirm(group,uv,rays,d,ev,cam)
        except measure.NUMERIC:
            continue
        if abs(wall.normal @ up) > .25:
            continue
        # Fit disparity only within the subspace of vertical wall normals.
        t = panels.unit(np.cross(wall.normal,up))
        basis = np.array([t,np.cross(up,t)])
        matrix = rays[group] @ basis.T
        wt = np.ones(len(group))
        for _ in range(4):
            x,_,rank,_ = np.linalg.lstsq(matrix*wt[:,None], d[group]*wt,rcond=None)
            if rank<2:
                break
            wt = 1./np.hypot(1.,(matrix @ x - d[group])/.18)
        if rank<2 or np.median(abs(matrix@x-d[group]))>.22:
            continue
        n = panels.unit(x@basis)
        t = panels.unit(np.cross(n,up))
        if t[0]<.35:
            continue
        p = n*(fb/np.linalg.norm(x)) - up*chart.h + t*np.median(wall.xyz@t)
        yield Landing(wall.xyz, up,p,t,n)


def _plane(landing,angle):
    a = np.deg2rad(angle)
    t = landing.t * np.cos(a) + landing.normal * np.sin(a)
    n = np.cross(landing.up,t)
    p = landing.p + n*np.median((landing.support-landing.p)@n)
    return p,t,n


def _quad(template,p,t,up,cam):
    near = p-.5*template.width*t
    far = p+.5*template.width*t
    xyz = np.array([near+up*template.height,far+up*template.height,far,near])
    need(xyz[:,2].min()>60., "projection_behind")
    return lines.projection(xyz,cam)


def _ncc(x,y):
    if x.size < 40 or min(x.std(),y.std()) < .22:
        return 0.
    a = (x-x.mean()).ravel()
    b = (y-y.mean()).ravel()
    return float((a@b)/np.sqrt((a@a)*(b@b)))


def _peak(left, field):
    response = cv2.matchTemplate(left,field,cv2.TM_CCOEFF_NORMED)
    y,x = np.unravel_index(int(response.argmax()),response.shape)
    if (x==0 or y==0 or x+1==response.shape[1] or y+1==response.shape[0]):
        return None
    def sub(lo,mid,hi):
        return float(.5*(hi-lo) / max(1.e-6,2.*mid-lo-hi))
    best = response[y,x]
    dx = sub(response[y,x-1],best,response[y,x+1])
    dy = sub(response[y-1,x],best,response[y+1,x])
    i,j = np.ogrid[:response.shape[0],:response.shape[1]]
    rival = response[(i-y)**2+(j-x)**2 > 9**2].max()
    shift = np.array([x+dx,y+dy]) - _PAD - 9
    return float(best),shift,float(best-rival)


def align(template, landing, images, cam, trace):
    # The wall came from target Q6 alone. Vary incidence about its measured
    # centre to account for uncertainty of the native wall normal. Pick just
    # one left-eye hypothesis before consulting held-out right texture.
    best = None
    for angle in (0.,-4.,4.,-8.,8.,-12.,12.):
        p,t,n = _plane(landing,angle)
        uv = _quad(template,p,t,landing.up,cam)
        if (np.ptp(uv[0,:,0])<18. or np.ptp(uv[0,:,1])<20.
                or cv2.contourArea(uv[0].astype('f'),oriented=True)<720.):
            continue
        pattern = _field(images[0],uv[0],_PAD)
        peak = _peak(pattern,template.fields[0])
        if peak is None:
            continue
        score,shift,margin = peak
        if best is None or score>best[0]:
            best = score,shift,margin,p,t,n
    need(best is not None, "no_warp")
    score,shift,margin,p,t,n = best
    trace["best_left"] = max(trace.get("best_left",-1.),score)
    need(score>.58 and margin>.10, "weak_or_repeated_print")
    up = landing.up
    p = p + (t*shift[0]*template.width - up*shift[1]*template.height)/(_SIZE-1)
    q = _quad(template,p,t,up,cam)
    need(np.all(q>[3.,3.]) and np.all(q<[636.,476.]),"cropped_print")
    held = _field(images[1],q[1],_PAD)
    probe = held[_PAD[1]:_PAD[1]+_SIZE,_PAD[0]:_PAD[0]+_SIZE][_MASK]
    reference = template.fields[1]
    rival = _ncc(reference, probe)
    trace["best_right"] = max(trace.get("best_right",-1.),rival)
    need(rival>.55, "other_eye_print")
    # The independent optimum must agree with the left-eye proposal.
    # No recentering or re-warping from these held-out cells is allowed.
    optimum = _peak(held,reference)
    need(optimum is not None and np.linalg.norm(optimum[1])<3.
         and optimum[2]>.08, "right_shift_conflict")
    agreement = [_ncc(a,b) for split in (1,0) for a,b in
                 zip(np.split(reference,2,axis=split),np.split(probe,2,axis=split),strict=True)]
    need(sum(x>.45 for x in agreement)>=3, "localized_marking")
    trace["prints"] += 1
    need(abs((p-landing.p) @ up) < .009*p[2]+3., "ground_gap")
    pose = p + template.local @ np.stack((t,up,n))
    return pose,float(min(score,rival))


def _cells(pts, cam, code, mask, axis):
    high = lines.facing(pts,cam)[:,axis]
    need(high.any(),"hidden_patch")
    a = int(lines.BITS[axis]*high[1])
    i,j = lines.BITS[lines.BITS!=lines.BITS[axis]]
    quad = lines.projection(pts[a+np.array([0,i,i+j,j])],cam)[0]
    # Erode the measured face, never the disparity. A minimum 13 px strip
    # avoids promoting a single row of mixed foreground/background windows.
    base = np.zeros_like(mask,'u1')
    cv2.fillConvexPoly(base,np.rint(quad*16.).astype('i'),1,shift=4)
    inside = cv2.erode(base,np.ones((13,13),'u1')).view(bool)
    y,x = np.nonzero(inside & mask & (code>0) & (code<6144))
    need(len(x)>=20, "few_native_samples")
    cell = (y//8)*80+x//8
    order = np.argsort(cell*8192 + code[y,x].astype(int))
    _,start,count = np.unique(cell[order], return_index=True,return_counts=True)
    selected = order[start[count>=3] + count[count>=3]//2]
    need(len(selected)>=6, "few_tiles")
    xy = np.c_[x[selected],y[selected]]
    need(np.linalg.norm(np.ptp(xy,axis=0))>18., "unspread_tiles")
    ray = panels.rays(xy,cam)
    value = code[y[selected],x[selected]]/64.-cam["d_cx"]
    normal = panels.unit(pts[lines.BITS[axis]]-pts[0])
    pred = cam["fx"] * cam["baseline_mm"] * (ray @ normal)/(normal @ pts[a])
    need(np.isfinite(pred).all() and np.median(abs(pred-value))<.22
         and np.mean(abs(pred-value)<.32)>=.6, "native_mismatch")
    return ray,value,pred


def _reject_flat(a,b):
    # Alternate spatial blocks and fit any affine disparity plane, not just
    # an upright one. Use the same original rays on both hypotheses. A flat
    # print cannot win because the face template resembles a known package.
    rays = np.vstack([a[0],b[0]])
    code = np.r_[a[1],b[1]]
    pred = np.r_[a[2],b[2]]
    first = np.arange(len(code))<len(a[1])
    train = np.zeros(len(code), bool)
    for member in (first,~first):
        ids = np.flatnonzero(member)
        order = np.argsort(rays[ids,0]+.67*rays[ids,1])
        train[ids[order[::2]]]=True
    gains=[]
    for part in (train,~train):
        wt = np.ones(len(code))
        for _ in range(5):
            for row in (first,~first):
                take = row & part
                wt[take] /= np.linalg.norm(wt[take])
            x = rays[part]*wt[part,None]
            plane,_,rank,_ = np.linalg.lstsq(x,code[part]*wt[part],rcond=None)
            need(rank==3,"flat_rank")
            residual = rays @ plane - code
            wt = 1./np.hypot(1.,residual/.18)
        delta = []
        for row in (first,~first):
            test = row & ~part
            delta.append(np.median(abs(residual[test])) - np.median(abs(pred[test]-code[test])))
        gains.append(float(np.mean(delta)))
    need(min(gains)>2./64., "single_plane_sufficient")
    return min(gains)


def depth(pts, cam, slots, main, trace):
    primary = [_cells(pts, cam, q, valid, main) for q,valid in slots]
    trace["primary_q6"] += 1
    # Never use a lack of a second witness as evidence for an invisible side.
    reason = "missing_second_plane"
    for axis in range(3):
        if axis==main or not lines.facing(pts,cam)[:,axis].any():
            continue
        try:
            secondary = [_cells(pts,cam,q,valid,axis) for q,valid in slots]
            gains = [_reject_flat(a,b) for a,b in zip(primary,secondary,strict=True)]
            return dict(challenge_axis=axis,flat_gain_px=min(gains),
                        primary_cells=min(len(a[1]) for a in primary),
                        other_cells=min(len(b[1]) for b in secondary))
        except measure.NUMERIC as exc:
            reason = str(exc)
    raise ValueError("other_"+reason)


def solve(frames, cam, gallery):
    trace = dict(walls=0,checks=0,prints=0,primary_q6=0)
    failures = Counter()
    try:
        moving = burst.check([(f["raw_left"].copy(),f["raw_right"].copy()) for f in frames])
        need(moving<=1., "moving_target")
        ev = native.Evidence(frames)
        chart,_ = support.fit(ev,cam,moving)
        target = eyes(frames)
        anchors = list(_uprights(ev,chart,cam))
        trace["walls"] = len(anchors)
        need(anchors, "no_upright_candidate")
        verified = []
        for landing in anchors:
            for source,group in enumerate(gallery):
                for model in group:
                    trace["checks"] += 1
                    try:
                        pts,quality = align(model,landing,target,cam,trace)
                        side = lines.basis(pts)[1]
                        result = measure.geometry(side[[1,2,0]],pts,cam)
                        challenge = depth(pts,cam,[(ev.med[i],ev.pairs[i]) for i in (1,2)],
                                          model.axis,trace)
                        visibility.check(frames,cam,result)
                        solid_evidence.outside(result,cam,ev.observed)
                        verified.append((quality,source,result,challenge))
                    except measure.NUMERIC as exc:
                        failures[str(exc)[:72]] += 1
        trace["rejected"] = dict(failures)
        need(verified, "no_verified_pose")
        quality,source,answer,check = max(verified,key=lambda item:item[0])
        for _,_,alternative,_ in verified:
            err = np.abs(np.log(np.array(alternative["dims"])/answer["dims"]))
            need(err.max()<.035 and np.linalg.norm(
                np.array(alternative["xyz"])-answer["xyz"])<.03*answer["xyz"][2],
                "competing_gallery_matches")
        trace.update(source_index=source,quality=quality,**check)
        return answer,trace
    except measure.NUMERIC as exc:
        return dict(reason=str(exc)[:80] or "no_verified_pose"),trace
