"""Can the lid texture independently resolve height across three turns?

Research only. Fixed base, wall directions and calibration from an existing
joint proposal. Never produce a measurement, relax a Q6 veto or use labels.
Each trial projects the same physical patch into both eyes in all three poses.
"""
from dataclasses import dataclass
from itertools import combinations

import cv2
import numpy as np

from ...panels import need
from ...joint import lines
from .. import hd_probe

PAIRS = tuple(combinations(range(3),2))
STEPS = np.linspace(-1.,1.,17)
ZERO = len(STEPS)//2
U,V = np.meshgrid(np.linspace(-.45,.45,73),np.linspace(-.45,.45,41))
UV = np.column_stack((U.ravel(),V.ravel()))
OUTLINE = np.array([[-.5,-.5],[.5,-.5],[.5,.5],[-.5,.5]])


@dataclass(frozen=True)
class Lid:
    base: np.ndarray
    up: np.ndarray
    plane: np.ndarray
    height: float


def pose(models, cam):
    need(len(models)==3,"three_poses")
    lids = []
    for model in models:
        xyz = np.asarray(hd_probe.geometry(model,cam)["corners"])
        axes,span = lines.basis(xyz)
        need(lines.facing(xyz,cam)[1,0],"roof_hidden")
        need(max(span[1:])>1.05*min(span[1:]),"square_orientation")
        u = axes[1+np.argmax(span[1:])]
        if lids:
            previous = lids[-1].plane[0]
            c = float(previous@u/np.linalg.norm(previous))
            need(.17<abs(c)<.99,"ambiguous_turn")
            u = u if c>0. else -u
        up = axes[0]
        plane = np.array([u*max(span[1:]),np.cross(up,u)*min(span[1:])])
        base = xyz[::2].mean(0)
        lid = Lid(base,up,plane,float(span[0]))
        if lids:
            prior = lids[0]
            need(np.linalg.norm(up-prior.up)<1e-5 and abs(lid.height-prior.height)<.01
                 and np.allclose(np.linalg.norm(plane,axis=1),np.linalg.norm(prior.plane,axis=1),
                                 atol=.01,rtol=0.) and abs(up@(base-prior.base))<.01,
                 "not_common_support")
        lids.append(lid)
    return lids


def raised(models, cam, delta):
    """An unapproved alternative for *paired scoring*. Keep all four feet."""
    adjusted = []
    for model in models:
        xyz = np.array(model["corners"],float)
        up = lines.basis(xyz)[0][0]
        xyz[1::2] += up*delta
        adjusted.append(dict(hd_probe.geometry(dict(corners=xyz),cam), method="walls"))
    return adjusted


def uv(points,cam,eye):
    p = points-[eye*cam["baseline_mm"],0.,0.]
    need((p[...,2]>0.).all(),"behind_eye")
    return p[...,:2]/p[...,2,None]*[cam["fx"],cam["fy"]]+[cam["cx"]-eye*cam["d_cx"],cam["cy"]]


def interior(quad,xy):
    d = np.roll(quad,-1,axis=0)-quad
    n = d[:,[1,0]]*[-1.,1.]/np.linalg.norm(d,axis=1)[:,None]
    sense = np.sign(((quad.mean(0)-quad)*n).sum(1))
    # All four taps of bilinear interpolation must be inside this plane.
    return (((xy[...,None,:]-quad)*n).sum(-1)*sense > np.abs(n).sum(1)).all(-1)


def charts(lids,cam):
    limit = .03*lids[0].height
    for lid in lids:
        edge = lid.base+lid.height*lid.up+OUTLINE@lid.plane
        for eye in (0,1):
            xy = uv(edge,cam,eye)
            speed = np.max(np.linalg.norm(uv(edge+lid.up,cam,eye)-xy,axis=1))
            gap = abs(float(cv2.contourArea(xy.astype("f"))))
            gap /= np.linalg.norm(np.roll(xy,-1,axis=0)-xy,axis=1).max()
            limit = min(limit,min(3.,.2*gap)/max(speed,1.e-6))
    need(limit>0.,"no_search_band")
    heights = STEPS*limit
    keep = np.ones(len(UV),bool)
    maps = []
    for lid in lids:
        top = lid.base+lid.height*lid.up
        edge = top+OUTLINE@lid.plane
        points = (top+UV@lid.plane)[None]+heights[:,None,None]*lid.up
        pair = []
        for eye in (0,1):
            locations = uv(points,cam,eye)
            # Fixed samples over the entire sweep. A candidate must not win
            # merely because it projected some pixels off the visible lid.
            for i in (0,ZERO,-1):
                for outline in (edge,edge+heights[i]*lid.up):
                    keep &= interior(uv(outline,cam,eye),locations[i])
            pair.append(locations.astype("f"))
        maps.append(pair)
    keep &= keep[::-1].copy()
    need(keep.sum()>=100 and min(np.ptp(UV[keep],axis=0))>=.16,"insufficient_lid_interior")
    return heights,keep,maps


def validate(images,cam):
    need(len(images)==3 and all(len(pair)==2 for pair in images),"three_stereo_pairs")
    views = [im for pair in images for im in pair]
    need(all(im.shape==(cam["height"],cam["width"]) and im.dtype==np.uint8
             and not im.flags.writeable for im in views),"holdout_format")
    need(all(not np.shares_memory(a,b) and not np.array_equal(a,b)
             for a,b in combinations(views,2)),"reused_eye")


def different(train,check):
    need(all(not np.shares_memory(a,b) and not np.array_equal(a,b)
             for pair in train for a in pair for other in check for b in other),
         "reused_temporal_half")


def samples(image,coords):
    return cv2.remap(image,coords, None, cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT).astype(float)


def centre(x,basis):
    # Remove planar irradiance gradients before asking for texture alignment.
    residual = x-(x@basis)@basis.T
    size = np.linalg.norm(residual,axis=-1,keepdims=True)
    need(np.min(size)>3.*np.sqrt(x.shape[-1]),"textureless_lid")
    return residual/size


def optical(grid, images,cam):
    validate(images,cam)
    heights,keep,maps = grid
    Q = np.linalg.qr(np.column_stack((np.ones(keep.sum()),UV[keep])))[0]
    vec = np.asarray([[centre(samples(im,gridmap[:,keep]),Q)
                       for im,gridmap in zip(pair,xy,strict=True)]
                       for pair,xy in zip(images,maps,strict=True)])
    aligned = np.vstack([(vec[i]*vec[j]).sum(-1) for i,j in PAIRS])
    flipped = np.vstack([(vec[i]*vec[j,...,::-1]).sum(-1) for i,j in PAIRS])
    return aligned,flipped


def stats(grid, scores, *, fixed=None):
    offsets,keep,_ = grid
    aligned,flipped = scores
    best = int(np.argmax(aligned.mean(0))) if fixed is None else int(fixed)
    need(0<=best<len(offsets),"bad_probe")
    winners = aligned.argmax(1)
    delta = float(offsets[best])
    gains = aligned[:,best]-aligned[:,ZERO]
    margin = aligned[:,best]-flipped.max(1)
    reason = "ok"
    if aligned[:,best].min()<.40:
        reason = "weak_transfer"
    elif margin.min()<.10:
        reason = "competing_orientation"
    elif best in (0,len(offsets)-1):
        reason = "outside_search"
    elif best==ZERO or not np.all((winners-ZERO)*(best-ZERO)>0):
        reason = "inconsistent_sign"
    elif gains.min()<=.002:
        reason = "weak_change"
    return dict(column=best,step_mm=float(offsets[ZERO+1]),delta_mm=delta,
                samples=int(keep.sum()),minimum_ncc=float(aligned[:,best].min()),
                margin=float(margin.min()),minimum_gain=float(gains.min()),
                mean_gain=float(gains.mean()),reason=reason)


def wall_test(lids,cam,grid,images,column):
    """Can a side plane extended past its top edge explain the same texture?

    Intersect each *source* ray with a visible side, then carry that point in
    the box's own coordinates to another pose. Do not re-match the target.
    """
    sweep,keep,maps = grid
    basis = np.linalg.qr(np.column_stack((np.ones(keep.sum()),UV[keep])))[0]
    gaps = []
    for i,j in PAIRS:
        src,dst = lids[i],lids[j]
        top = src.base + (src.height+sweep[column])*src.up+UV[keep]@src.plane
        for eye in (0,1):
            A = centre(samples(images[i][eye],maps[i][eye][column:column+1,keep]),basis)[0]
            B = centre(samples(images[j][eye],maps[j][eye][column:column+1,keep]),basis)[0]
            origin = np.array([eye*cam["baseline_mm"],0.,0.])
            rivals = []
            for k in range(2):
                def coordinate(lid):
                    row = lid.plane[k]
                    return (origin-lid.base)@row/(row@row)
                a,b = coordinate(src),coordinate(dst)
                if min(abs(a),abs(b))<=.5 or a*b<=0.:
                    continue
                tau = (.5*np.sign(a)-a)/(UV[keep,k]-a)
                on_wall = origin+tau[:,None]*(top-origin)-src.base
                local = (on_wall@src.plane.T)/np.square(src.plane).sum(1)
                raised = dst.base+local@dst.plane+(on_wall@src.up)[:,None]*dst.up
                xy = uv(raised,cam,eye)
                if not ((xy>=1.).all() and (xy<[cam["width"]-2,cam["height"]-2]).all()):
                    continue
                raw = samples(images[j][eye],xy.astype("f")[None])[0]
                ac = raw-(raw@basis)@basis.T
                # Uniform extrapolations cannot supply a high correlation.
                rivals.append(float(A@ac/max(np.linalg.norm(ac),3.*np.sqrt(len(ac)))))
            need(rivals,"no_wall_control")
            gaps.append(float(A@B)-max(rivals))
    return min(gaps)


def propose(models, cam, train, check):
    """Fit only on the first four pairs. The second four can only veto."""
    result = dict(diagnostic_only=True,metric_authorized=False,release=False,proposal=False)
    try:
        lids = pose(models,cam)
        grid = charts(lids,cam)
        a = stats(grid,optical(grid,train,cam))
        result["fit"] = a
        different(train,check)
        b = stats(grid,optical(grid,check,cam),fixed=a["column"])
        result["verify"] = b
        result["reason"] = a["reason"] if a["reason"]!="ok" else b["reason"]
        if result["reason"]=="ok":
            result["wall_margin"] = wall_test(lids,cam,grid,check,a["column"])
            need(result["wall_margin"]>=.10,"competing_wall")
            result["proposal"] = True
    except (ValueError,cv2.error,np.linalg.LinAlgError) as ex:
        result["reason"] = str(ex)[:80]
    return result
