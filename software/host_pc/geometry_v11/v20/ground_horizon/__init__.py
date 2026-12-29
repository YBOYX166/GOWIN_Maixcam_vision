"""Does structural perspective independently constrain a disparity offset?

Assumptions under test: the support is flat, the optical vertical is normal
to it, and a second family of straight lines is parallel to the support.
All four optical observations must agree before reporting even a diagnostic
candidate. No modified Q6, corrected camera or metric measurement is returned.
"""
from dataclasses import dataclass

import numpy as np

from ... import burst, field_support, measure
from ...panels import need
from .. import hd_probe, wire
from . import optics

LIMIT_PX = .10
MODES = tuple(optics.AXES)


@dataclass(frozen=True)
class Plane:
    coefficients: np.ndarray
    covariance: np.ndarray
    split: np.ndarray


@dataclass(frozen=True)
class Estimate:
    offset: float
    sensitivity: float
    split_delta: float


def plane_from_points(rays,observed,model,sigma,parity):
    """Condition the three floor parameters on the native inlier subset.

    An optimistic linear sensitivity, with spatial disagreement reported
    separately. The checkerboard partitions share the initial plane proposal.
    """
    keep = abs(rays@model-observed)<np.clip(.013*observed,.12,.5)
    h,y,group = rays[keep],observed[keep],parity[keep]
    parts = []
    need(len(h)>=50 and np.linalg.cond(h)<100.,"weak_ground")
    for i in (0,1):
        design,target = h[group==i],y[group==i]
        need(len(target)>=20 and np.linalg.cond(design)<100.,"sparse_floor_split")
        estimate,_,rank,_ = np.linalg.lstsq(design,target,rcond=None)
        need(rank==3,"degenerate_floor_split")
        parts.append(estimate)
    covariance = np.linalg.inv(h.T@h)*max(1./64.,float(sigma))**2
    need(model[1]>0. and np.isfinite(covariance).all(),"nonphysical_plane")
    return Plane(model,covariance,np.asarray(parts))


def _ground(frames,cam,box):
    q = np.stack([f["disp_q"] for f in frames])
    conf = np.stack([f["conf"] for f in frames])
    x,y,w,h = box
    # This is the scratch copy only. The sensor evidence stays read-only.
    conf[:,y:y+h,x:x+w] = 0x10
    model,quality = field_support.one(q,conf,cam)
    rays,d,x,y,_ = field_support.pool(q,conf,cam)
    return plane_from_points(rays,d,model,quality["sigma_px"],(x//12+y//12)%2)


def _sigma(u,cv):
    return float(max(0.,u@cv@u)**.5)


def observe(plane,family):
    """Propagate an endpoint perturbation and a floor disparity perturbation.

    For r=(x,y,1), d-d_cx=P.r. With a constant horizontal bias delta,
    P-delta*ez is parallel to the floor normal. Orthogonal rays and a
    vertical ray therefore provide separate ways to test the same scalar.
    """
    p = plane.coefficients
    v = family.direction
    if family.mode=="vertical":
        need(v[1]==1.,"unscaled_gravity")
        u = np.array([0.,-v[2],1.])
        grad = np.array([0.,0.,-p[1]])
    else:
        need(family.mode=="horizontal" and v[2]==1.,"infinite_horizontal")
        u = v
        grad = p
    variance = _sigma(u,plane.covariance)**2 + _sigma(grad,family.covariance)**2
    return Estimate(float(p@u),float(np.sqrt(variance)),float(np.ptp(plane.split@u)))


def challenge(plane,vertical,horizontal):
    """The independently fitted vanishing directions must actually agree."""
    p = plane.coefficients
    g,v = vertical.direction,horizontal.direction
    need(vertical.mode=="vertical" and horizontal.mode=="horizontal" and
         not set(vertical.ids).intersection(horizontal.ids),"overlapping_lines")
    roll = np.array([1.,-g[0],0.])
    drift = np.hypot(_sigma(roll,plane.covariance),p[1]*np.sqrt(max(0.,vertical.covariance[0,0])))
    need(abs(p@roll)<=3.*drift+1.e-9,"incompatible_roll")
    sd = np.hypot(_sigma(v,vertical.covariance),_sigma(g,horizontal.covariance))
    need(abs(g@v)<=3.*sd+1.e-9,"nonorthogonal_directions")


def consensus(readings):
    """A bound on any one view cannot be averaged away by correlated repeats."""
    need(len(readings)==4 and all(set(row)==set(MODES) for row in readings),"incomplete_readings")
    all_values = [r for row in readings for r in row.values()]
    need(all(np.isfinite([v.offset,v.sensitivity,v.split_delta]).all()
             and 0.<=v.sensitivity<=LIMIT_PX for v in all_values),"weak_leverage")
    need(all(0.<=v.split_delta<=LIMIT_PX for v in all_values),"floor_split_disagreement")
    z = np.array([v.offset for v in all_values])
    need(np.ptp(z)<=LIMIT_PX,"temporal_or_optical_disagreement")
    return dict(offset_px=float(np.median(z)), max_sensitivity_px=max(v.sensitivity for v in all_values),
                spread_px=float(np.ptp(z)), diagnostic_only=True, publishable=False,
                metric_authorized=False, accuracy_verified=False)


def _rectangle(cam,box,eye):
    w,h = cam["width"],cam["height"]
    if not box or "corners" not in box:
        return (w//4,h//8,w//2,3*h//4)
    uv = np.asarray(box[eye],float)
    need(uv.shape==(8,2) and np.isfinite(uv).all(),"missing_silhouette")
    start = np.clip(np.floor(uv.min(0))-24,0,[w,h]).astype(int)
    stop = np.clip(np.ceil(uv.max(0))+25,0,[w,h]).astype(int)
    need(np.min(stop-start)>0,"empty_exclusion")
    return tuple(map(int,(*start,*(stop-start))))


def diagnose(frames,cam,box=None):
    """Return observability and rejection reasons, not new calibration data."""
    cam = hd_probe.camera(cam)
    need(len(frames)==8 and all(f.dtype==wire.DTYPE and not f.flags.writeable and
         f.shape==(cam["height"],cam["width"]) for f in frames),"expected_static_window")
    need(burst.check([(f["raw_left"],f["raw_right"]) for f in frames])<=1.,"motion")
    mask = [_rectangle(cam,box,k) for k in ("left","right")]
    planes,rows,tests = [],[],[]
    for part in (frames[:4],frames[4:]):
        try:
            plane = _ground(part,cam,mask[0])
        except measure.NUMERIC as err:
            plane = None
            planes.append(str(err)[:60])
        else:
            planes.append("ok")
        for camera,name in enumerate(("left","right")):
            # One grayscale accumulator and one LSD at a time, no image retained.
            image = sum((f[name].astype(np.uint16) for f in part))
            image = np.rint(image*.25).astype(np.uint8)
            lines = optics.background_lines(image,mask[camera])
            del image
            found,values,record = {},{},dict(lines=len(lines))
            for mode in MODES:
                try:
                    family = optics.fit(lines,cam,camera,mode)
                    found[mode] = family
                except measure.NUMERIC as err:
                    record[mode] = str(err)[:60]
                    continue
                record[mode] = "ok"
                if plane is not None:
                    val = observe(plane,family)
                    record[mode+"_sensitivity_px"] = val.sensitivity
                    values[mode] = val
            if plane is None:
                record["joint"] = "ground_missing"
            elif len(found)<2:
                record["joint"] = "missing_direction"
            else:
                try:
                    challenge(plane,found["vertical"],found["horizontal"])
                except measure.NUMERIC as err:
                    record["joint"] = str(err)[:60]
                else:
                    record["joint"] = "ok"
                    rows.append(values)
            tests.append(record)
    first = next((t["joint"] for t in tests if t["joint"]!="ok"),"ok")
    result = dict(ground=planes, tests=tests, reason=first, candidate=None,
                  diagnostic_only=True, publishable=False, metric_authorized=False,
                  accuracy_verified=False)
    if first=="ok":
        try:
            result["candidate"] = consensus(rows)
        except measure.NUMERIC as err:
            result["reason"] = str(err)[:60]
    return result
