"""Numerical receipts for an operator-declared rotation of ONE upright parcel.

Standing in front of two different cartons bearing identical printing is not
an identity test. Opening a guided session is an explicit same-item promise.
No snapshot, label, pose prior or dimension catalogue enters this module.
"""
import math

import numpy as np

from ..panels import need
from ..quality import replicate, repeat_projection, pose_advice

MIN_SEPARATION = 15.
MAX_SPREAD = .08


def bearing(item):
    # Agreement on the vertical axis is required before considering yaw.
    u, v, _ = item.facing
    need(math.hypot(u, v) > .25, "steep_sight")
    return math.degrees(math.atan2(abs(u), abs(v)))


def distinct(old, new):
    """A mirrored view has exactly the same angular leverage."""
    d = abs(bearing(new) - bearing(old))
    if min(old.spans[0]/old.spans[1], new.spans[0]/new.spans[1]) <= 1.+MAX_SPREAD:
        # The two bottom edges of a nearly square base can trade names.
        d = min(d, abs(bearing(new) + bearing(old) - 90.))
    return d


def novelty(old, new):
    for past in old:
        need(all(max(a,b)/min(a,b) <= 1.+MAX_SPREAD for a,b in zip(past.spans,new.spans)),
             "different_shapes")
        need(distinct(past,new) >= MIN_SEPARATION, "repeat_bearing")


def contrast(dims):
    """Three robust log spans plus three scale-free median log ratios.

    Solve the equal-row-norm least squares system. A uniform range error
    cancels in a ratio. This is a cross-check, never a fourth measurement.
    """
    s = np.asarray(dims, float)
    need(s.shape == (3,3) and np.isfinite(s).all() and np.min(s) > 0.
         and (s[:,0] >= s[:,1]).all(), "invalid_spans")
    eye = np.eye(3)
    a = np.vstack((eye, (eye - np.roll(eye,1,axis=0))/np.sqrt(2.)))
    z = np.log(s)
    x = np.linalg.lstsq(a, np.median(z @ a.T,axis=0), rcond=None)[0]
    alt = np.exp(np.clip(x, z.min(0), z.max(0)))
    need(alt[0] >= alt[1], "axis_ambiguity")
    return alt


def summarize(items, corners, cam):
    """Never return camera coordinates. The report is about one set of spans."""
    check = replicate.compare(items)
    need(check["ok"], check["reason"])
    check["projection"] = repeat_projection.check(corners, check["median_mm"], cam)
    check["views_deg"] = [bearing(v) for v in items]
    spans = [v.spans for v in items]
    check["individual_volumes_cm3"] = [float(np.prod(row)/1000.) for row in spans]
    alt = contrast(spans)
    check["aspect_check"] = dict(spans_mm=alt.tolist(), volume_cm3=float(np.prod(alt)/1000.),
                                 max_change_mm=float(np.max(np.abs(alt-check["median_mm"]))),
                                 projection=repeat_projection.check(corners, alt, cam),
                                 diagnostic_only=True)
    # Don't present an unchecked smoothed size as a confirmed model.
    check["show_model"] = bool(check["projection"]["compatible"])
    return check


def plan(corners, cam, previous):
    """Protect a third opening before taking the second view.

    Search discrete physical turns and the continuous half-degree trajectory
    in both eyes. Endpoint angular errors include a five-degree hand tolerance.
    Replan after the next *measured* pose. The second turn is never assumed.
    """
    from ..optics.projective import Pose
    q = pose_advice
    need(len(previous) in (1,2), "invalid_visit_count")
    safe, sign, span, _, _ = q.sweep(corners, cam, previous)
    pose = Pose.read(corners, cam)
    view = pose.center - [.5*cam["baseline_mm"],0.,0.]
    axes = q.turn(pose.axes, pose.axes[0])
    k = 1 if pose.side[1] >= pose.side[2] else 2
    yaw = np.degrees(np.arctan2(abs(axes[:,k] @ view), abs(axes[:,3-k] @ view)))
    nearly = any(v.spans[0]/v.spans[1] <= 1.+MAX_SPREAD for v in previous)

    def gap(a, b):
        delta = np.abs(a-b)
        return np.minimum(delta, np.abs(a+b-90.)) if nearly else delta

    ids = q.LIMIT + np.rint(q.CANDIDATES/q.STEP).astype(int)
    radius = int(q.TOLERANCE/q.STEP)
    window = ids[:,None]+np.arange(-radius, radius+1)
    aperture = span[window].min(1)
    clearance = np.min([gap(yaw[window],bearing(x)).min(1) for x in previous], axis=0)
    possible = safe[window].all(1) & (aperture >= q.MIN_SPAN) & (clearance >= MIN_SEPARATION)
    first = possible & sign[window].all(1) & (abs(q.CANDIDATES)>=20)
    if not first.any():
        return None
    # Conservative separation for every combination of two bounded hand errors.
    # Keep a usable immediate cue even if there is no guaranteed third pose.
    future = np.zeros(len(ids))
    if len(previous)==1:
        for i in np.flatnonzero(first):
            all_gap = gap(yaw[window[i]][None,:,None], yaw[window][:,None,:]).min((1,2))
            reach = abs(q.CANDIDATES[i]-q.CANDIDATES) <= 60-q.TOLERANCE
            legal = possible & reach & (all_gap >= MIN_SEPARATION)
            if legal.any():
                future[i] = np.minimum(aperture[i], aperture[legal]).max()
    candidates = np.flatnonzero(first)
    best = max(candidates, key=lambda i:(future[i]>0, future[i],
                    min(clearance[i], MIN_SEPARATION+q.TOLERANCE), aperture[i],
                    -abs(q.CANDIDATES[i])))
    turn = int(q.CANDIDATES[best])
    return dict(away="right" if turn>0 else "left", angle_deg=abs(turn),
                min_face_px=int(np.floor(aperture[best])),
                separation_deg=int(np.floor(clearance[best])), tolerance_deg=q.TOLERANCE,
                future_opening=bool(future[best]), simulated=True, accuracy_verified=False)
