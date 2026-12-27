"""Fast geometric coverage for a suggested *new* stop. No image or Q6 synthesis.

At a fixed plane the nominal right coordinate is affine in the left location.
Intersect its support with the left eye interval on each integer scanline.
Only the two endpoints per row are needed: a local face coordinate is a
fractional linear function along the row, monotone in front of the camera.
"""
import numpy as np

from ...quality import pose_advice as turns, replicate
from ...panels import need
from ..continuity import borders as b


def _constraints(quad, x_pad):
    edges = np.roll(quad, -1, axis=0) - quad
    n = edges[:, ::-1] * [-1., 1.]
    length = np.linalg.norm(n, axis=1)
    need(length.min() > 1.e-5, "degenerate_wall")
    n /= length[:, None]
    side = np.sign(((quad.mean(0)-quad)*n).sum(1))
    need(abs(side.sum()) == 4., "nonconvex_wall")
    n *= side[:, None]
    # Strictly inside the entire 13x11 aperture plus the half-pixel boundary.
    offset = -(quad*n).sum(1) - abs(n) @ [6.5+x_pad, 5.5]
    return np.column_stack((n, offset))


def _extent(pose, cam, axis, *, pad=0.):
    """Count all feasible integer centers without constructing a dense mask.

    pad is an extra horizontal uncertainty allowance in the right eye only.
    With pad=0 the convention matches continuity.footprint._tiles, apart
    from a conservative 1e-9 px dead zone on a strict boundary.
    """
    empty = dict(n=0, span=[0., 0.], sufficient=False)
    need(axis in (0, 1) and np.isfinite(pad) and 0. <= pad <= 1., "invalid_guard")
    w, h = cam["width"], cam["height"]
    normal = pose.axes[axis]
    dist = normal@pose.center + .5*pose.lengths[axis]
    if dist >= -.01 or dist >= cam["baseline_mm"]*normal[0]-.01:
        return empty
    left, right = b.projection(pose.xyz()[pose.panel(axis)], cam)
    low = max(8, int(np.ceil(left[:, 1].min())))
    high = min(h-9, int(np.floor(left[:, 1].max())))
    if high < low:
        return empty
    f = np.array([cam["fx"], cam["fy"]])
    center = np.array([cam["cx"], cam["cy"]])
    # d = (fx*B / plane_offset) * n . ray(u,v) + d_cx
    uv = normal[:2]/f
    d = np.array([*uv, normal[2]-uv@center]) * (cam["fx"]*cam["baseline_mm"]/dist)
    d[2] += cam["d_cx"]
    xt = np.array([1., 0., 0.])-d
    right_half = _constraints(right, pad)
    right_half -= right_half[:, :1]*d
    constraints = np.vstack((_constraints(left, 0.), right_half))
    constraints[:, 2] -= 1.e-9
    # Right sensor aperture [8, width-8). A nonzero pad must also fit there.
    constraints = np.vstack((constraints, xt-[0., 0., 8.+pad-1.e-9],
                             -xt+[0., 0., w-8.-pad]))
    a, b0, c = constraints.T
    y = np.arange(low, high+1)
    rest = y[:, None]*b0+c
    lo = np.full(y.size, 8.)
    hi = np.full(y.size, w-9.)
    valid = np.ones(y.size, bool)
    for i, dx in enumerate(a):
        if abs(dx) < 1.e-14:
            valid &= rest[:, i] > 0.
        elif dx > 0.:
            np.maximum(lo, np.floor(-rest[:, i]/dx)+1., out=lo)
        else:
            np.minimum(hi, np.ceil(-rest[:, i]/dx)-1., out=hi)
    valid &= lo <= hi
    if not valid.any():
        return empty
    count = int((hi[valid]-lo[valid]+1).sum())
    x = np.concatenate((lo[valid], hi[valid]))
    points = np.column_stack((x, np.tile(y[valid], 2)))
    rays = np.column_stack(((points-center)/f, np.ones(len(x))))
    denom = rays @ normal
    need(np.max(denom) < 0., "ray_at_infinity")
    local = ((rays*(dist/denom)[:, None]-pose.center) @ pose.axes.T)/pose.lengths
    span = np.ptp(local[:, [1-axis, 2]], axis=0)
    return dict(n=count, span=span.tolist(), sufficient=bool(count>=4 and span.min()>=.25))


def _orient(pose, axes, cam):
    a = axes.copy()
    mid = np.array([cam["baseline_mm"]*.5, 0., 0.])
    a[:2] *= np.where(a[:2] @ (mid-pose.center)>0., 1., -1.)[:, None]
    return b.Pose(pose.center, a, pose.lengths)


def report(corners, cam):
    """Small advisory record after an already checked guided visit.

    Does not change the measurement, compare models, or consume new frames.
    Existing guided turns keep their stricter history and separation checks.
    """
    camera = {"width":640, "height":480, **cam}
    need(("width" in cam)==("height" in cam) and
         (camera["width"], camera["height"]) in ((640,480),(1280,720)), "unsupported_size")
    pose = b.Pose.read(dict(corners=corners), camera)
    walls = [_extent(pose, camera, k) for k in (0, 1)]
    fractions = np.array([r["span"] for r in walls])
    i, dim = np.unravel_index(fractions.argmin(), (2,2))
    return dict(diagnostic_only=True, verified_depth=False, sufficient=all(
        r["sufficient"] for r in walls), count_min=min(r["n"] for r in walls),
        limited_face="short" if i==0 else "long", direction="across" if dim==0 else "height",
        min_fraction=float(fractions[i,dim]))


def suggest(model, cam):
    """Offer a retake cue only when one wall lacks geometric support.

    Do not accept or revoke an observation here. This is not the three-pose
    novelty test. All physical measurements still need original Q6, visibility,
    station checks, the same-item witness and an independent capture.
    """
    return _forecast(model, cam, replicate.Measurement.read(model, cam))


def _forecast(model, cam, measurement):
    cam = dict(cam)
    size = cam.get("width", 640), cam.get("height", 480)
    need(("width" in cam)==("height" in cam) and
         all(isinstance(n, (int, np.integer)) for n in size)
         and size in ((640,480), (1280,720)), "unsupported_size")
    cam.update(width=int(size[0]), height=int(size[1]))
    pose = b.Pose.read(model, cam)
    safe, away, aperture, _, _ = turns.sweep(model["corners"], cam, [measurement])
    out = dict(diagnostic_only=True, simulated=True, accuracy_verified=False,
               metric_authorized=False, accepted=False, cue=None)
    if not safe[turns.LIMIT]:
        return dict(out, reason="out_of_view_or_range")
    current = [_extent(pose, cam, k) for k in (0, 1)]
    out["current"] = current
    if all(v["sufficient"] for v in current):
        return dict(out, reason="area_available")
    # All +/-5 degree endpoints must be reachable with the same instruction,
    # at least 22 px of net wall width and complete support in both eyes.
    ids = turns.LIMIT + np.rint(turns.CANDIDATES/turns.STEP).astype(int)
    r = int(turns.TOLERANCE/turns.STEP)
    window = ids[:,None] + np.arange(-r, r+1)
    width = aperture[window].min(1)
    possible = (safe[window] & away[window]).all(1) & (width >= turns.MIN_SPAN)
    axes = turns.turn(pose.axes, pose.axes[2])
    cache = {}
    for i in sorted(np.flatnonzero(possible), key=lambda j: (-width[j], abs(turns.CANDIDATES[j]))):
        margin, count = 1., cam["width"]*cam["height"]
        for idx in window[i]:
            if idx not in cache:
                alt = _orient(pose, axes[idx], cam)
                cache[idx] = [_extent(alt, cam, k, pad=.5) for k in (0, 1)]
            rows = cache[idx]
            if not all(v["sufficient"] for v in rows):
                break
            margin = min(margin, *(min(v["span"]) for v in rows))
            count = min(count, *(v["n"] for v in rows))
        else:
            delta = int(turns.CANDIDATES[i])
            out["cue"] = dict(away="right" if delta>0 else "left", angle_deg=abs(delta),
                             hand_deg=turns.TOLERANCE, min_extent=margin,
                             min_count=count, min_face_px=float(width[i]))
            return dict(out, reason="retry_turn")
    return dict(out, reason="no_safe_turn")
