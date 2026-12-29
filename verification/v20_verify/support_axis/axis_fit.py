"""Diagnostic two-plane height using the disparity *ratio* to the adjacent wall.

Input is the immutable burst and its reviewed, floor-aware Initial from
duel_run.anchors. Nothing here discovers a box, supplies absolute scale,
changes a disparity, accepts a station measurement or opens an archive.
"""
import cv2
import numpy as np

from geometry_v11 import measure, panels
from geometry_v11.joint import lines
from geometry_v11.panels import need
from geometry_v11.quality import solid_evidence, visibility


# Sample independent left image rows. Search is in nominal image pixels,
# converted to vertical distances by the *current* model's angular size.
OFFSETS = np.arange(-6., 6.01, .25)
TAPS = np.arange(-3, 4)


def _walls(v, cam, observed):
    """Attach each measured wall to its own interior native-depth witness."""
    axes, _ = lines.basis(v)
    q, valid = observed
    witnesses = []
    for side, axis in np.argwhere(lines.facing(v, cam)):
        if axis == 0:
            continue
        a = v[side << axis]
        b = v[(side << axis) | (1 << (3-axis))]
        extent = np.diff(lines.projection(np.stack([a, b]), cam), axis=1)
        span = np.linalg.norm(extent, axis=2).min()
        if span < 32.:
            continue
        t = np.linspace(.12, .88, min(28, int(span/5.)))
        edge = a+t[:, None]*(b-a)
        points = edge[:, None, :]+np.linspace(.27, .73, 7)[:, None]*(v[1]-v[0])
        xy = np.rint(panels.project(points, cam)).astype(int).reshape(-1, 2)
        x, y = xy.T
        ray = panels.rays(xy, cam)
        normal = axes[axis]
        inverse = (ray @ normal)/(a @ normal)
        code = q[y, x]/64.-cam["d_cx"]
        scale = cam["fx"]*cam["baseline_mm"]
        ok = valid[y, x] & (inverse > 0.) & (abs(code-scale*inverse) < .08*scale*inverse)
        if ok.sum() < 14 or ok.reshape(-1, 7).any(1).sum() < 5:
            continue
        # Local native reference d_W/r_W, with the common metric factor
        # eliminated. Only used for the competing optical transfers.
        ref = float(np.median(code[ok]/inverse[ok]))
        if np.median(abs(code[ok]-ref*inverse[ok])) > .3:
            continue
        witnesses.append((edge, normal, ref))
    need(witnesses, "no_adjacent_wall")
    return witnesses


def _transfer(image, x, y, disparity, left):
    """Zero-mean binocular similarity. A flat strip provides no vote."""
    u = x-disparity
    inside = ((u >= 1.) & (u < image.shape[1]-2.)).all(-1)
    right = cv2.remap(image, u.astype("f"), y.astype("f"), cv2.INTER_LINEAR)
    right -= right.mean(1, keepdims=True)
    denom = (left**2+right**2).sum(1)+len(TAPS)*2.**2
    return (2.*(left*right).sum(1)/denom), inside


def _response(v, cam, wall, top, eyes, step):
    """Compare the two physical continuations, at the same left pixels.

    For the lid the ray must land inside the finite rectangle. For the
    support it must land outside the visible near wall, on the camera
    side in both eyes. Both ends of each seven-tap strip must qualify.
    """
    axes, dims = lines.basis(v)
    up = axes[0]
    edge, normal, ref = wall
    sign = 1 if top else -1
    middle = edge+top*(v[1]-v[0])
    h0 = middle[0] @ up
    # Include a few rows above/below the nominal intersection so an error
    # in the initial height does not automatically select the side of a ray.
    rows = np.arange(-6., 17. if top else 25.)
    uv = np.rint(panels.project(middle, cam)).astype(int)
    x = np.repeat(uv[:, 0], len(rows))[:, None]+TAPS
    y = np.broadcast_to((uv[:, 1, None]-sign*rows).reshape(-1, 1), x.shape).astype(int)
    good = ((x >= 1) & (x < 639) & (y >= 1) & (y < 479)).all(1)
    x, y = x.clip(0, 639), y.clip(0, 479)
    rays = panels.rays(np.column_stack((x.ravel(), y.ravel())), cam).reshape(*x.shape, 3)
    inv_wall = (rays @ normal)/(normal @ edge[0])
    wall_d = ref*inv_wall+cam["d_cx"]
    dot = rays @ up
    projected = rays[:, [0, -1]] @ axes[1:].T
    origin = axes[1:] @ v[0]
    setup = []
    for left, right in eyes:
        taps = left[y, x]
        taps -= taps.mean(1, keepdims=True)
        corr, valid = _transfer(right, x, y, wall_d, taps)
        setup.append((right, taps, corr))
        good &= valid
    curves = []
    for shift in OFFSETS*step:
        h = h0+shift
        inv = dot/min(h, -1.e-6)
        # The upper surface lies behind the adjacent wall's extension.
        # The floor is approached on the other side of that extension.
        ok = (good & (h < 0.) & (inv > 0.).all(1) &
              ((inv_wall-inv)*ref*sign > .20).all(1))
        if top:
            uvh = projected/np.maximum(inv[:, [0, -1], None], 1.e-9)-origin
            ok &= ((uvh > 0.) & (uvh < dims[1:])).all((1, 2))
        votes = []
        for image, taps, other in setup:
            corr, inside = _transfer(image, x, y, ref*inv+cam["d_cx"], taps)
            # Correlation must beat the actual neighbouring wall, not a
            # random displacement. Count each strip at most once per row.
            gain = np.clip(corr-other, 0., 1.)*np.clip((corr-.38)/.42, 0., 1.)
            votes.append(np.where(ok & inside, gain, 0.).reshape(len(edge), -1).sum(1))
        curves.append(votes)
    return np.asarray(curves)


def _position(v, cam, walls, eyes, top, step):
    name = "lid" if top else "contact"
    scores = np.concatenate([_response(v, cam, w, top, eyes, step) for w in walls], axis=2)
    # Normalize by azimuthal strip, not number of image rows. A distinctive
    # pattern or an occluder occupying one column cannot dominate a face.
    weight = scores.max(0)
    keep = weight.min(0) > .45
    need(keep.sum() >= 6, name+"_texture")
    edge = np.vstack([w[0] for w in walls])+top*(v[1]-v[0])
    x = panels.project(edge, cam)[:, 0]
    need(np.ptp(x[keep]) >= .30*np.ptp(x), name+"_concentrated")
    scores = scores[:, :, keep]/np.maximum(weight[:, keep], 1.)
    curve = scores.mean(2)
    peaks = np.argmax(curve, axis=0)
    need(np.ptp(OFFSETS[peaks]) <= .75, name+"_time")
    mean = curve.mean(1)
    k = int(np.argmax(mean))
    need(0 < k < len(mean)-1, name+"_search_limit")
    # A contact plane far below the camera has slower disparity response
    # than a lid. Compare genuinely separate maxima, not the shoulders of
    # the same peak. Require modulation and spatial agreement independently.
    peaks = (mean >= np.r_[-np.inf, mean[:-1]]) & (mean >= np.r_[mean[1:], -np.inf])
    other = peaks & (abs(OFFSETS-OFFSETS[k]) >= 1.5)
    need(mean[k] > .28 and np.ptp(mean) > .15 and
         np.max(mean[other], initial=0.) < .96*mean[k], name+"_competing")
    local = OFFSETS[np.argmax(scores.mean(1), axis=0)]
    need(np.mean(abs(local-OFFSETS[k]) <= 1.5) >= .5, name+"_scatter")
    # Parabolic interpolation of the consensus only, no new code values.
    a, b, c = mean[k-1:k+2]
    shift = OFFSETS[k]+.125*(c-a)/max(1.e-8, 2.*b-a-c)
    return float(step*shift), int(keep.sum())


def _fit(raw, cam, base):
    need(base is not None and base.trace.get("floor_observed") is True, "no_measured_floor")
    need(len(raw) == 8 and all(f.shape == (480, 640) and not f.flags.writeable for f in raw),
         "read_only_burst")
    model = base.proposal
    measure.geometry(model["dims"], model["corners"], cam, model["xyz"])
    v = np.asarray(model["corners"], float)
    axes, dims = lines.basis(v)
    need(axes[0] @ base.chart.n > np.cos(np.deg2rad(2.)), "floor_axis_conflict")
    need(lines.facing(v, cam)[1, 0], "hidden_lid")
    walls = _walls(v, cam, base.evidence.observed)
    step = float(v[:, 2].mean()/cam["fy"])
    eyes = tuple(tuple(sum(f[k].astype("f") for f in half)*.25 for k in ("left", "right"))
                 for half in (raw[:4], raw[4:]))
    roof, nt = _position(v, cam, walls, eyes, True, step)
    foot, nb = _position(v, cam, walls, eyes, False, step)
    revised = v.copy()
    revised[::2] += foot*axes[0]
    revised[1::2] += roof*axes[0]
    need(np.all(lines.facing(v, cam) == lines.facing(revised, cam)), "visibility_changed")
    need(abs(roof-foot) < .12*dims[0], "height_disagreement")
    error = revised[::2] @ base.chart.n+base.chart.h
    need(abs(error.mean()) <= max(3.*step, .05*base.chart.h), "unsupported_base")
    updated = measure.geometry([*model["dims"][:2], dims[0]+roof-foot], revised, cam)
    visibility.check(raw, cam, updated)
    solid_evidence.outside(updated, cam, base.evidence.observed)
    if base.zones is not None:
        base.zones.disjoint(updated)
    info = dict(roof_mm=roof, foot_mm=foot, roof_strips=nt, foot_strips=nb)
    return dict(updated, method="support_axis", axis_fit=info)


def estimate(raw, cam, base):
    """Pass the result directly to duel_run.shape. Never substitute the baseline."""
    try:
        return _fit(raw, cam, base)
    except measure.NUMERIC as exc:
        return dict(reason=str(exc)[:90] or "axis_refused")
