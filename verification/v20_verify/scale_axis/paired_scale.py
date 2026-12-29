"""Development candidate for one accepted, stationary stereo burst.

Use solve(frames, cam, baseline), with baseline the second result of
duel_run.anchors on these very frames. Both success and refusal go directly
to duel_run.shape. The caller owns any baseline fallback.

The only unknown is t = 1/scale - 1 about the midpoint of the stereo rig.
This preserves the cyclopean projection, ratios, rotation and epipolar y.
Every measured displacement is expressed in pixels at the original center
depth. A common image shift of an edge drops out of its stereo difference.
"""
import numpy as np

from geometry_v11 import measure
from geometry_v11.joint import bundle, current, lines
from geometry_v11.panels import need
from geometry_v11.quality import solid_evidence, visibility
from geometry_v11.v19 import acquire


def _center(part, eye, y, prediction):
    """Signed step location from its integral on a fixed seven-pixel strip.

    Sum of the normalized bright fractions gives the covered width. This
    preserves the centroid under symmetric blur. Reject non-step profiles.
    Both eyes independently estimate their two brightness plateaus.
    """
    base = np.rint(prediction).astype(int)
    x = base[:, None] + np.arange(-6, 7)
    h, w = part[0].shape
    inside = (x[:, 0] >= 0) & (x[:, -1] < w) & (y >= 0) & (y < h)
    row = np.clip(y, 0, h-1)[:, None]
    x = np.clip(x, 0, w-1)
    a = np.median(np.stack([f[eye][row, x] for f in part]), axis=0)
    low, high = np.median(a[:, :3], axis=1), np.median(a[:, -3:], axis=1)
    step = high-low
    z = (a-low[:, None])/np.where(abs(step) >= 12., step, 1.)[:, None]
    level = np.clip(z[:, 3:-3], 0., 1.)
    center = base + 3.5 - level.sum(axis=1)
    grad = np.diff(z, axis=1)
    clean = (inside & (abs(step) >= 12.) & (abs(center-prediction) <= 2.25)
             & (grad.max(axis=1) >= .18) & (np.maximum(-grad, 0.).sum(axis=1) < .38)
             & (np.max(abs(z[:, :3]), axis=1) < .25)
             & (np.max(abs(z[:, -3:]-1.), axis=1) < .25))
    return center, step, clean


def _rims(part, cam, v, dc):
    """Equal votes for different physical edges, regardless of their length."""
    uv = lines.projection(v, cam)
    result = {}
    for i, j, _ in lines.visible(v, cam):
        if i ^ j != 1:
            continue
        a, b = uv[:, i], uv[:, j]
        dy = b[0, 1]-a[0, 1]
        if abs(dy) < 16.:
            continue
        y = np.unique(np.rint(a[0, 1] + dy*np.linspace(.14, .86, 65)).astype(int))
        u = (y-a[0, 1])/dy
        left, right = a[:, :1]+(b[:, :1]-a[:, :1])*u
        xl, gl, vl = _center(part, "left", y, left)
        xr, gr, vr = _center(part, "right", y, right)
        d = left-right-cam["d_cx"]
        # Predicted edge disparity at fixed row is exactly affine in t.
        ok = vl & vr & (gl*gr > 0.) & (d > 0.)
        shift = ((xl-left)-(xr-right))*dc/np.maximum(d, 1.e-8)
        if np.count_nonzero(ok) < max(7, .2*len(u)):
            continue
        group = np.minimum(3, (4*u).astype(int))
        cells = [np.median(shift[ok & (group == k)]) for k in range(4)
                 if np.count_nonzero(ok & (group == k)) >= 2]
        if len(cells) >= 3 and np.ptp(cells) <= .32:
            result[i, j] = float(np.median(cells))
    return result


def _faces(observations, cam, v, dc):
    """Use fixed left rays of the original Q6 tiles, with no interpolation.

    Plane n.X=h moves to (h + t*n.M)/(1+t), M=(B/2,0,0). Thus its
    disparity on the same sensor ray becomes d*(1+t)/(1+t*n.M/h).
    Using d*(1+t) instead biases a slanted wall when the left eye moves
    relative to the model. Only the original ray and measured Q6 enter.
    """
    normals, _ = lines.basis(v)
    depth = np.sum(normals*v[observations.index], axis=1)
    d = observations.error(v, cam)+observations.code
    result = {}
    for k, count in enumerate(observations.counts):
        if count < 6:
            continue
        use = observations.ray[:, 3] == k
        q = observations.code[use]
        denom = d[use]-q*(cam["baseline_mm"]*.5*normals[k, 0]/depth[k])
        if np.min(denom) < .25*dc:
            continue
        x, y = observations.ray[use, :2].T
        cells = (x > np.median(x)).astype(int) + 2*(y > np.median(y))
        shift = (q-d[use])*dc/denom
        values = [np.median(shift[cells == n]) for n in range(4)
                  if np.count_nonzero(cells == n) >= 2]
        if len(values) >= 2 and np.ptp(values) <= .45:
            result[k] = float(np.median(values))
    return result


def _paired(first, last, label, info):
    shared = sorted(first.keys() & last.keys())
    info[label+"_count"] = len(shared)
    need(shared, label+"_missing")
    estimates = np.array([[part[key] for key in shared] for part in (first, last)])
    need(np.max(abs(estimates[0]-estimates[1])) <= .16, label+"_changed")
    need(np.ptp(estimates, axis=1).max() <= .40, label+"_disagreement")
    values = np.median(estimates, axis=1)
    info[label+"_first_px"], info[label+"_last_px"] = map(float, values)
    return values


def _step(values):
    """Minimize worst relative residual over both sources in both halves.

    If all four shifts have one sign, the minimax solution equalizes the
    fractional residuals of the two extremes. Never magnify a tiny residual
    because another source has many more samples.
    """
    lo, hi = np.min(values), np.max(values)
    need(lo*hi > 0., "scale_direction")
    need(hi-lo <= .36, "scale_conflict")
    change = float(2.*lo*hi/(lo+hi))
    need(1./64. <= abs(change) < .6, "scale_step")
    return change


def _estimate(frames, cam, baseline, info):
    need(baseline is not None and baseline.trace.get("floor_observed"), "no_metric_anchor")
    ev, chart, seed = baseline.evidence, baseline.chart, baseline.proposal
    need(cam == chart.cam and len(frames) == 8 and
         all(not f.flags.writeable and f.shape == ev.observed[0].shape for f in frames)
         and all(ev.items[t] is frames[k] for t, k in enumerate((7, 3, 7))), "burst_mismatch")
    v = np.asarray(seed["corners"], float)
    measure.geometry(seed["dims"], v, cam, seed["xyz"])
    dc = cam["fx"]*cam["baseline_mm"]/v[:, 2].mean()
    edges = _paired(_rims(frames[:4], cam, v, dc), _rims(frames[4:], cam, v, dc),
                    "edge", info)
    native = [bundle.quantized_observations(cam, v, ev.med[t], ev.pairs[t]) for t in (1, 2)]
    planes = _paired(*[_faces(samples, cam, v, dc) for samples in native], "q6", info)
    change = _step(np.r_[edges, planes])
    need(abs(change) < .05*dc, "excessive_scale")
    factor = 1./(1.+change/dc)
    info.update(step_px=change, scale=float(factor))
    middle = np.array([.5*cam["baseline_mm"], 0., 0.])
    corrected = middle+(v-middle)*factor
    need(np.array_equal(lines.facing(v, cam), lines.facing(corrected, cam)), "visibility_changed")
    gap = abs(corrected[::2].mean(axis=0)@chart.n+chart.h)
    old = abs(v[::2].mean(axis=0)@chart.n+chart.h)
    info["floor_gap_mm"] = float(gap)
    need(gap <= max(old, 2.*np.hypot(2., .004*v[:, 2].mean())), "floor_conflict")
    for index, samples in enumerate(native, 1):
        before = float(np.median(abs(samples.error(v, cam))))
        after = float(np.median(abs(samples.error(corrected, cam))))
        info[f"before_{index}_px"] = before
        info[f"after_{index}_px"] = after
        need(after < min(.28, before+.025), "native_conflict")
    box = measure.geometry(np.asarray(seed["dims"])*factor, corrected, cam)
    proposed = dict(box, method=seed["method"])
    if baseline.zones is not None:
        baseline.zones.disjoint(proposed)
    engine = current.Refit(chart, ev.eyes, *ev.observed, proposed)
    visibility.check(frames, cam, proposed)
    solid_evidence.check(proposed, cam, ev.eyes, ev.observed, refit=engine)
    acquire.half_check({}, ev, engine, review=True)
    return box


def solve(frames, cam, baseline):
    """Return a fresh measure.geometry or a refusal, plus scalar diagnostics."""
    info = {}
    try:
        return _estimate(frames, cam, baseline, info), info
    except measure.NUMERIC as exc:
        return {"reason": str(exc)[:88] or "scale_failure"}, info
