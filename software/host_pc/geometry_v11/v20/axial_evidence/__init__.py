"""Audit E97/E98 VGA depth along observable cuboid faces, without a refit.

Four frames supply an affine disparity trend using supported samples only.
The remaining four expose structured discrepancies with and without support.
The fitted trend is local to this audit. No code, pixel, vertex, dimension,
or decision is changed. The flags below are diagnostic, never acceptance gates.
"""
import numpy as np

from udp_contest_v9 import DTYPE, reliable
from ... import support_profile


_H, _W = 480, 640
_FIELDS = ("fx", "fy", "cx", "cy", "baseline_mm", "d_cx")
_BITS = np.array([1, 2, 4])
_RADIUS = 5             # Full 11 x 11 correspondence window in both views.
_MIN_RAYS = 24          # As in fixed_session.depth_proof, per face here.
_MIN_TILES = 4          # Occupied physical cells, on a 4 x 4 face grid.


def _require(condition, reason):
    if not condition:
        raise ValueError(reason)


def _masks(frames, native):
    _require(type(native) is bool and len(frames) == 8, "eight_frames_and_explicit_source")
    axial = np.empty((8, _H, _W), bool)
    eligible = np.empty_like(axial)
    for i, frame in enumerate(frames):
        _require(isinstance(frame, np.ndarray) and frame.dtype == DTYPE
                 and frame.shape == (_H, _W) and not frame.flags.writeable, "readonly_vga")
        q, c = frame["disp_q"], frame["conf"]
        _require(not np.any((q >= 6144) & (q != 65535)), "reserved_code")
        expected = support_profile.reference(q, c)
        if native:
            # E98 bit zero has to agree with the independent integer reference.
            # This also applies to E98 simulation. It certifies no hardware.
            axial[i] = c & 1
            _require(np.array_equal(axial[i], expected), "axis_flag_mismatch")
        else:
            # E97 carries validity in bit zero. Never treat it as axial support.
            axial[i] = expected
        eligible[i] = reliable(q, c) & ((c & 192) == 192)
    return eligible, axial


def _visible(model, cam):
    v = np.asarray(model["corners"], dtype=float)
    _require(v.shape == (8, 3) and np.isfinite(v).all() and np.all(v[:, 2] > 0), "bad_corners")
    edges = v[_BITS] - v[0]
    lengths = np.linalg.norm(edges, axis=1)
    _require(min(lengths) > 0, "collapsed_cuboid")
    basis = edges / lengths[:, None]
    expected = v[0] + ((np.arange(8)[:, None] & _BITS) != 0) @ edges
    _require(np.allclose(expected, v, atol=.01, rtol=1.e-6)
             and np.allclose(basis @ basis.T, np.eye(3), atol=1.e-5), "nonrigid_cuboid")
    eyes = np.array([[0., 0., 0.], [cam["baseline_mm"], 0., 0.]])
    for axis, bit in enumerate(_BITS):
        locations = (eyes-v[0]) @ basis[axis]
        if locations[0] < 0:
            side, stereo = 0, locations[1] < 0
        elif locations[0] > lengths[axis]:
            side, stereo = 1, locations[1] > lengths[axis]
        else:
            continue
        other = np.flatnonzero(_BITS != bit)
        a, b = _BITS[other]
        poly = v[side*bit + np.array([0, a, a+b, b])]
        yield axis, side, bool(stereo), poly, basis[axis], basis[other]/lengths[other, None]


def _inside(poly, x, y):
    """Every corner of the square support must lie inside this projected face."""
    ok = (x >= _RADIUS) & (x <= _W-1-_RADIUS) & (y >= _RADIUS) & (y <= _H-1-_RADIUS)
    center = poly.mean(0)
    for a, b in zip(poly, np.roll(poly, -1, axis=0)):
        dx, dy = b-a
        sign = np.sign(dx*(center[1]-a[1])-dy*(center[0]-a[0]))
        ok &= sign*(dx*(y-a[1])-dy*(x-a[0])) >= _RADIUS*(abs(dx)+abs(dy))
    return ok


def _interior(c, poly, normal, chart):
    """Return integer left rays, metric 4x4 cells and the original projected disparity.

    The footprint depends only on the supplied corners and intrinsics. There is
    no point selection by disagreement with the supplied model or the trend.
    """
    fx, fy, cx, cy, base, dc = (c[k] for k in _FIELDS)
    left = poly[:, :2]/poly[:, 2, None]*[fx, fy] + [cx, cy]
    right = left.copy()
    right[:, 0] -= fx*base/poly[:, 2] + dc
    lo = np.floor(left.min(axis=0).clip([0, 0], [_W, _H])).astype(int)
    hi = np.ceil(left.max(axis=0).clip([0, 0], [_W, _H])).astype(int)
    pieces = []
    plane = normal @ poly[0]
    for first in range(lo[1], hi[1], 32):
        y, x = np.mgrid[first:min(first+32, hi[1]), lo[0]:hi[0]]
        u, v = (x-cx)/fx, (y-cy)/fy
        inv_z = (u*normal[0] + v*normal[1] + normal[2])/plane
        d = fx*base*inv_z + dc
        use = (inv_z > 0) & _inside(left, x, y) & _inside(right, x-d, y)
        if not use.any():
            continue
        z = 1./inv_z[use]
        pts = np.column_stack((u[use]*z, v[use]*z, z))
        cells = np.floor(4*((pts-poly[0]) @ chart.T)).clip(0, 3).astype("u1")
        pieces.append((x[use].astype("i2"), y[use].astype("i2"), cells[:, 0]+4*cells[:, 1], d[use]))
    return tuple(np.concatenate(a) for a in zip(*pieces)) if pieces else None


def _codes(frames, x, y):
    return np.stack([f["disp_q"][y, x] for f in frames])


def _median(q, take):
    # An observed upper median, one vote per ray. No new Q6 codes or fills.
    count = take.sum(0, dtype="u1")
    order = np.sort(np.where(take, q, np.uint16(65535)), axis=0)
    return np.take_along_axis(order, (count//2)[None], axis=0)[0], count


def _fit(x, y, tiles, q, keep):
    mid, count = _median(q, keep)
    use = count >= 2
    bins = np.bincount(tiles[use], minlength=16)
    if use.sum() < _MIN_RAYS or np.count_nonzero(bins) < _MIN_TILES:
        return None
    u, v = x[use].astype(float), y[use].astype(float)
    # Normalize for conditioning and give each occupied cell equal total weight.
    mx, my = u.mean(), v.mean()
    sx, sy = max(u.std(), 1.), max(v.std(), 1.)
    u, v = (u-mx)/sx, (v-my)/sy
    obs = mid[use]/64.
    weight = 1./bins[tiles[use]]
    w = weight
    for _ in range(4):
        a, b, z = u*w, v*w, obs*w
        gram = np.array([[u@a, v@a, a.sum()], [u@b, v@b, b.sum()],
                         [a.sum(), b.sum(), w.sum()]])
        if np.linalg.cond(gram) > 1.e5:
            return None
        du, dv, mean = np.linalg.solve(gram, [u@z, v@z, z.sum()])
        err = obs - (du*u + dv*v + mean)
        sigma = 1.4826*np.median(abs(err-np.median(err)))
        scale = max(2/64., 2*sigma)
        w = weight * scale/np.maximum(scale, abs(err))
    # Lock the flag scale from the training half, never from held-out errors.
    trend = du/sx*(x-mx) + dv/sy*(y-my) + mean
    report = dict(rays=int(use.sum()), tiles=int(np.count_nonzero(bins)),
                  dx=float(du/sx), dy=float(dv/sy), mad_sigma_px=float(sigma),
                  threshold_px=float(max(2/64., 3*sigma)))
    return trend, report


def _stats(q, mask, cells, expected, trend):
    mid, count = _median(q, mask)
    use = count > 0
    result = dict(observations=int(count.sum()), pixels=int(use.sum()),
                  coverage_pct=float(use.mean()*100.), tiles=int(np.unique(cells[use]).size))
    obs = mid[use]/64.
    for name, plane in (("model", expected), ("plane", trend)):
        delta = obs-plane[use] if obs.size and plane is not None else None
        result[name+"_median_px"] = float(np.median(delta)) if delta is not None else None
        result[name+"_abs_p90_px"] = float(np.percentile(abs(delta), 90)) if delta is not None else None
    return result


def _stripes(x, y, q, unsupported, plane, threshold):
    """Flag same-sign, recurring strips, not a single bad edge or one exposure."""
    delta = q/64. - plane
    count = 0
    best = None
    for sign in (1, -1):
        repeat = (unsupported & (sign*delta > threshold)).sum(axis=0) >= 3
        count += int(repeat.sum())
        for axis, coordinate in (("column", x), ("row", y)):
            length = np.bincount(coordinate)
            hits = np.bincount(coordinate[repeat], minlength=len(length))
            hot = (length >= 8) & (2*hits >= length)
            starts = np.flatnonzero(hot & ~np.r_[False, hot[:-1]])
            if len(starts) < 3:
                continue
            spacing = np.diff(starts)
            period = int(np.median(spacing).round())
            if period >= 2 and (abs(spacing-period) <= 1).mean() >= .75:
                if best is None or len(starts) > best["runs"]:
                    best = dict(axis=axis, runs=int(len(starts)), period_px=period, sign=sign)
    return count, best


def _face(frames, cam, eligible, axial, axis, side, stereo, poly, normal, chart):
    out = dict(axis=axis, side=side, status="insufficient", reason="no_binocular_core",
               core_pixels=0, tiles=0, plane=None, supported=None, unsupported=None,
               stripe=None, repeated_pixels=0)
    interior = _interior(cam, poly, normal, chart) if stereo else None
    if interior is None:
        return out
    x, y, cells, expected = interior
    out.update(core_pixels=len(x), tiles=int(np.unique(cells).size))
    training = eligible[:4, y, x] & axial[:4, y, x]
    fit = _fit(x, y, cells, _codes(frames[:4], x, y), training)
    plane, details = fit if fit is not None else (None, None)
    q = _codes(frames[4:], x, y)
    yes = eligible[4:, y, x] & axial[4:, y, x]
    no = eligible[4:, y, x] & ~axial[4:, y, x]
    good = _stats(q, yes, cells, expected, plane)
    bad = _stats(q, no, cells, expected, plane)
    out.update(supported=good, unsupported=bad, plane=details)
    if fit is None or good["pixels"] < _MIN_RAYS or good["tiles"] < _MIN_TILES:
        out["reason"] = "few_axial_rays"
        return out
    limit = details["threshold_px"]
    repeated, stripe = _stripes(x, y, q, no, plane, limit)
    out.update(repeated_pixels=repeated, stripe=stripe, status="inspect")
    if stripe:
        out["reason"] = "repeated_axial_stripe"
    elif good["plane_abs_p90_px"] > limit:
        out["reason"] = "unstable_supported_plane"
    elif abs(good["model_median_px"]) > limit:
        out["reason"] = "coherent_model_disagreement"
    elif repeated >= _MIN_RAYS and bad["tiles"] >= 2 and bad["plane_abs_p90_px"] > limit:
        out["reason"] = "unsupported_residual_excess"
    else:
        out.update(status="measured", reason="no_pattern_detected")
    return out


def diagnose(frames, model, cam, *, native=False):
    """Inspect one ordered burst. 'native' denotes verified E98 flag semantics.

    E97 recreates bit zero in a separate mask. Reported per-class pixels are
    unique sites within each class in the held half; sites can change class.
    Face axes correspond to corner offsets 1, 2 and 4, respectively.
    """
    _require(isinstance(cam, dict) and set(cam) == set(_FIELDS)
             and all(isinstance(v, (float, int, np.integer, np.floating))
                     and not isinstance(v, bool) and np.isfinite(v) for v in cam.values())
             and min(cam["fx"], cam["fy"], cam["baseline_mm"]) > 0, "invalid_camera")
    cam = {k: float(v) for k, v in cam.items()}
    good, axial = _masks(frames, native)
    report = dict(status="no_model", reason="no_model", faces=[], diagnostic_only=True,
                  metric_authorized=False, accuracy_verified=False,
                  support_source="e98_verified_bit0" if native else "e97_reconstructed",
                  eligible_pixels=int(good.sum()), axial_pixels=int(axial.sum()),
                  eligible_axial_pixels=int((axial & good).sum()), fit_frames=4, held_frames=4)
    if model is None:
        return report
    faces = [_face(frames, cam, good, axial, *args) for args in _visible(model, cam)]
    _require(faces, "inside_cuboid")
    worst = max(faces, key=lambda f: (f["stripe"] is not None, f["status"] == "inspect",
                                      f["status"] == "insufficient"))
    return dict(report, faces=faces, status=worst["status"], reason=worst["reason"])
