"""Find a horizontal face independently of the upright-pair initializer.

All coordinates in the fit belong to a measured floor chart. The algorithm
cannot open files or see reference dimensions. It uses neither an assumed
object class size nor a known tilt. Two support families are fitted:
  top      : upper plane + at least one upright in the current Q6 samples
  facets   : two independent upright planes, wall edges only in the solve
An elevated patch may initialize either fit. It cannot certify a model.
"""

from time import perf_counter

import cv2
import numpy as np

from udp_contest_v9 import reliable
from .. import measure, panels
from ..joint import current, lines
from ..panels import need
from ..quality import solid_evidence, visibility
from ..v19 import acquire
from . import hd_evidence, hd_probe as probe


def patches(chart, ev):
    """Cluster horizontal plane candidates from individual native samples.

    h + Z * <n,r> is the elevation of the unprojected ray above the floor.
    A vertical face produces a continuum of elevations. A horizontal face
    produces a compact mode. Ignore grazing angles where range errors make
    the apparent footprint unobservable. No interpolated depths are used.
    """
    q, mask = ev.observed
    v, u = np.nonzero(mask[::2, ::2])
    pixels = np.column_stack([2 * u, 2 * v])
    disp = q[2 * v, 2 * u] / 64.0 - chart.cam["d_cx"]
    rays = panels.rays(pixels, chart.cam)
    k = rays @ chart.n
    valid = (disp > 6.0) & (k < -0.12)
    drop = -k[valid] * chart.F * chart.B / disp[valid]
    keep = (drop > 25.0) & (drop < chart.h - 20.0)
    if np.count_nonzero(keep) < 120:
        return
    pixels, rays, drop = pixels[valid][keep], rays[valid][keep], drop[keep]
    elevations = chart.h - drop
    # Unit bins, bounded by the actually observed points. A corrupt height
    # must not trigger an unbounded histogram allocation.
    need(45.0 < chart.h <= 10000.0, "floor_height_range")
    hist = np.histogram(elevations, bins=np.arange(0.0, chart.h + 1.0))[0]
    peaks = np.convolve(hist, np.hanning(9) / 4.0, "same")
    local = (peaks > np.roll(peaks, -1)) & (peaks >= np.roll(peaks, 1)) & (peaks > 20.0)
    for index in [i for i in np.argsort(-peaks) if local[i]][:4]:
        gate = np.abs(elevations - index - 0.5) < np.clip(drop * 0.012, 2.0, 4.0)
        uu, vv = pixels[gate].T
        # Close small gaps between ink islands for grouping only. Fitting
        # still uses exactly the measured addresses in this height band.
        indicator = np.zeros_like(q, dtype=np.uint8)
        indicator[vv, uu] = 1
        groups = cv2.dilate(indicator, np.ones((71, 71), np.uint8))
        _, labels, stats, _ = cv2.connectedComponentsWithStats(groups, connectivity=8)
        for j in (np.argsort(-stats[1:, 4]) + 1)[:3]:
            ids = np.where(gate)[0][labels[vv, uu] == j]
            if len(ids) < max(120, 0.006 * stats[j, 4]):
                continue
            level = np.median(elevations[ids])
            depth = (level - chart.h) / (rays[ids] @ chart.n)
            xy = (rays[ids] @ np.stack((chart.u, chart.t)).T) * depth[:, None]
            yield level, xy


def axes(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, s], [-s, c]])


def bounds(xy, theta):
    return np.percentile(xy @ axes(theta).T, [0.5, 99.5], axis=0)


def rectangle(xy, height):
    """Seed by support area modulo pi/2. The final sides are optical fits."""
    theta = np.deg2rad(cv2.minAreaRect(xy.astype("f"))[-1])
    pts = xy[:: max(1, len(xy) // 1200)]
    for step in (np.radians(2.5), np.radians(0.25)):

        def area(a):
            lo, hi = bounds(pts, a)
            return np.prod(hi - lo)

        theta = min(theta + step * np.arange(-18, 19), key=area)
    theta = (theta + 0.25 * np.pi) % (0.5 * np.pi) - 0.25 * np.pi
    lo, hi = bounds(xy, theta)
    return np.array([*lo, *hi, theta, height])


def vertices(chart, params):
    x0, y0, x1, y1, theta, h = params
    basis = axes(theta)
    orient = np.stack((chart.u, chart.t))
    origin = np.array([x0, y0]) @ basis @ orient - chart.h * chart.n
    directions = np.vstack((h * chart.n, ([x1 - x0, y1 - y0] * np.eye(2)) @ basis @ orient))
    c = origin + lines.COEFFICIENTS @ directions
    need(
        np.isfinite(c).all() and min(x1 - x0, y1 - y0, h) > 0.0 and c[:, 2].min() > 0.0,
        "invalid_extents",
    )
    return c


def pixel_step(chart, p):
    """Normal pixels per mm for both families at the roof centre."""
    center = vertices(chart, p)[1::2].mean(0)
    steps = axes(p[4]) @ np.stack((chart.u, chart.t))
    uv = panels.project(np.vstack((center, center + steps)), chart.cam)
    j = uv[1:] - uv[0]
    span = np.linalg.norm(j, axis=1)[::-1]
    need(span.min() > 1.0e-6, "grazing_top")
    value = abs(np.linalg.det(j)) / span
    need(value.min() > 0.05, "grazing_top")
    return value


def footprint(p, xy, magnification):
    """Reject an ink stroke cutting off even just one end of the roof."""
    points = xy @ axes(p[4]).T
    side = p[2:4] - p[:2]
    need((side * magnification).min() >= 12.0, "roof_too_small")
    local = (points - p[:2]) / side
    inside = ((local >= 0.0) & (local < 1.0)).all(1)
    bins = np.floor(local[inside] * 5.0).astype(int)
    hist = np.bincount(bins[:, 0] + 5 * bins[:, 1], minlength=25)
    occupied = int((hist >= 2).sum())
    need(occupied >= 13, "sparse_roof")
    limits = np.c_[p[:2] - points, points - p[2:4]] * np.tile(magnification, 2)
    beyond = (limits > 6.0).sum(0)
    need(int(beyond.max()) <= max(12.0, 0.018 * len(xy)), "truncated_roof")
    return dict(cells=occupied, outside=beyond.tolist(), samples=len(xy))


def trial_stripes(c, e, p, N=64, radius=14):
    d = axes(p[4])
    z = vertices(c, p)
    # Normal is aligned to projected positive orientation at the edge
    # midpoint. Distances s in the same metric plane for both eyes.
    scale = pixel_step(c, p)
    rs = np.arange(-radius - 1.0, radius + 1.05, 0.5)
    first = np.array([1, 1, 3, 5])
    last = np.array([5, 3, 7, 7])
    a, b = z[first], z[last]
    t = np.linspace(0.06, 0.94, N)
    pts = a[:, None] + (b - a)[:, None] * t[None, :, None]
    vec = (d @ np.stack((c.u, c.t))) / scale[:, None]
    xyz = pts[:, :, None] + np.concatenate([vec, vec])[:, None, None] * rs[None, None, :, None]
    need(xyz[..., 2].min() > 0.0, "behind_camera")
    uv = lines.projection(xyz, c.cam)
    u, v = np.moveaxis(uv, -1, 0)
    ok = (u > 1) & (v > 1) & (u < e.eyes[0].shape[1] - 2) & (v < e.eyes[0].shape[0] - 2)
    data = np.array([lines.sample(im, loc) for im, loc in zip(e.eyes, uv)])
    dd = data[:, :, :, 4:] - data[:, :, :, :-4]
    g = (
        np.minimum(abs(dd[0]), abs(dd[1]))
        * (dd[0] * dd[1] > 0.0)
        * (ok[:, :, :, 4:] & ok[:, :, :, :-4]).all(0)
    )
    return rs[2:-2], dd, g


def init_edge(c, e, p):
    rs, deriv, g = trial_stripes(c, e, p, radius=14)
    scale = pixel_step(c, p)
    z = np.clip(g / 22.0, 0, 1)
    m = np.maximum((z * (deriv[0] > 0.0)).mean(axis=1), (z * (deriv[0] < 0.0)).mean(axis=1))
    direction = np.array([-1.0, -1.0, 1.0, 1.0])[:, None]
    outer = rs[None] * direction
    score = m * np.exp(-0.5 * (rs / 10.0) ** 2) * (outer >= -8.0)
    i = score.argmax(axis=1)
    use = score.max(axis=1) > 0.27
    shifts = rs[i] * use / np.tile(scale, 2)
    x = p.copy()
    x[:4] += shifts
    need(np.sum(use) >= 3, "unresolved_roof_edges")
    return x


def solve_plane(c, e, p, radius, method):
    """Refit six physical parameters by robust reprojection and inverse depth."""
    v = vertices(c, p)
    q, seen = e.observed
    observations = lines.extract(e.eyes, v, c.cam, radius=radius)
    skin = current.Patches(c, v, q, seen, method)
    vis = lines.facing(v, c.cam)
    # Keep only edges of the two front walls
    valid = np.zeros(len(observations.edges), bool)
    for k, b in enumerate(lines.BITS[1:], 1):
        if vis[:, k].any():
            valid |= ((observations.edges & b) == (b if vis[1, k] else 0)).all(1)
    need(np.unique(observations.edges[valid], axis=0).shape[0] >= 4, "walls_lack_edges")
    if method == "top":
        valid[:] = True

    # Normalized line error and per-plane inverse range
    def residual(pt):
        z = vertices(c, pt)
        pixel = observations.distance(lines.projection(z, c.cam))
        return np.r_[pixel.ravel(), skin.predict(z) - skin.reference]

    ew = np.tile(valid / observations.spread**2, 2)
    ds = residual(p)[len(ew) :]
    dw = np.zeros(len(ds))
    for which, ids in zip(skin.supported, skin.by_face):
        if which == 0 and method == "facets":
            continue
        sigma = max(0.10, np.median(abs(ds[ids] - np.median(ds[ids]))) * 1.4826)
        dw[ids] = min(0.2, 16.0 / len(ids)) / (sigma**2)
    eps = np.diag([0.02] * 4 + [0.0001, 0.02])
    weight = np.r_[ew, dw]
    soft = np.r_[np.full(len(ew), 0.75), np.full(len(dw), 0.20)]
    x = p.copy()
    for _ in range(3):
        r = residual(x)
        jac = np.stack([(residual(x + dx) - r) / dx[i] for i, dx in enumerate(eps)], 1)
        w = weight / np.sqrt(1.0 + (r / soft) ** 2)
        jw = jac.T * w
        update = np.linalg.solve(jw @ jac + np.diag([0.003] * 4 + [100.0, 0.004]), -jw @ r)
        x += update
    return x


def proposal(c, e, frames, p, xy, method):
    for radius in (6.0, 3.0, 2.5):
        p = solve_plane(c, e, p, radius, method)
    info = footprint(p, xy, pixel_step(c, p))
    v = vertices(c, p)
    cam = c.cam
    b = dict(probe.geometry(dict(corners=v), cam), method=method)
    engine = current.Refit(c, e.eyes, *e.observed, b)
    acquire.half_check(info, e, engine)
    visibility.check(frames, cam, b)
    bands = solid_evidence.check(b, cam, e.eyes, e.observed, refit=engine)
    need(not any(q["continues"] for q in bands["bands"]), "lateral_continuation")
    q, conf = frames[-1]["disp_q"], frames[-1]["conf"]
    hit = probe.check_q6(q, reliable(q, conf), cam, b)
    need(hit["ok"], hit["reason"])
    info["endpoint"] = hit
    info["method"] = method
    return b, info


def fit(chart, ev, frames, trace):
    candidates = sorted(patches(chart, ev), key=lambda h: -len(h[1]))
    need(candidates, "no_elevated_patch")
    trace["patch_count"] = len(candidates)
    best = []
    for h, xy in candidates:
        if len(xy) < 0.5 * len(candidates[0][1]):
            break
        try:
            p = rectangle(xy, h)
            footprint(p, xy, pixel_step(chart, p))
            initial = init_edge(chart, ev, p)
        except measure.NUMERIC as exc:
            trace.setdefault("rejected", []).append(str(exc)[:64])
            continue
        # Neither family is initialised by the result of the other. Requiring
        # both visible walls means no thickness is inferred from one panel.
        for family in ("top", "facets"):
            try:
                b, info = proposal(chart, ev, frames, initial, xy, family)
                best.append((b, info))
            except measure.NUMERIC as exc:
                trace.setdefault("rejected", []).append(family + ":" + str(exc)[:64])
    need(best, "no_surface_confirmation")
    for a, _ in best[1:]:
        for eye in ("left", "right"):
            dv = np.asarray(a[eye]) - np.asarray(best[0][0][eye])
            need(np.linalg.norm(dv, axis=1).max() <= 4.0, "incompatible_surfaces")
    b, info = best[0]
    trace.update(info)
    return b


def reconstruct(frames, cam):
    start = perf_counter()
    trace = dict(
        solver="v20_roof",
        source="measured_floor",
        floor_observed=False,
        used_reference=False,
        visibility="not_confirmed",
        accuracy_verified=False,
        experimental=True,
    )
    try:
        cam = probe.camera(cam, require_hd=True)
        trace["motion"] = hd_evidence.validate(frames)
        ev = hd_evidence.evidence(frames, trace)
        chart, trace["floor"] = hd_evidence.floor(ev, cam)
        trace["floor_observed"] = True
        b = fit(chart, ev, frames, trace)
        trace.update(reason="ok", combined="ok", visibility="checked")
        return b, trace
    except measure.NUMERIC as exc:
        trace["reason"] = trace["combined"] = str(exc)[:96] or "unconfirmed"
        return None, trace
    finally:
        trace["elapsed_ms"] = (perf_counter() - start) * 1000.0
