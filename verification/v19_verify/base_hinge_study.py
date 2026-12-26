"""Independent dark-object study for a near-level *two-face* observation.

No model size, floor, class, pose, range or brightness prior. A successful
flank nomination supplies six *search windows*. Vertical luminance edges may
be absent. Instead, intersect independently fitted disparity planes, locate
the two ends of that intersection with transverse edges, and measure where
the two strong bottom edges terminate in EACH eye. A disappearing line is
different from a selected high vertical gradient in a textured background.

No observations are inserted for missing edges. Common corners are latent
variables. Test held-out spatial cells, opposing temporal windows, optical
endpoint closure, competing flat/continued models and the original gates.
The rear two vertices and volume are inferred conditionally, not witnessed.
Call solve(native.Evidence(frames), cam, frames, trace={}, rays=...) after
transport and calibration validation. This is NOT a production measurement.
"""
from dataclasses import dataclass
from math import erf
from zlib import crc32

import cv2
import numpy as np
import corner_bundle_study as cb
from geometry_v11 import burst, measure, panels
from geometry_v11.joint import lines
from geometry_v11.panels import need
from geometry_v11.quality import scoped_motion
from geometry_v11.v19 import flank
from geometry_v11.v19.work_cut import uninterrupted
from udp_contest_v9 import DTYPE


# Optical rows per eye: 4 measured lines x 2 incidence constraints, then
# 2 independently observed tangential endpoints at the bottom. Nothing is
# inserted for the three missing verticals or the two top terminations.
ACROSS = cb.EDGES[3:]
SLOTS = np.r_[ACROSS.ravel(), [2, 4]]
NOBS = 2 * len(SLOTS)
PIXEL = .30
# Sample the derivative of the transverse edge along its own tangent.
# Blur is an estimated nuisance parameter, never a source of dimensions.
X = np.arange(-8., 8.01, .5)
STOP = np.arange(-3.5, 3.501, .0625)
BLURS = (.7, 1., 1.4, 1.8)
TEMPLATES = np.array([[[.5 * (1. + erf((t-x) / (sigma*np.sqrt(2.)))) for x in X]
                       for t in STOP] for sigma in BLURS])
CENTRED = TEMPLATES - TEMPLATES.mean(axis=-1, keepdims=True)
POWER = np.square(CENTRED).sum(axis=-1)


@dataclass(frozen=True)
class Edge:
    normal: np.ndarray
    offset: float
    sigma: float
    tangent: np.ndarray
    end: np.ndarray             # seed only; the centre of the search
    length: float


@dataclass(frozen=True)
class End:
    point: np.ndarray
    sigma: float


@dataclass(frozen=True)
class StudyWindow:
    walls: tuple
    initial: cb.State
    normals: np.ndarray        # [eye, 10, xy]
    offsets: np.ndarray        # [eye, 10]
    sigmas: np.ndarray
    checks: tuple              # independent vertical lines and upper ends
    recovery: tuple            # independent spatial Q6 observations


def _projector(cam, eye):
    return np.array([[cam["fx"], 0., cam["cx"] - eye*cam["d_cx"]],
                     [0., cam["fy"], cam["cy"]], [0., 0., 1.]])


def _origin(cam, eye):
    return np.array([eye*cam["baseline_mm"], 0., 0.])


def _joint(walls, cam, info):
    """Backproject d=alpha.r into alpha.X=fx*B. No forced right angle."""
    n = np.stack([p.coefficient for p in walls])
    unit = n / np.linalg.norm(n, axis=1)[:, None]
    angle = np.degrees(np.arccos(np.clip(abs(unit[0] @ unit[1]), 0., 1.)))
    noise = np.degrees(np.hypot(*(p.angular_noise for p in walls)))
    info.update(free_angle_deg=float(angle), angular_noise_deg=float(noise))
    need(90. - angle + 2.*noise < 12., "unresolved_dihedral")
    diff = n[0] - n[1]
    gradient = np.linalg.norm(diff[:2] / [cam["fx"], cam["fy"]])
    info["fold_gradient"] = float(gradient)
    need(gradient > cb.EPS, "parallel_projection")
    info["fold_sensitivity_px"] = float(2.*cb.DATUM_PX / gradient)
    need(info["fold_sensitivity_px"] < 1.25, "weak_fold")
    E = np.linalg.lstsq(n, np.full(2, cam["fx"]*cam["baseline_mm"]), rcond=None)[0]
    U = np.cross(unit[0], unit[1])
    U /= np.linalg.norm(U)
    U *= -np.sign(U[1])
    need(U[1] < 0., "ambiguous_up")
    return E, U


def _edge(image, bright, segment, label, audit):
    # Photometric re-expression is nomination only. Recovery with a
    # square-root curve must independently clear raw multi-strip contrast.
    try:
        n, b, sigma = cb._line(image, segment, label)
        curve = False
    except ValueError:
        n, b, sigma = cb._line(bright, segment, label)
        curve = True
    p = segment + (b - segment @ n)[:, None] * n
    length = np.linalg.norm(p[1] - p[0])
    tangent = (p[1]-p[0]) / length
    samples = p[0] + np.linspace(.17, .83, 30)[:, None] * (p[1] - p[0])
    delta = lines.sample(image, samples+2.*n) - lines.sample(image, samples-2.*n)
    polarity = np.sign(np.median(delta))
    signed = delta * polarity
    if curve:
        # Local signed amplitude relative to the noise of nearby
        # differences WITHIN each side. A gain operation cannot create SNR.
        noise = np.r_[lines.sample(image, samples+3.*n) - lines.sample(image, samples+2.*n),
                      lines.sample(image, samples-3.*n) - lines.sample(image, samples-2.*n)]
        floor = max(.75, 1.4826*float(np.median(abs(noise - np.median(noise)))))
        need(np.median(signed) > 4.*floor and
             all((band > 2.*floor).mean() >= .50 for band in np.split(signed, 3)),
             "raw_dark_support_" + label)
    audit.update(curve=curve, signed_dn=float(np.median(signed)), spread_px=float(sigma))
    return Edge(n, b, sigma, tangent, p[1], length)


def _hinge(E, U, optical, cam, audit):
    """Four measured constraints per free endpoint, with leave-one-out veto."""
    points, residuals = [], []
    for upper in (0, 1):
        rows = []
        for eye in (0, 1):
            K = _projector(cam, eye)
            centre = _origin(cam, eye)
            for j in (upper, upper+2):
                edge = optical[eye][j]
                normal = np.r_[edge.normal, -edge.offset] @ K
                slope = normal @ U
                need(abs(slope) > cb.EPS, "parallel_hinge")
                t = -float(normal @ (E-centre)) / slope
                jac = abs(slope) / (E[2] + t*U[2])
                need(jac > 0., "reverse_hinge")
                rows.append((t, (jac / edge.sigma)**2, jac))
        t, w, jac = np.asarray(rows).T
        coordinate = np.average(t, weights=w)
        points.append(E + coordinate*U)
        independent = (t @ w - t*w) / (w.sum() - w)
        residuals.extend(abs(independent - t) * jac)
    audit["hinge_loo_px"] = float(max(residuals))
    need(max(residuals) < 1.25 and (points[1]-points[0]) @ U > 0., "open_hinge")
    return np.asarray(points)


def _termination(image, edge, vertical, cam, eye, label, info):
    """Estimate where a transverse contrast step stops, not the nearest ink.

    The physical vertical vanishing direction aligns the two samples in
    each strip. This avoids changing the stopping point with camera roll.
    Reject broad or multi-step modes and continuation beyond the endpoint.
    """
    need(edge.length > 12., "small_search_" + label)
    axis = vertical[:2] * [cam["fx"], cam["fy"]]
    centre = [cam["cx"] - eye*cam["d_cx"], cam["cy"]]
    v = axis - (edge.end - centre) * vertical[2]
    need(abs(v @ edge.normal) > .30*np.linalg.norm(v), "edge_parallel_" + label)
    v = v / (v @ edge.normal)
    strip = edge.end + X[:, None]*edge.tangent
    coords = strip[:, None] + np.array([-3., -2., -1., 1., 2., 3.])[:, None] * v
    need((coords > 1.).all() and (coords < [638., 478.]).all(), "clipped_stop_" + label)
    samples = lines.sample(image, coords)
    contrast = samples[:, 3:].mean(1) - samples[:, :3].mean(1)
    inside = float(np.median(contrast[X <= -4.5]))
    outside = float(np.median(contrast[X >= 4.5]))
    info.update(inside_dn=inside, outside_dn=outside)
    need(abs(inside) >= 8. and abs(outside) < .38*abs(inside), "no_stop_" + label)
    # Profile out unknown contrast gain and outer pedestal. A different
    # brightness outside can be a valid endpoint; continuation cannot.
    y = contrast - contrast.mean()
    gain = (CENTRED @ y) / POWER
    err = CENTRED * gain[:, :, None] - y
    rms = np.sqrt(np.square(err).mean(axis=-1))
    best = rms.min(axis=0)
    k = int(best.argmin())
    blur = int(rms[:, k].argmin())
    amplitude = float(gain[blur, k])
    rival = float(best[abs(STOP - STOP[k]) >= 1.5].min())
    error = float(best[k])
    info.update(offset_px=float(STOP[k]), blur=BLURS[blur], rms_dn=error, other_dn=rival)
    need(abs(STOP[k]) < 3.4 and .65 < amplitude / inside < 1.40
         and error < .18*abs(amplitude) and rival > max(1.28*error, error+1.),
         "ambiguous_stop_" + label)
    # Values outside the line for several pixels must stay outside.
    tail = contrast[X > STOP[k]+2.] * np.sign(inside)
    need((tail > .55*abs(inside)).mean() < .2, "continued_stop_" + label)
    sigma = max(PIXEL, 2.5 * BLURS[blur] * error / abs(amplitude))
    need(sigma < .58, "uncertain_stop_" + label)
    return End(edge.end + STOP[k]*edge.tangent, float(sigma))


def _tentative(walls, bottom, hinges, cam, U, audit):
    """Use exterior stereo endpoints only to initialise. No known lengths."""
    base = np.array([[e.point for e in eye] for eye in bottom])
    gap = base[0]-base[1]
    audit["base_epipolar_px"] = float(abs(gap[:, 1]).max())
    need(audit["base_epipolar_px"] < 1.2 and (gap[:, 0] > cam["d_cx"]).all(), "unpaired_foot")
    rays = panels.rays(base[0], cam)
    pred = np.array([r @ w.coefficient for r, w in zip(rays, walls)])
    audit["base_d_error_px"] = float(abs(gap[:, 0]-cam["d_cx"]-pred).max())
    need((pred > 0.).all() and audit["base_d_error_px"] < 1.25, "detached_foot")
    xyz = rays * (cam["fx"] * cam["baseline_mm"] / pred[:, None])
    axes = np.stack([hinges[1]-hinges[0], xyz[0]-hinges[0], xyz[1]-hinges[0]])
    lengths = np.linalg.norm(axes, axis=1)
    need((lengths > 0.).all(), "invalid_span")
    u, s, v = np.linalg.svd(axes/lengths[:, None])
    need((abs(s-1.) < .20).all() and U @ axes[0] > 0., "skew_foot")
    return cb.State(hinges[0], u @ v, lengths)


def _window(ev, frames, cam, k, uv0, info):
    q = ev.med[k]
    scope = frames[4*(k-1):4*k]
    good = ev.pairs[k] & (ev.pool[k] >= 3) & (abs(q.astype("i") - scope[-1]["disp_q"]) <= 16)
    # The identical checker split is used in both windows so held-out cells
    # are not used by either plane estimator or by either bundle fit.
    cells = ((np.arange(480)[:, None]//8 + np.arange(640)[None]//8) % 2) == 0
    train = good & cells
    walls = tuple(cb._plane(uv0[0, list(ids)], q, train, cam, str(i)) for i, ids in enumerate(cb.FACES))
    info["training_tiles"] = [len(p.rays) for p in walls]
    E, U = _joint(walls, cam, info)
    eyes = tuple(np.mean([f[key] for f in scope], axis=0, dtype="f") for key in cb.CAMERAS)
    light = flank.lightcurve(tuple(np.rint(img).astype("u1") for img in eyes))
    optical, bottom, checks = [], [], []
    for eye in (0, 1):
        rows = []
        for idx, segment in enumerate(uv0[eye, ACROSS], 3):
            name = f"{cb.CAMERAS[eye]}_{idx}"
            audit = info[name] = {}
            rows.append(_edge(eyes[eye], light[eye], segment, name, audit))
        optical.append(rows)
    hinge = _hinge(E, U, optical, cam, info)
    normals, offsets, sigmas = [], [], []
    for eye, transverse in enumerate(optical):
        foot = []
        for side in (0, 1):
            key = f"{cb.CAMERAS[eye]}_bottom_{side}"
            audit = info[key] = {}
            foot.append(_termination(eyes[eye], transverse[2*side], U, cam, eye, key, audit))
            # Never add a noisy upper edge estimate to the fit. If a sharp
            # termination exists, it is an independent veto on a taper.
            key = f"{cb.CAMERAS[eye]}_top_{side}"
            audit = info[key] = {}
            edge = transverse[2*side+1]
            try:
                top = _termination(eyes[eye], edge, U, cam, eye, key, audit)
            except ValueError as exc:
                audit["unresolved"] = str(exc)
            else:
                checks.append((eye, (3+2*side,), edge.tangent, top.point @ edge.tangent))
        bottom.append(foot)
        for j, ids in enumerate(cb.EDGES[:3]):
            try:
                n, b, _ = cb._line(eyes[eye], uv0[eye, ids], "held_vertical")
            except ValueError:
                continue
            checks.append((eye, tuple(ids), n, b))
        normals.append([e.normal for e in transverse for _ in range(2)] +
                       [e.tangent for e in transverse[::2]])
        offsets.append([e.offset for e in transverse for _ in range(2)] +
                       [e.tangent @ pt.point for e, pt in zip(transverse[::2], foot)])
        sigmas.append([np.sqrt(2.)*e.sigma for e in transverse for _ in range(2)] +
                      [pt.sigma for pt in foot])
    info["auxiliary_checks"] = len(checks)
    init = _tentative(walls, bottom, hinge, cam, U, info)
    return StudyWindow(walls, init, np.array(normals), np.array(offsets), np.array(sigmas),
                       tuple(checks), (q, good & ~cells, good))


def _holdout(state, win, cam, trace):
    """Reject free plane extensions without local, independent Q6 support.

    A convex corner facing both cameras intercepts a ray at the larger of
    the two plane-intersection depths. Its corrected disparity is therefore
    the smaller prediction. Two extended free planes intersect even if they
    never physically meet; that identity alone is not evidence of a crease.
    """
    q, held, valid = win.recovery
    uv = panels.project(state.vertices(), cam)
    fb = cam["fx"] * cam["baseline_mm"]
    for j, ids in enumerate(cb.FACES):
        name = str(j)
        points = uv[list(ids)]
        cb._outside(points, win.walls[j], q, valid, cam, name)
        lo = np.floor(points.min(0)).astype(int)
        hi = np.ceil(points.max(0)).astype(int)
        w, h = hi-lo+1
        mask = np.zeros((h, w), "u1")
        cv2.fillConvexPoly(mask, np.rint(points-lo).astype("i"), 1)
        yy, xx = np.nonzero(held[lo[1]:hi[1]+1, lo[0]:hi[0]+1] & (mask != 0))
        xx += lo[0]
        yy += lo[1]
        rays = panels.rays(np.column_stack([xx, yy]), cam)
        d = q[yy, xx].astype(float)/64. - cam["d_cx"]
        own = state.axes[2-j]
        other = state.axes[1+j]
        pred = fb * (rays @ own) / (state.origin @ own)
        alternative = fb * (rays @ other) / (state.origin @ other)
        need((pred > 0.).all(), "side_behind_camera")
        xyz = rays * (fb/pred[:, None]) - state.origin
        height = xyz @ state.axes[0] / state.sizes[0]
        # True orthogonal distances in the image to the inner and outer
        # verticals, independent of roll and the unknown physical lengths.
        def distance(a, b):
            u = b-a
            return abs((xx-a[0])*u[1] - (yy-a[1])*u[0]) / np.linalg.norm(u)
        inner, outer = distance(*points[:2]), distance(*points[2:])
        interior = (inner >= 4.) & (outer >= 4.) & (height >= .10) & (height <= .90)
        err = abs(pred-d)
        near = interior & (inner <= 13.) & (alternative - pred > .50)
        far = interior & (outer <= 13.)
        audit = trace["face_"+name] = {}
        for zone, active in (("join", near), ("end", far)):
            agree = active & (err < .50)
            if zone == "join":
                agree &= abs(alternative-d) > err + .20
            votes = np.unique((yy[agree]//8)*80 + xx[agree]//8)
            bands = [int(np.sum(agree & (height >= t) & (height < t+.25))) for t in (.10, .375, .65)]
            audit[zone] = [int(active.sum()), len(votes), bands]
            need(len(votes) >= 6 and min(bands) >= 3 and agree.sum() >= .68*active.sum(),
                 "no_held_" + zone + "_" + name)
        need(np.median(err[interior]) < .25 and np.percentile(err[interior], 90) < .55,
             "held_q_" + name)


def _rows(state, cam, win):
    xyz = state.vertices()[SLOTS]
    need((xyz[:, 2] > 0.).all() and (state.sizes > 0.).all(), "negative_geometry")
    offset = xyz - state.origin
    deriv = np.empty((len(SLOTS), 3, 9))
    deriv[:, :, :3] = np.eye(3)
    deriv[:, :, 3:6] = np.cross(np.eye(3), offset[:, None]).transpose(0, 2, 1)
    deriv[:, :, 6:] = state.axes.T * cb.BITS[SLOTS, None, :]
    uv = lines.projection(xyz, cam)
    dx = xyz[None] - np.array([_origin(cam, i) for i in (0, 1)])[:, None]
    nxy = win.normals * [cam["fx"], cam["fy"]] / dx[:, :, 2:]
    nz = -np.sum(nxy*dx[:, :, :2], axis=2, keepdims=True) / dx[:, :, 2:]
    grad = np.concatenate([nxy, nz], axis=-1)
    rows = [np.einsum("eij,ijk->eik", grad, deriv).reshape(-1, 9)]
    errors = [(np.sum(uv * win.normals, axis=2)-win.offsets).ravel()]
    sigma = [win.sigmas.ravel()]
    fb = cam["fx"] * cam["baseline_mm"]
    for p, n in zip(win.walls, state.axes[[2, 1]]):
        denom = float(state.origin @ n)
        need(denom > cb.EPS, "invisible_wall")
        d = fb * (p.rays @ n) / denom
        need((d > 0.).all(), "reverse_plane")
        dn = np.cross(np.eye(3), n)
        j = np.zeros((len(d), 9))
        j[:, :3] = -d[:, None] * n / denom
        j[:, 3:6] = (fb * (p.rays @ dn.T) - d[:, None] * (dn @ state.origin)) / denom
        rows.append(j)
        errors.append(d - p.disparity)
        sigma.append(np.full(len(d), p.sigma * max(1., np.sqrt(len(d)/24.))))
    return np.concatenate(errors), np.vstack(rows), np.concatenate(sigma)


def _system(state, cam, windows):
    r, j, scale = map(np.concatenate, zip(*(_rows(state, cam, w) for w in windows)))
    weight = 1. / (scale * np.sqrt(np.maximum(1., abs(r) / (1.4 * scale))))
    matrix = j * weight[:, None]
    norm = np.linalg.norm(matrix, axis=0)
    need((norm > cb.EPS).all(), "unobservable_column")
    u, s, v = np.linalg.svd(matrix / norm, full_matrices=False)
    need(s[-1] > .002 * s[0], "unobservable_combination")
    return r, ((v.T / norm[:, None]) / s) @ u.T * weight


def _iterate(initial, cam, windows):
    state = initial
    for _ in range(10):
        r, inv = _system(state, cam, windows)
        dx = -inv @ r
        need(np.linalg.norm(dx[3:6]) < .20 and (abs(dx[6:]) < .25 * state.sizes).all(), "diverging_fit")
        state = state.shifted(dx)
        if np.linalg.norm(dx) < 1.e-5:
            break
    need(np.linalg.norm(dx) < .025 and np.linalg.norm(dx[3:6]) < .0005, "unstable_fit")
    return state


def _residuals(state, cam, win, trace):
    r = abs(_rows(state, cam, win)[0])
    visual = r[:NOBS]
    split = NOBS + len(win.walls[0].rays)
    q = [r[NOBS:split], r[split:]]
    uv = lines.projection(state.vertices(), cam)
    aux = [float(abs(uv[eye, list(ids)] @ n - b).max()) for eye, ids, n, b in win.checks]
    trace.update(projection_max_px=float(visual.max()), projection_rms_px=float(np.sqrt(np.mean(visual**2))),
                 held_vertical_or_top_max_px=max(aux, default=None),
                 q_p90_px=[float(np.percentile(d, 90)) for d in q])
    need(visual.max() < 1.5 and trace["projection_rms_px"] < .75, "base_reprojection")
    need(not aux or max(aux) < 1.5, "held_optical_conflict")
    need(all(np.median(d) < .25 and np.percentile(d, 90) < .55 for d in q), "wall_reprojection")


def _stress(state, cam, windows, trace):
    """Shared temporal perturbations, including both bottom stops separately."""
    inv = _system(state, cam, windows)[1]
    patterns = []
    for win in windows:
        split = NOBS + len(win.walls[0].rays)
        shocks = np.zeros((split + len(win.walls[1].rays), 16))
        for eye in (0, 1):
            start = eye * len(SLOTS)
            for i in range(4):
                shocks[start+2*i:start+2*i+2, 6*eye+i] = win.sigmas[eye, 2*i]/np.sqrt(2.)
            for i in range(2):
                shocks[start+8+i, 6*eye+4+i] = win.sigmas[eye, 8+i]
        shocks[NOBS:split, 12] = cb.DATUM_PX
        shocks[split:, 13] = cb.DATUM_PX
        shocks[len(SLOTS):NOBS, 14] = win.normals[1, :, 0]*cb.SHIFT_PX
        shocks[:, 15] = shocks[:, 14]
        shocks[NOBS:, 15] = -cb.SHIFT_PX
        patterns.append(shocks)
    paths = inv[6:] @ np.vstack(patterns)
    visual = (abs(paths[:, :6])+abs(paths[:, 6:12])).max(1)
    depth = abs(paths[:, 12])+abs(paths[:, 13])
    calib = abs(paths[:, 14:]).max(1)
    stress = (visual + np.maximum(depth, calib)) / state.sizes
    trace.update(order=["up", "0-2", "0-4"], rim_mm=visual.tolist(), datum_mm=depth.tolist(),
                 calibration_mm=calib.tolist(), stress=stress.tolist())
    need(stress.max() <= cb.MAX_RELATIVE, "insufficient_metric_resolution")


def _fit(ev, frames, cam, uv0, trace, checkpoint=uninterrupted):
    trace["seed_span_px"] = cb._geometry(uv0)
    wins, poses = [], []
    for k in (1, 2):
        checkpoint(f"dark_window_{k}")
        t = trace[f"half_{k}"] = {}
        win = _window(ev, frames, cam, k, uv0, t)
        wins.append(win)
        poses.append(_iterate(win.initial, cam, [win]))
    for i, pose in enumerate(poses):
        t = trace[f"held_{2-i}"] = {}
        _residuals(pose, cam, wins[1-i], t)
    uv = [lines.projection(x.vertices()[:6], cam) for x in poses]
    drift = np.linalg.norm(uv[0] - uv[1], axis=-1).max()
    repeat = abs(poses[0].sizes-poses[1].sizes) / np.minimum(poses[0].sizes, poses[1].sizes)
    trace.update(drift_px=float(drift), discrepancy=repeat.tolist())
    need(drift < 1. and repeat.max() < .015, "surface_changed")
    a, b = [_iterate(x, cam, wins) for x in poses]
    need(np.max(abs(a.vertices()-b.vertices())) < .025, "multiple_basins")
    v = a.vertices()
    trace["joint_span_px"] = cb._geometry(lines.projection(v[:6], cam))
    level = (np.stack([_origin(cam, i) for i in (0, 1)]) - a.origin) @ a.axes[0]
    need(lines.facing(v, cam)[0, 1:].all() and (level > 0.).all() and (level < a.sizes[0]).all(),
         "unexpected_visibility")
    for i, win in enumerate(wins):
        t = trace[f"joint_{i+1}"] = {}
        _residuals(a, cam, win, t)
        _holdout(a, win, cam, t)
    sensitivity = trace["sensitivity"] = {}
    _stress(a, cam, wins, sensitivity)
    return a


def solve(ev, cam, frames, *, trace=None, rays=None, checkpoint=uninterrupted):
    """Use only captured pixels and calibrated stereo intrinsics. No file I/O."""
    trace = {} if trace is None else trace
    need(not trace, "nonempty_trace")
    need(len(frames) == 8 and all(v.dtype == DTYPE and not v.flags.writeable
         and v.flags.c_contiguous and v.shape == (480, 640) for v in frames), "read_only_burst")
    need(all(f.ctypes.data == t.ctypes.data for f, t in
             zip(ev.items, (frames[7], frames[3], frames[7]), strict=True)), "unrelated_evidence")
    for name in ("raw_left", "raw_right"):
        need(len({crc32(f[name].tobytes()) for f in frames}) == 8, "replayed_eye")
    trace["motion"] = float(burst.check([(f["raw_left"].copy(), f["raw_right"].copy()) for f in frames]))
    zones = None
    if trace["motion"] > 1.:
        need(rays is not None, "moved_surface")
        zones = scoped_motion.inspect(frames, rays)
        ev = zones.evidence(frames)
    checkpoint("dark_nomination")
    seed = trace["seed"] = {}
    _, box, _ = flank.solve(ev, cam, frames, zones=zones, trace=seed, checkpoint=checkpoint)
    uv0 = lines.projection(np.asarray(box["corners"][:6]), cam)
    state = _fit(ev, frames, cam, uv0, trace, checkpoint)
    checkpoint("dark_review")
    checked = cb._review(state, ev, cam, frames, zones, trace)
    # Do not label the common edge or the two upper endpoints as measured
    # photometric corners. The observations at them are 1-D incidences.
    v = state.vertices()
    checked.pop("observed_corners_mm")
    checked.update(method="base_hinge_research",
                   measured_base_ends_mm=v[[2, 4]].tolist(),
                   solved_hinge_mm=v[:2].tolist(), conditional_top_ends_mm=v[[3, 5]].tolist())
    return checked
