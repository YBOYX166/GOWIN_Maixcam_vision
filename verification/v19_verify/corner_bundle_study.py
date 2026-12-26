"""Research-only stereo reconstruction of two adjacent visible vertical faces.

No floor, tilt, known dimensions, range, class, aspect ratio or image archive.
A checked optical fold nominates *windows* in both eyes. Re-measure their
seven lines, six intersections and two independent disparity planes in each
half-burst. Test the unconstrained dihedral before fitting a rigid 9-DOF box.

Only six corners are witnessed. Two observed orthogonal rectangles cannot
distinguish a closed cuboid from an open L-shaped prop. Consequently the
opposite edge, volume and centre are conditional geometric inferences only.
Nothing here changes the open preview or any production gate.
Pixel reprojection cannot observe errors in the physical baseline. Scaling
the baseline by 1+epsilon scales lengths by 1+epsilon and volume by its cube.
The sensitivity challenge assumes valid camera calibration and omits this
common scale error. A low value is not an accuracy certificate.

Call study.solve(native.Evidence(frames), cam, frames, trace={}) on a single
already validated immutable eight-frame VGA burst. Caller owns transport
continuity, exposure, calibration identity and static scene isolation.
panels.Rejected/ValueError means abstain. Never use a partial trace as a fit.
"""
from dataclasses import dataclass
from zlib import crc32

import cv2
import numpy as np

from geometry_v11 import burst, field_solve, measure, panels
from geometry_v11.joint import bundle, current, facets, lines
from geometry_v11.optics import native
from geometry_v11.panels import need
from geometry_v11.quality import scoped_motion, solid_evidence, visibility
from geometry_v11.v19 import acquire, flank
from geometry_v11.v19.work_cut import uninterrupted
from udp_contest_v9 import DTYPE


# Edge directions fix the sign of every normal across all four observations.
EDGES = np.array([[0, 1], [2, 3], [4, 5], [0, 2], [1, 3], [0, 4], [1, 5]])
FACES = ((0, 1, 3, 2), (0, 1, 5, 4))
BITS = lines.COEFFICIENTS
CAMERAS = ("left", "right")
EPS = 1.e-9
# Floors for deterministic perturbation tests in IMAGE units. Not confidence
# intervals or calibration bounds. Include systematic errors shared in time.
RIM_PX = .30
DATUM_PX = .08
SHIFT_PX = .15
MAX_RELATIVE = .03


@dataclass(frozen=True)
class StereoLines:
    endpoints: np.ndarray  # (2,6,2), measured, before any stereo/y equality
    normals: np.ndarray    # (2,7,2)
    offsets: np.ndarray    # (2,7), n dot uv = offset
    sigma: np.ndarray      # (2,7), unresolved sub-pixel spread


@dataclass(frozen=True)
class Plane:
    rays: np.ndarray
    disparity: np.ndarray  # corrected for the principal-point shift
    coefficient: np.ndarray
    sigma: float
    angular_noise: float   # first-order norm of normal error, radians


@dataclass(frozen=True)
class Window:
    edges: StereoLines
    walls: tuple


@dataclass(frozen=True)
class State:
    origin: np.ndarray
    axes: np.ndarray       # orthogonal unit row vectors, either handedness
    sizes: np.ndarray      # [up, side from corner 0 to 2, side from 0 to 4]

    def vertices(self):
        return self.origin + (BITS * self.sizes) @ self.axes

    def shifted(self, dx):
        rot = cv2.Rodrigues(dx[3:6].reshape(3, 1))[0]
        return State(self.origin + dx[:3], self.axes @ rot.T, self.sizes + dx[6:])


def _geometry(uv):
    need(uv.shape == (2, 6, 2) and np.isfinite(uv).all(), "invalid_search")
    need((uv > 6.).all() and (uv < [634., 474.]).all(), "clipped_search")
    v = uv[:, 1] - uv[:, 0]
    span = uv[:, [2, 3, 4, 5]] - uv[:, 0, None]
    length = np.linalg.norm(v, axis=1)
    need((v[:, 1] < 0.).all() and length.min() > 12., "short_vertical")
    width = (v[:, None, 0] * span[..., 1] - v[:, None, 1] * span[..., 0]) / length[:, None]
    need((np.abs(width) > 12.).all() and (width[:, :2] * width[:, 2:] < 0.).all()
         and (width[:, ::2] * width[:, 1::2] > 0.).all()
         and (width[0] * width[1] > 0.).all(), "unresolved_span")
    return float(abs(width).min())


def _line(image, segment, label):
    """Fit a measured step per scan, then a line with along-edge coverage.

    No polarity sharing between eyes. A rival parallel print as strong as
    the chosen step removes that scan. Rejected scans cannot vote for a rim.
    """
    a, b = segment
    tangent = b - a
    length = np.linalg.norm(tangent)
    need(length > 12., "short_line_" + label)
    tangent /= length
    normal = np.array([-tangent[1], tangent[0]])
    margin = max(.08, 2.2 / length)
    t = np.linspace(margin, 1. - margin, min(48, int(length)))
    centre = a + (t * length)[:, None] * tangent
    x = np.arange(-5., 5.01, .5)
    intensity = lines.sample(image, centre[:, None, :] + x[None, :, None] * normal)
    derivative = intensity[:, 2:] - intensity[:, :-2]
    x = x[1:-1]
    peak = np.argmax(abs(derivative), axis=1)
    signed = derivative[np.arange(len(t)), peak]
    dx = abs(x - x[peak, None])
    mass = np.maximum(0., derivative * np.sign(signed)[:, None]) * (dx <= 1.5)
    position = (mass @ x) / np.maximum(EPS, mass.sum(axis=1))
    rival = np.max((dx >= 2.5) * abs(derivative), axis=1)
    valid = (abs(signed) >= 4.) & (rival < .80 * abs(signed)) & (abs(x[peak]) < 3.75)
    need(valid.sum() >= max(6, .40 * len(t)), "no_step_" + label)
    design = np.column_stack([np.ones(len(t)), (t - .5) * length])
    coeff = np.array([np.median(position[valid]), 0.])
    for _ in range(5):
        err = position - design @ coeff
        weights = valid / np.maximum(1., abs(err) / .38)
        coeff = np.linalg.solve((design.T * weights) @ design, design.T @ (weights * position))
    residual = abs(position - design @ coeff)
    support = valid & (residual < .85)
    need(support.sum() >= max(6, .4 * len(t)) and t[support].min() <= .30
         and t[support].max() >= .70 and len(np.unique((4*t[support]).astype(int))) >= 3,
         "patchy_" + label)
    sigma = 1.4826 * float(np.median(residual[support]))
    need(sigma < .58 and abs(coeff[0]) + abs(coeff[1]) * length * .5 <= 3.5, "bent_" + label)
    n = normal - coeff[1] * tangent
    n /= np.linalg.norm(n)
    return n, float(n @ ((a + b) * .5 + coeff[0] * normal)), max(sigma, RIM_PX)


def _intersect(normals, offsets, i, j):
    rows = normals[[i, j]]
    need(abs(np.linalg.det(rows)) > .30, "grazing_corner")
    return np.linalg.solve(rows, offsets[[i, j]])


def _measure_eyes(eyes, uv0, cam, trace):
    normals, offsets, sigma, endpoints = [], [], [], []
    closure = 0.
    for eye, image in enumerate(eyes):
        fits = [_line(image, seg, f"{CAMERAS[eye]}_{i}") for i, seg in enumerate(uv0[eye, EDGES])]
        n, b, s = map(np.asarray, zip(*fits))
        normals.append(n)
        offsets.append(b)
        sigma.append(s)
        q = np.empty((6, 2), float)
        for side in (0, 1):
            for top in (0, 1):
                horizontal = 3 + side * 2 + top
                joint = _intersect(n, b, 0, horizontal)
                if side == 0:
                    q[top] = joint
                else:
                    closure = max(closure, float(np.linalg.norm(joint - q[top])))
                    q[top] = .5 * (q[top] + joint)
                q[2 + 2 * side + top] = _intersect(n, b, 1 + side, horizontal)
        endpoints.append(q)
    points = np.array(endpoints)
    gap = points[0] - points[1]
    trace.update(closure_px=closure, epipolar_px=float(abs(gap[:, 1]).max()), aperture_px=_geometry(points))
    need(closure < 1.25, "unjoined_crease")
    need(trace["epipolar_px"] < 1.20 and (gap[:, 0] > cam["d_cx"]).all(), "unpaired_corner")
    return StereoLines(points, np.array(normals), np.array(offsets), np.array(sigma))


def _plane(vertices, q, reliable, cam, label):
    """Select one observed native code per cell, no depth interpolation."""
    lo = np.floor(vertices.min(0)).astype(int)
    hi = np.ceil(vertices.max(0)).astype(int)
    x, y = lo
    w, h = hi - lo + 1
    mask = np.zeros((h, w), "u1")
    cv2.fillConvexPoly(mask, np.rint(vertices - lo).astype("i"), 1)
    mask = cv2.erode(mask, np.ones((9, 9), "u1"), borderType=cv2.BORDER_CONSTANT, borderValue=0)
    yy, xx = np.nonzero(reliable[y:y+h, x:x+w] & mask.astype(bool))
    need(len(yy) >= 32, "insufficient_q_" + label)
    xx += x
    yy += y
    cell = yy // 8 * 80 + xx // 8
    # Tie-break with distance to cell centre, not d. Selecting the median d
    # as a cell average biases planes along disparity gradients near an edge.
    index = np.lexsort(((xx % 8 - 3.5)**2 + (yy % 8 - 3.5)**2, cell))
    pick = index[np.r_[True, np.diff(cell[index]) != 0]]
    xy = np.column_stack([xx[pick], yy[pick]])
    d = q[yy[pick], xx[pick]].astype(float) / 64. - cam["d_cx"]
    need(len(d) >= 8 and (d > 0.).all(), "sparse_q_" + label)
    rays = panels.rays(xy, cam)
    wt = np.ones_like(d)
    for _ in range(6):
        coef, _, rank, _ = np.linalg.lstsq(rays * wt[:, None], d * wt, rcond=None)
        need(rank == 3, "edge_on_" + label)
        residual = abs(d - rays @ coef)
        sigma = max(DATUM_PX, 1.4826 * float(np.median(residual)))
        wt = 1. / np.sqrt(np.maximum(1., residual / (1.4 * sigma)))
    good = residual < .5
    trace_length = np.linalg.norm(coef)
    need(sigma < .30 and good.mean() >= .80 and good.sum() >= 8 and trace_length > EPS,
         "rough_q_" + label)
    # Check spread along both local directions in the image. A few clean
    # rows of a very tall wall cannot substitute for a missing side plane.
    basis = np.stack([vertices[1]-vertices[0], vertices[3]-vertices[0]])
    st = (xy[good] - vertices[0]) @ np.linalg.inv(basis)
    need((np.ptp(st, axis=0) > [.50, .35]).all(), "patch_q_" + label)
    normal = coef / trace_length
    cov = np.linalg.inv(rays[good].T @ rays[good]) * sigma**2
    proj = np.eye(3) - np.outer(normal, normal)
    angle = np.sqrt(max(0., np.trace(proj @ cov @ proj))) / trace_length
    need(angle < .12, "unresolved_q_slope_" + label)
    # Keep outliers in the constrained challenge. A free fit alone may
    # select the wrong wall or a secondary object.
    return Plane(rays, d, coef, sigma, float(angle))


def _outside(vertices, plane, q, reliable, cam, label):
    """Veto one-sided co-planar print continuation or a foreground layer.

    Beyond the correlation footprint a same-plane continuation can be much
    further away than the proposed edge itself. Compare to the extrapolated
    plane AND the depth at the edge. A very short extension might not reach
    the first offset so this veto alone cannot prove physical termination.
    """
    edge = vertices[2:4]
    direction = edge[1] - edge[0]
    outward = np.array([direction[1], -direction[0]]) / np.linalg.norm(direction)
    if outward @ (edge.mean(0) - vertices.mean(0)) < 0.:
        outward *= -1.
    anchor = edge[0] + np.linspace(.16, .84, 21)[:, None] * direction
    loc = np.rint(anchor[:, None] + np.arange(9., 22.)[None, :, None] * outward).astype(int)
    x, y = loc.transpose(2, 0, 1)
    need((x >= 3).all() and (x < 637).all() and (y >= 3).all() and (y < 477).all(), "clipped_rim")
    ray = panels.rays(loc.reshape(-1, 2), cam)
    extension = (ray @ plane.coefficient).reshape(x.shape)
    border = (panels.rays(anchor, cam) @ plane.coefficient)[:, None]
    d = q[y, x].astype(float) / 64. - cam["d_cx"]
    conflict = reliable[y, x] & ((abs(d - extension) < .50) | (d > border - .40))
    need(not any(part.mean() > .25 for part in np.split(conflict, 3)), "near_or_print_" + label)


def _window(ev, cam, frames, uv0, k, trace):
    frag = frames[4*(k-1):4*k]
    eyes = tuple(np.mean([v[name] for v in frag], axis=0, dtype="f") for name in CAMERAS)
    edges = _measure_eyes(eyes, uv0, cam, trace)
    points = edges.endpoints[0]
    q = ev.med[k]
    # pairs is the half-window median agreement. pool separately requires
    # endpoint slot 4 or 8 and >=3 raw hits. Require agreement with THAT slot.
    last = frag[-1]["disp_q"]
    reliable = ev.pairs[k] & (ev.pool[k] >= 3) & (abs(q.astype("i") - last) <= 16)
    planes = []
    for i, ids in enumerate(FACES):
        vertices = points[list(ids)]
        p = _plane(vertices, q, reliable, cam, str(i))
        _outside(vertices, p, q, reliable, cam, str(i))
        planes.append(p)
    a, b = [p.coefficient / np.linalg.norm(p.coefficient) for p in planes]
    dihedral = float(np.rad2deg(np.arccos(np.clip(abs(a @ b), 0., 1.))))
    angular_noise = float(np.rad2deg(np.hypot(*(p.angular_noise for p in planes))))
    trace.update(tile_counts=[len(p.rays) for p in planes], angle_deg=dihedral, noise_deg=angular_noise,
                 plane_sigma_px=[p.sigma for p in planes])
    # A narrow, ill-conditioned fit cannot get a dihedral pass by inflating
    # its own uncertainty. This is a consistency gate, not an angle prior.
    need(90. - dihedral + 2. * angular_noise < 12., "nonorthogonal_or_unresolved")
    d = edges.endpoints[0, :, 0] - edges.endpoints[1, :, 0] - cam["d_cx"]
    pred = np.stack([panels.rays(points, cam) @ p.coefficient for p in planes])
    mismatch = max(float(abs(pred[i, list(ids)] - d[list(ids)]).max()) for i, ids in enumerate(FACES))
    hinge = float(abs(pred[0, :2] - pred[1, :2]).max())
    trace.update(ray_mismatch_px=mismatch, hinge_mismatch_px=hinge)
    need(mismatch < 1.25 and hinge < .82, "disconnected_walls")
    return Window(edges, tuple(planes))


def _initial(win, cam):
    uv = win.edges.endpoints
    rays = panels.rays(uv[0], cam)
    # The two plane predictions are independent at 0 and 1. The nominal
    # conjunction is only an initializer; no equality is presumed elsewhere.
    pred = np.stack([rays @ p.coefficient for p in win.walls])
    d = np.r_[.5 * (pred[0, :2] + pred[1, :2]), pred[0, 2:4], pred[1, 4:6]]
    need((d > 0.).all(), "unresolved_positive_disparity")
    xyz = (cam["fx"] * cam["baseline_mm"] / d)[:, None] * rays
    basis = np.column_stack([np.ones(6), BITS[:6]])
    coeff = np.linalg.lstsq(basis, xyz, rcond=None)[0]
    spans = np.linalg.norm(coeff[1:], axis=1)
    need((spans > 0.).all(), "zero_span")
    u, s, v = np.linalg.svd(coeff[1:] / spans[:, None])
    need((abs(s - 1.) < .20).all(), "skew_seed")
    axes = u @ v
    return State(xyz.mean(0) - ((BITS[:6] * spans) @ axes).mean(0), axes, spans)


def _linearize(state, cam, win):
    """Point-to-measured-line and two physical Q6 plane residuals.

    Derivatives use infinitesimal left multiplication of each axis, with
    the common bottom corner fixed. Neither a floor nor a pose prior is used.
    """
    vertices = state.vertices()[:6]
    need((vertices[:, 2] > 0.).all() and (state.sizes > 0.).all(), "negative_geometry")
    delta = vertices - state.origin
    jac = np.empty((6, 3, 9))
    jac[:, :, :3] = np.eye(3)
    jac[:, :, 3:6] = np.cross(np.eye(3), delta[:, None]).transpose(0, 2, 1)
    jac[:, :, 6:] = state.axes.T * BITS[:6, None, :]
    e = win.edges
    uv = lines.projection(vertices, cam)
    # Shape [eye, line, endpoint, xy]. Both endpoints share one line noise
    # floor, so two evaluations must not create two full independent votes.
    errors = [(np.sum(uv[:, EDGES] * e.normals[:, :, None], axis=-1)
               - e.offsets[:, :, None]).reshape(-1)]
    scales = [np.repeat(e.sigma.ravel() * np.sqrt(2.), 2)]
    centres = np.array([[0., 0., 0.], [cam["baseline_mm"], 0., 0.]])
    q = vertices[EDGES][None] - centres[:, None, None, :]
    dz = q[..., 2:]
    nxy = e.normals[:, :, None, :] * [cam["fx"], cam["fy"]] / dz
    dproj = np.concatenate((nxy, -np.sum(nxy * q[..., :2], axis=-1, keepdims=True) / dz), axis=-1)
    blocks = [np.einsum("eilj,iljk->eilk", dproj, jac[EDGES]).reshape(-1, 9)]
    fb = cam["fx"] * cam["baseline_mm"]
    for plane, n in zip(win.walls, state.axes[[2, 1]]):
        denom = float(state.origin @ n)
        need(denom > EPS, "invisible_wall")
        d = fb * (plane.rays @ n) / denom
        need((d > 0.).all(), "reverse_ray")
        dn = np.cross(np.eye(3), n)
        j = np.zeros((len(d), 9))
        j[:, :3] = -d[:, None] * n / denom
        j[:, 3:6] = (fb * (plane.rays @ dn.T) - d[:, None] * (dn @ state.origin)) / denom
        errors.append(d - plane.disparity)
        # Q6 cells from a surface share correlated errors. Bound total
        # leverage of each face separately, even if the front is much larger.
        scales.append(np.full(len(d), plane.sigma * max(1., np.sqrt(len(d) / 24.))))
        blocks.append(j)
    return np.concatenate(errors), np.vstack(blocks), np.concatenate(scales)


def _system(state, cam, observations):
    residual, jac, scale = map(np.concatenate, zip(*(_linearize(state, cam, win) for win in observations)))
    weight = 1. / (scale * np.sqrt(np.maximum(1., abs(residual) / (1.4 * scale))))
    matrix = jac * weight[:, None]
    size = np.linalg.norm(matrix, axis=0)
    need((size > EPS).all(), "unobservable_column")
    u, s, v = np.linalg.svd(matrix / size, full_matrices=False)
    need(s[-1] > .002 * s[0], "unobservable_combination")
    # Inverse in physical mm / pixel and radian / pixel units.
    inverse = ((v.T / size[:, None]) / s) @ u.T * weight
    return residual, inverse


def _iterate(initial, cam, observations):
    fit = initial
    for _ in range(9):
        residual, inv = _system(fit, cam, observations)
        dx = -inv @ residual
        need(np.linalg.norm(dx[3:6]) < .2 and (abs(dx[6:]) < .25 * fit.sizes).all(), "diverging_fit")
        fit = fit.shifted(dx)
        if np.linalg.norm(dx) < 1.e-5:
            break
    need(np.linalg.norm(dx) < .025 and np.linalg.norm(dx[3:6]) < .0005, "unstable_fit")
    return fit


def _residuals(state, cam, win, trace):
    uv = lines.projection(state.vertices()[:6], cam)
    errors = np.linalg.norm(uv - win.edges.endpoints, axis=-1)
    r = _linearize(state, cam, win)[0]
    split = 28 + len(win.walls[0].rays)
    plane_error = [abs(r[28:split]), abs(r[split:])]
    p90 = [float(np.percentile(v, 90)) for v in plane_error]
    med = [float(np.median(v)) for v in plane_error]
    trace.update(projection_max_px=float(errors.max()), projection_rms_px=float(np.sqrt((errors**2).mean())),
                 q_p90_px=p90, q_median_px=med)
    need(errors.max() < 1.50 and trace["projection_rms_px"] < .75, "corner_reprojection")
    need(max(med) < .25 and max(p90) < .55, "wall_reprojection")


def _stress(state, cam, observations, trace):
    """First-order, coherent perturbations. Never claim statistical coverage."""
    _, response = _system(state, cam, observations)
    # Unlike an independent-pixel covariance, each disturbance is *shared*
    # by every exposure. Use separate and paired-eye biases for each line.
    design = []
    for w in observations:
        count = [len(p.rays) for p in w.walls]
        n = 28 + sum(count)
        shocks = np.zeros((n, 19))
        for eye in (0, 1):
            for i in range(7):
                row = eye * 14 + i * 2
                shocks[row:row+2, 7*eye+i] = RIM_PX
        shocks[28:28+count[0], 14] = DATUM_PX
        shocks[28+count[0]:, 15] = DATUM_PX
        shocks[14:28, 16] = np.repeat(w.edges.normals[1, :, 0] * SHIFT_PX, 2)
        # A disparity-zero calibration perturbation also displaces the
        # predicted right x by the opposite sign. Keep datum and eye shift
        # coupled in this mode, independently of a Q6-only additive bias.
        shocks[14:28, 17] = shocks[14:28, 16]
        shocks[28:, 17] = -SHIFT_PX
        shocks[28:, 18] = DATUM_PX
        design.append(shocks)
    paths = response[6:] @ np.vstack(design)
    # Bound each line shifted jointly or oppositely in the two eyes, then
    # combine the worst individual line with a separate instrument shift.
    rim = abs(paths[:, :7]) + abs(paths[:, 7:14])
    depth = abs(paths[:, 14]) + abs(paths[:, 15])
    calib = abs(paths[:, 16:]).max(axis=1)
    stress = (rim.max(1) + np.maximum(depth, calib)) / state.sizes
    trace.update(order=["up", "0-2", "0-4"], rim_mm=rim.max(1).tolist(),
                 datum_mm=depth.tolist(), calibration_mm=calib.tolist(), stress=stress.tolist())
    need(float(stress.max()) <= MAX_RELATIVE, "insufficient_metric_resolution")


def _fit(ev, cam, frames, uv0, trace, checkpoint):
    trace["seed_span_px"] = _geometry(uv0)
    windows, poses = [], []
    for k in (1, 2):
        checkpoint(f"corner_window_{k}")
        t = trace[f"half_{k}"] = {}
        w = _window(ev, cam, frames, uv0, k, t)
        windows.append(w)
        poses.append(_iterate(_initial(w, cam), cam, [w]))
    # Cross-validation before pooling. Both independent fits must explain
    # the opposite half, including the independent Q6 observations.
    for i, pose in enumerate(poses):
        t = trace[f"held_{2-i}"] = {}
        _residuals(pose, cam, windows[1-i], t)
    drift = np.linalg.norm(windows[0].edges.endpoints - windows[1].edges.endpoints, axis=-1)
    repeat = abs(poses[0].sizes - poses[1].sizes) / np.minimum(poses[0].sizes, poses[1].sizes)
    trace.update(drift_px=float(drift.max()), discrepancy=repeat.tolist())
    need(drift.max() < 1. and repeat.max() < .015, "surface_changed")
    a = _iterate(poses[0], cam, windows)
    b = _iterate(poses[1], cam, windows)
    need(np.max(abs(a.vertices() - b.vertices())) < .025, "multiple_basins")
    for i, win in enumerate(windows):
        t = trace[f"joint_{i+1}"] = {}
        _residuals(a, cam, win, t)
    v = a.vertices()
    faces = lines.facing(v, cam)
    # If a third face is exposed this two-face protocol has not proved
    # its boundary. A different solver must account for that observation.
    centres = np.array([[0., 0., 0.], [cam["baseline_mm"], 0., 0.]])
    level = (centres - a.origin) @ a.axes[0]
    need(faces[0, 1:].all() and (level > 0.).all() and (level < a.sizes[0]).all(),
         "unexpected_visibility")
    trace["joint_span_px"] = _geometry(lines.projection(v[:6], cam))
    sensitivity = trace["sensitivity"] = {}
    _stress(a, cam, windows, sensitivity)
    return a


def _review(state, ev, cam, frames, zones, trace):
    """Re-run the pre-existing fold witnesses at the changed pose."""
    v = state.vertices()
    uv = lines.projection(v, cam)
    need((uv > 5.).all() and (uv < [635., 475.]).all(), "truncated_box")
    box = dict(measure.geometry(state.sizes[[1, 2, 0]], v, cam), method="facets")
    if zones is not None:
        zones.disjoint(box)
    # This chart is the fitted frame for optical checks, not a visible floor.
    up = state.axes[0]
    chart = native.Chart((up, -float(up @ state.origin)), cam)
    raw = bundle.quantized_observations(cam, v, *ev.observed)
    need(min(raw.counts[1:]) >= 6, "sparse_side")
    flat = facets.flat_challenge(cam, v, *ev.observed)
    trace["flat_gain_px"] = float(flat["gain_px"])
    need(trace["flat_gain_px"] > 2./64., "printed_panel")
    checks = facets.outlines(chart, ev.eyes, box)
    need(checks["fold"] > .12 and checks["corner"] > .25 and checks["short_arc"] > .15, "unconfirmed_end")
    field_solve.witness(v, frames, cam)
    visibility.check(frames, cam, box)
    solid_evidence.outside(box, cam, ev.observed)
    eyes = flank.lightcurve(ev.eyes)
    engine = current.Refit(chart, eyes, *ev.observed, box)
    acquire.half_check(trace, ev, engine)
    solid_evidence.check(box, cam, eyes, ev.observed, refit=engine)
    # Deliberately do not return a production box (or a top-level "dims").
    return dict(method="corner_bundle_research", accuracy_verified=False, floor_observed=False,
                scale_source="external_stereo_calibration",
                hidden_inferred=True, observed_corners_mm=v[:6].tolist(),
                rectangular_hypothesis=dict(dims_mm=box["dims"], center_mm=box["xyz"],
                                            volume_cm3=box["volume_cm3"],
                                            rig_range_mm=box["rig_range_mm"],
                                            inferred_corners_mm=v[6:].tolist()),
                stress_fraction=trace["sensitivity"]["stress"], stress_order=["up", "0-2", "0-4"])


def solve(ev, cam, frames, *, trace=None, rays=None, checkpoint=uninterrupted):
    """Independently reconstruct a checked optical fold. See module contract."""
    trace = {} if trace is None else trace
    need(not trace, "nonempty_trace")
    need(len(frames) == 8 and all(v.dtype == DTYPE and not v.flags.writeable
         and v.flags.c_contiguous and v.shape == (480, 640) for v in frames), "read_only_burst")
    need(all(f.ctypes.data == t.ctypes.data for f, t in
             zip(ev.items, (frames[7], frames[3], frames[7]), strict=True)),
         "unrelated_evidence")
    # Detect frozen/replayed eye planes. CRC is a duplicate-content check,
    # not an identity or transport authentication mechanism.
    for name in ("raw_left", "raw_right"):
        need(len({crc32(f[name].tobytes()) for f in frames}) == 8, "replayed_eye")
    trace["motion"] = float(burst.check([(f["raw_left"].copy(), f["raw_right"].copy()) for f in frames]))
    zones = None
    if trace["motion"] > 1.:
        need(rays is not None, "moved_surface")
        zones = scoped_motion.inspect(frames, rays)
        ev = zones.evidence(frames)
    checkpoint("corner_nomination")
    seed = trace["seed"] = {}
    _, box, _ = flank.solve(ev, cam, frames, zones=zones, trace=seed, checkpoint=checkpoint)
    # Only projected centres of the six visible corners cross this boundary.
    uv0 = lines.projection(np.array(box["corners"][:6]), cam)
    state = _fit(ev, cam, frames, uv0, trace, checkpoint)
    checkpoint("corner_review")
    return _review(state, ev, cam, frames, zones, trace)
