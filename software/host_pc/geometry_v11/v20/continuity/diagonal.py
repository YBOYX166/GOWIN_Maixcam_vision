"""Independent range from the opposite outer edges of an upright solid.

The initial cuboid locates the edge searches. Its size, centre and angles
never enter a measurement equation. FPGA Q6 is the only depth source.
"""
from dataclasses import dataclass

import cv2
import numpy as np

from . import borders
from .borders import need
from ..wire import reliable
from ... import measure


# Observed endpoints are outer A, outer B and the common near vertical
# (bottom then top). A and B must be horizontally opposite, not adjacent.
WALLS = ((0, 4, 5, 1), (2, 4, 5, 3))
SEG = ((1, 5), (2, 6), (1, 3), (5, 7), (2, 3), (6, 7), (3, 7))


def unit(a):
    size = np.linalg.norm(a)
    need(np.isfinite(size) and size > 1.e-8, "collapsed_direction")
    return a / size


def through(p, q):
    line = np.cross(np.r_[p, 1.], np.r_[q, 1.])
    mag = np.linalg.norm(line[:2])
    need(mag > 1.e-7, "coincident_points")
    return line / mag


def meet(a, b):
    intersection = np.cross(a, b)
    need(abs(intersection[2]) > .07, "grazing_intersection")
    return intersection[:2] / intersection[2]


def center(p):
    # The diagonals intersect at the projection of the 3D centre. Taking
    # the mean of their image endpoints would give the nearer edge a bias.
    return meet(through(p[0], p[3]), through(p[1], p[2]))


def trace(image, segment):
    """Keep the shape of each intensity step when combining different contrasts.

    Per-pixel clipping turns one strong edge into multiple equal maxima. Use
    one normalization per perpendicular ray. Competing peaks remain visible.
    """
    delta = segment[1]-segment[0]
    n = unit(delta[[1, 0]] * [-1., 1.])
    t = np.linspace(-.4, .4, 29)
    grid = np.arange(-6., 6.1, .5)
    rays = segment.mean(0) + delta*t[:, None, None] + grid[:, None]*n
    need((rays > 0.).all() and (rays < np.array(image.shape[::-1])-1).all(), "clipped_scan")
    scan = cv2.remap(image, rays.astype(np.float32), None, cv2.INTER_LINEAR).astype(float)
    gradient = scan[:, 4:] - scan[:, :-4]
    contrast = gradient / np.maximum(25., abs(gradient).max(1, keepdims=True))
    bias, slope = np.meshgrid(np.arange(-3., 3.1, .5), np.arange(-4., 4.1, 1.))
    offset = bias.ravel()[:, None] + slope.ravel()[:, None]*t
    index = np.rint((offset-grid[2])*2.).astype(int)
    vote = contrast[np.arange(len(t)), index].mean(1)
    best = abs(vote).argmax()
    separate = abs(bias.ravel()-bias.ravel()[best]) >= 2.5
    if abs(vote[best]) < .40 or abs(vote[separate]).max() > .91*abs(vote[best]):
        return None
    sign = np.sign(vote[best])
    design1 = np.column_stack([np.ones_like(t), t])
    expected = offset[best]
    mid = (grid[1:]+grid[:-1]) * .5
    for _ in range(3):
        response = np.maximum(0., np.diff(scan)*sign)
        response *= abs(mid-expected[:, None]) < 2.
        y = response @ mid / np.maximum(1., response.sum(1))
        valid = response.sum(1) >= 10.
        if valid.sum() < 15:
            return None
        w = valid / np.maximum(1., abs(y-expected)/.25)
        coeff = np.linalg.solve((design1.T*w) @ design1, (design1.T*w) @ y)
        expected = design1 @ coeff
    err = abs(y-expected)
    keep = valid & (err < .60)
    noise = np.median(err[valid])
    if keep.sum() < 15 or np.ptp(t[keep]) < .5 or noise > .40:
        return None
    ends = segment + (coeff[0] + coeff[1]*np.array([-.5,.5]))[:, None]*n
    return through(*ends), max(.45, 3.*noise)


def observed(projected, image):
    fits = []
    for k, (a, b) in enumerate(SEG):
        segment = projected[[a, b]]
        need(np.linalg.norm(segment[1]-segment[0]) >= 12., "segment_short")
        pair = trace(image, segment)
        need(pair is not None, "missing_" + ("outer" if k < 2 else "hinge" if k == 6 else "end"))
        fits.append(pair)
    lines, spreads = zip(*fits, strict=True)
    corners = [meet(lines[i], lines[j]) for i, j in ((0, 2), (0, 3), (1, 4), (1, 5))]
    for indices in ((2, 4, 6), (3, 5, 6)):
        matrix = np.stack([lines[j] / spreads[j] for j in indices])
        point = np.linalg.lstsq(matrix[:, :2], -matrix[:, 2], rcond=1.e-7)[0]
        need(np.max(abs(matrix[:, :2] @ point + matrix[:, 2])) <= 3., "open_hinge")
        corners.append(point)
    points = np.stack(corners)
    need(np.isfinite(points).all() and (points >= 2.).all() and
         (points < [image.shape[1]-2, image.shape[0]-2]).all(), "off_image")
    need(np.linalg.norm(points - projected[[1, 5, 2, 6, 3, 7]], axis=1).max() <= 6., "wrong_corner")
    signs = points[:4] @ lines[-1][:2] + lines[-1][2]
    need(np.all(signs[:2]*signs[2:] < 0.), "inconsistent_order")
    return points


def interior(p, quad):
    """A whole 13x11 footprint, including half a pixel of rounding."""
    edges = np.roll(quad, -1, axis=0) - quad
    normals = edges[:, [1, 0]] * np.array([-1., 1.])
    norms = np.linalg.norm(normals, axis=1)
    need(np.min(norms) > 1.e-4, "degenerate_wall")
    normals /= norms[:, None]
    side = np.sign(np.sum((quad.mean(0) - quad) * normals, axis=1))
    need(np.all(side == side[0]) and side[0] != 0., "nonconvex_quad")
    offset = np.sum((p[:, None] - quad)*normals, axis=2) * side
    return (offset > (abs(normals) @ np.array([6.5, 5.5]))).all(1)


def design(points, axis, uv):
    # d_i = d0 + v*a + u*b_i, where u vanishes on the observed crease.
    # Each wall has its own slope. Both must meet on the same measured line.
    origin = points[4:].mean(0)
    along = points[5] - points[4]
    normal = unit(along[[1, 0]] * [-1., 1.])
    extent = normal @ (points[2*axis:2*axis+2].mean(0) - origin)
    need(abs(extent) > 1.e-4, "collapsed_side")
    x = np.zeros((len(uv), 4), float)
    x[:, 0] = 1.
    x[:, 1] = (uv-origin) @ along / (along @ along)
    x[:, 2+axis] = (uv-origin) @ normal / extent
    return x


@dataclass(frozen=True, repr=False)
class Patch:
    matrix: np.ndarray
    observed: np.ndarray
    cells: np.ndarray
    weight: np.ndarray


def sample(frames, views, axis, cam):
    left, right = [v[list(WALLS[axis])] for v in views]
    x0, y0 = np.ceil(left.min(0)).astype(int)
    x1, y1 = np.floor(left.max(0)).astype(int)
    y, x = np.mgrid[y0:y1:3, x0:x1:3].reshape(2, -1)
    uv = np.column_stack([x, y])
    uv = uv[interior(uv, left)]
    need(len(uv) > 0, "thin_wall")
    x, y = uv.T
    q = np.stack([f["disp_q"][y, x] for f in frames])
    conf = np.stack([f["conf"][y, x] for f in frames])
    good = reliable(q, conf)
    n = good.sum(0)
    ordered = np.sort(np.where(good, q, 65535), axis=0)
    median = ordered[n//2, np.arange(len(n))]/64.
    keep = (n >= len(frames)//2 + 1) & (median > cam["d_cx"])
    partner = uv - np.column_stack([median, np.zeros_like(median)])
    keep &= interior(partner, right)
    need(keep.sum() >= 12, "few_native_points")
    d = median[keep] - cam["d_cx"]
    mat = design(views[0], axis, uv[keep])
    local = np.column_stack([mat[:, 2+axis], mat[:, 1]+.5])
    index = np.clip(np.floor(local*4).astype(int), 0, 3)
    cells = index @ [1, 4]
    counts = np.bincount(cells, minlength=16)
    used = np.count_nonzero(counts)
    need(used >= 4 and np.min(np.ptp(local, axis=0)) >= .30, "poor_wall_coverage")
    return Patch(mat, d, cells, 1./(used*counts[cells]))


def planes(patches):
    """Robust coupled fit in disparity. No initial estimate of depth."""
    mat, q, w = [np.concatenate([getattr(p, k) for p in patches]) for k in
                 ("matrix", "observed", "weight")]
    need(mat.shape == (len(q), 4) and
         np.linalg.cond(mat * np.sqrt(w[:, None])) < 100., "poor_hinge")
    weight = w.copy()
    beta = None
    for _ in range(32):
        scale = np.sqrt(weight)
        nxt, _, rank, _ = np.linalg.lstsq(mat * scale[:, None], q * scale, rcond=1.e-8)
        need(rank == 4 and np.isfinite(nxt).all(), "singular_disparity")
        error = mat @ nxt - q
        if beta is not None and np.max(abs(nxt-beta)) < 1.e-5:
            break
        beta = nxt
        sigma = max(1./64., 1.4826*np.median(abs(error-np.median(error))))
        weight = w / np.maximum(1., abs(error)/(1.345*sigma))
    else:
        raise ValueError("nonconvergent_hinge")
    stats = []
    for p in patches:
        e = p.matrix @ nxt - p.observed
        m = np.array([np.median(e[p.cells == k]) for k in np.unique(p.cells)])
        need(np.median(abs(m)) <= .5, "native_disagreement")
        stats.append(dict(count=len(e), cells=len(m), median_abs_px=float(np.median(abs(m)))))
    return nxt, stats


def unfold(views, coeff, cam):
    left, right = views
    d = np.empty(6)
    for axis, quad in enumerate(WALLS):
        idx = list(quad)
        d[idx] = design(left, axis, left[idx]) @ coeff
    need((d > 0.).all() and (d + cam["d_cx"] < 96).all(), "unsupported_disparity")
    z = cam["fx"] * cam["baseline_mm"] / d
    rays = np.column_stack([(left-[cam["cx"], cam["cy"]])/[cam["fx"], cam["fy"]], np.ones(6)])
    xyz = z[:, None] * rays
    projected = borders.projection(xyz, cam)
    need(np.linalg.norm(projected[1] - right, axis=1).max() < 3., "right_tip_disagreement")
    midpoints = (xyz[:2] + xyz[[3, 2]]) / 2.
    cen = midpoints.mean(0)
    observed_center = np.stack([center(k) for k in views])
    reprojected = borders.projection(midpoints, cam)
    disagreement = np.linalg.norm(observed_center[:, None]-reprojected, axis=-1)
    need(disagreement.max() < 2., "diagonal_rays_disagree")
    need(np.linalg.norm(midpoints[0]-midpoints[1]) < .02*cen[2], "depth_unstable")

    # Orthogonal Procrustes restores a rigid cuboid from the measured edges.
    mids = xyz.reshape(3, 2, 3).mean(1)
    height = np.mean(xyz[1::2]-xyz[0::2], axis=0)
    edges = np.stack([height, mids[2]-mids[1], mids[2]-mids[0]])
    magnitudes = np.linalg.norm(edges, axis=1)
    need(magnitudes.min() > 0., "flat")
    axes = edges / magnitudes[:, None]
    need(np.max(abs(axes @ axes.T - np.eye(3))) < .15, "non_orthogonal_walls")
    u, _, vh = np.linalg.svd(axes)
    ortho = u @ vh
    lengths = np.sum(edges*ortho, axis=1)
    bits = ((np.arange(8)[:, None] & [1, 2, 4]) > 0).astype(float) - .5
    verts = cen + bits @ (lengths[:, None]*ortho)
    uv = borders.projection(verts[[2, 3, 4, 5, 6, 7]], cam)
    mismatch = np.linalg.norm(uv - np.stack(views), axis=2)
    need(mismatch.max() < 4., "poor_cuboid_reprojection")
    dims = [max(lengths[1:]), min(lengths[1:]), lengths[0]]
    box = measure.geometry(dims, verts, cam)
    return box, dict(ray_error_px=float(disagreement.max()), tip_error_px=float(mismatch.max()),
                     center_span_mm=float(np.linalg.norm(midpoints[0]-midpoints[1])))


def attempt(frames, cam, seed):
    pose = borders.Pose.read(seed, cam)
    pose.visible(cam)
    init = borders.projection(pose.xyz(), cam)
    views = []
    for eye, name in enumerate(("left", "right")):
        img = np.zeros(frames[0][name].shape, dtype=np.uint16)
        for f in frames:
            img += f[name]
        views.append(observed(init[eye], ((img + len(frames)//2)//len(frames)).astype(np.uint8)))
    need(np.max(abs(views[0][:, 1]-views[1][:, 1])) < 2., "epipolar_mismatch")
    patches = [sample(frames, views, i, cam) for i in (0, 1)]
    beta, stats = planes(patches)
    box, trace = unfold(views, beta, cam)
    return box, dict(trace, patches=stats)


def analyze(frames, cam, seed):
    """Check disjoint four-frame ranges against the eight-frame solution.

    Callers verify registration, exposure IDs and stationarity. The result
    is diagnostic even if all checks agree. No truth or nominal distance.
    """
    out = dict(model=None, reason="no_seed", diagnostic_only=True, metric_authorized=False)
    if seed is None:
        return out
    try:
        need(len(frames) == 8 and all(isinstance(f, np.ndarray) and
             f.shape == (cam.get("height", 480), cam.get("width", 640))
             and f.dtype.names is not None and {"left", "right", "disp_q", "conf"} <= set(f.dtype.names)
             and f["left"].dtype == f["right"].dtype == f["conf"].dtype == np.uint8
             and f["disp_q"].dtype == np.uint16 for f in frames), "unexpected_sampling")
        need(all(not np.shares_memory(f, other) for i, f in enumerate(frames)
                 for other in frames[:i]), "duplicate_images")
        box, trace = attempt(frames, cam, seed)
        out["trace"] = trace
        spans = []
        for part in (frames[:4], frames[4:]):
            half, _ = attempt(part, cam, seed)
            spans.append(np.linalg.norm(np.array(box["xyz"])-half["xyz"]))
        trace["replicate_span_mm"] = float(max(spans))
        need(max(spans) <= .01*box["rig_range_mm"], "split_disagreement")
        out.update(model=box, reason="supported")
    except measure.NUMERIC as exc:
        out["reason"] = str(exc)[:96] or "not_measurable"
    return out
