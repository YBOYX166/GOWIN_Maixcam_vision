"""Two native disparity planes and partial image borders, diagnostic only.

Only the projected left search regions and the visible topology come from
the proposal. The two wall normals, six signed plane offsets and absolute
scale are measured afresh. The right image is a check, never a depth map.
"""
from dataclasses import dataclass

import cv2
import numpy as np

from . import borders, diagonal
from .borders import need
from ..wire import reliable
from ... import measure


# Vertex indices followed by the two bounding planes of the 3D line.
# Offsets are ordered near A, near B, bottom, far A, far B, top.
EDGES = ((1, 5, 0, 4), (2, 6, 1, 3), (3, 7, 0, 1),
         (1, 3, 0, 2), (2, 3, 1, 2), (5, 7, 0, 5), (6, 7, 1, 5),
         (4, 5, 4, 5), (4, 6, 3, 5))
FACES = ((1, 3, 7, 5), (2, 3, 7, 6))


def rays(uv, cam):
    xy = (uv - [cam["cx"], cam["cy"]]) / [cam["fx"], cam["fy"]]
    return np.column_stack((xy, np.ones(len(uv))))


@dataclass(frozen=True)
class Wall:
    uv: np.ndarray
    ray: np.ndarray
    d: np.ndarray
    cells: np.ndarray
    weight: np.ndarray
    plane: np.ndarray


def wall(frames, cam, quad, right=None):
    """Keep native pixel addresses. Equalize populated regions within each face."""
    lo, hi = np.ceil(quad.min(0)).astype(int), np.floor(quad.max(0)).astype(int)
    need((hi > lo).all(), "thin_wall")
    stride = max(2, int(np.ceil(np.sqrt(np.prod(hi-lo)/6000.))))
    y, x = np.mgrid[lo[1]:hi[1]:stride, lo[0]:hi[0]:stride].reshape(2, -1)
    uv = np.column_stack((x, y))
    uv = uv[diagonal.interior(uv, quad)]
    need(len(uv) >= 12, "thin_wall")
    x, y = uv.T
    q = np.stack([f["disp_q"][y, x] for f in frames])
    valid = reliable(q, np.stack([f["conf"][y, x] for f in frames]))
    count = valid.sum(0)
    codes = np.sort(np.where(valid, q, 65535), axis=0)
    d = codes[count//2, np.arange(len(count))] / 64. - cam["d_cx"]
    keep = (count > len(frames)//2) & (d > 0.)
    if right is not None:
        partner = uv - np.column_stack((d+cam["d_cx"], np.zeros(len(d))))
        keep &= diagonal.interior(partner, right)
    need(keep.sum() >= 12, "few_native_points")
    uv, d = uv[keep], d[keep]
    ray = rays(uv, cam)
    # A 2D chart is used for spatial coverage only. Regress on calibrated
    # rays, with no seed depths, prescribed slope or assumed hinge.
    chart = np.stack([quad[1]-quad[0], quad[3]-quad[0]])
    local = (uv-quad[0]) @ np.linalg.inv(chart)
    cells = np.clip(np.floor(local*5).astype(int), 0, 4) @ [1, 5]
    bins = np.bincount(cells)
    n = np.count_nonzero(bins)
    need(n >= 5 and np.min(np.ptp(local, axis=0)) >= .25, "poor_wall_coverage")
    w = 1./(n*bins[cells])
    scale = np.sqrt(w)
    for _ in range(10):
        plane, _, rank, _ = np.linalg.lstsq(ray*scale[:, None], d*scale, rcond=1.e-7)
        need(rank == 3, "singular_wall")
        error = abs(ray@plane-d)
        scale = np.sqrt(w / np.maximum(1., error/.2))
    need(np.median(error) <= .5, "incoherent_wall")
    return Wall(uv, ray, d, cells, w, plane)


def partial(image, segment):
    """Find a signed step on a subset of the edge. Never infer its endpoints."""
    delta = segment[1]-segment[0]
    length = np.linalg.norm(delta)
    if length < 12.:
        return None
    normal = delta[[1, 0]] * [-1., 1.] / length
    t = np.linspace(-.42, .42, min(41, int(length)))
    base = segment.mean(0) + t[:, None]*delta
    grid = np.arange(-8., 8.1, .5)
    uv = base[:, None] + grid[:, None]*normal
    if not ((uv >= 0.).all() and (uv < np.array(image.shape[::-1])-1).all()):
        return None
    values = cv2.remap(image, uv.astype("f"), None, cv2.INTER_LINEAR).astype(float)
    signal = values[:, 4:]-values[:, :-4]
    contrast = signal/np.maximum(22., abs(signal).max(1, keepdims=True))
    bias, slope = np.meshgrid(np.arange(-4.5, 4.6, .5), np.arange(-5., 5.1))
    offsets = bias.ravel()[:, None]+slope.ravel()[:, None]*t
    column = np.rint((offsets-grid[2])*2.).astype(int)
    votes = contrast[np.arange(len(t)), column].mean(1)
    best = abs(votes).argmax()
    distant = abs(bias.ravel()-bias.ravel()[best]) >= 3.
    if abs(votes[best]) < .24 or abs(votes[distant]).max() > .93*abs(votes[best]):
        return None
    # Retain just the measured subpixel samples. Extrapolating a short line
    # to its unobserved ends would make a small angular error look precise.
    mid = (grid[1:]+grid[:-1])*.5
    response = np.maximum(0., np.diff(values)*np.sign(votes[best]))
    response *= abs(mid-offsets[best, :, None]) < 2.25
    energy = response.sum(1)
    shift = response@mid/np.maximum(1., energy)
    good = (energy >= 10.) & (abs(shift-offsets[best]) < 1.)
    if good.sum() < max(6, .25*len(t)) or np.ptp(t[good])*length < max(7., .2*length):
        return None
    return base[good]+shift[good, None]*normal


def observed(frames, eye, uv, cap):
    image = np.zeros(frames[0].shape, np.uint16)
    for frame in frames:
        image += frame[eye]
    mean = ((image+len(frames)//2)//len(frames)).astype("u1")
    samples = {}
    for k, (a, b, _, _) in enumerate(EDGES[:9 if cap else 7]):
        points = partial(mean, uv[[a, b]])
        if points is not None:
            samples[k] = points
    return samples


def initialise(walls, edges, up, cam):
    """d = fx B (n . ray) / c for a plane n . X = c."""
    normals = np.stack([-diagonal.unit(p.plane) for p in walls])
    need(abs(normals[0]@normals[1]) < .75, "indistinct_walls")
    u, _, vt = np.linalg.svd(normals, full_matrices=False)
    a, b = u@vt
    v = np.cross(a, b)
    if (v[:2]-v[2]*up[0, :2]) @ (up[1, :2]-up[0, :2]) < 0.:
        v = -v
    axes = np.stack([a, b, v])
    fb = cam["fx"]*cam["baseline_mm"]
    near = [np.median(fb*(p.ray@axes[i])/p.d) for i, p in enumerate(walls)]
    need(max(near) < 0., "behind_wall")
    rows = []
    for k, ray in edges.items():
        i, j = EDGES[k][2:]
        row = np.zeros((len(ray), 6))
        row[:, i], row[:, j] = ray@axes[j%3], -(ray@axes[i%3])
        rows.append(row/np.sqrt(len(ray)))
    matrix = np.vstack(rows)
    other, _, rank, _ = np.linalg.lstsq(matrix[:, 2:], -matrix[:, :2]@near, rcond=1.e-7)
    need(rank == 4, "unobserved_extent")
    return axes, np.r_[near, other]


def system(axes, c, walls, edges, cam):
    """Jacobian for a common rotation and six independent plane offsets.

    A measured ray r lies on the intersection of planes i and j iff
    r . (c_i n_j - c_j n_i) = 0. Normalizing the line in image coordinates
    makes its residual a distance in pixels, even on short visible spans.
    """
    rows, residuals, weights = [], [], []
    fb = cam["fx"]*cam["baseline_mm"]
    for i, p in enumerate(walls):
        need(c[i] < 0., "behind_wall")
        d = (fb/c[i])*(p.ray@axes[i])
        jac = np.zeros((len(d), 9))
        jac[:, :3] = np.cross(axes[i], p.ray)*(fb/c[i])
        jac[:, 3+i] = -d/c[i]
        rows.append(jac)
        residuals.append(d-p.d)
        weights.append(6.*p.weight/.25**2/np.maximum(1., abs(d-p.d)/.3))
    inv = np.array([1./cam["fx"]**2, 1./cam["fy"]**2, 0.])
    for k, ray in edges.items():
        i, j = EDGES[k][2:]
        ni, nj = axes[i%3], axes[j%3]
        line = c[i]*nj-c[j]*ni
        length = np.sqrt((line*inv)@line)
        need(length > 1.e-8, "collapsed_line")
        err = ray@line/length
        grad = (ray-err[:, None]*(line*inv/length))/length
        jac = np.zeros((len(ray), 9))
        jac[:, :3] = np.cross(line, grad)
        jac[:, 3+i], jac[:, 3+j] = grad@nj, -(grad@ni)
        rows.append(jac)
        residuals.append(err)
        weights.append(2./len(ray)/.65**2/np.maximum(1., abs(err)/.8))
    return np.vstack(rows), np.concatenate(residuals), np.concatenate(weights)


def solve(walls, edges, up, cam):
    axes, c = initialise(walls, edges, up, cam)
    for _ in range(30):
        jac, residual, weight = system(axes, c, walls, edges, cam)
        w = np.sqrt(weight)
        matrix = jac*w[:, None]
        size = np.linalg.norm(matrix, axis=0)
        need(size.min() > 1.e-8, "weak_geometry")
        step, _, rank, sv = np.linalg.lstsq(matrix/size, -w*residual, rcond=1.e-7)
        need(rank == 9 and sv[0] < 2.e3*sv[-1], "weak_geometry")
        step /= size
        need(np.linalg.norm(step[:3]) < .75, "unstable_rotation")
        axes = axes@cv2.Rodrigues(step[:3])[0].T
        c += step[3:]
        if np.max(abs(jac@step)) < 1.e-4:
            break
    else:
        raise ValueError("nonconvergent_flanks")
    lengths = (c[:3]-c[3:])*[1., 1., -1.]
    need(lengths.min() > 0., "inverted_extent")
    pose = borders.Pose(((c[:3]+c[3:])*.5)@axes, axes, lengths)
    return pose, c


def audit_edges(samples, uv):
    errors = []
    normals = []
    for k, points in samples.items():
        a, b = uv[list(EDGES[k][:2])]
        delta = b-a
        t = ((points-a)@delta/(delta@delta)).clip(0., 1.)
        errors.append(float(np.median(np.linalg.norm(points-a-t[:, None]*delta, axis=1))))
        normals.append(diagonal.unit(delta)[[1, 0]]*[-1., 1.])
    need(len(errors) >= 4 and np.linalg.svd(normals, compute_uv=False)[1] > .6
         and np.count_nonzero(abs(np.asarray(normals)[:, 0]) > .6) >= 2, "weak_edge_support")
    return max(errors), float(np.median(errors))


def attempt(frames, cam, initial, cap, trace):
    samples = observed(frames, "left", initial, cap)
    trace["left_support"] = {str(k): len(v) for k, v in samples.items()}
    need(len(samples) >= 4, "weak_edge_support")
    need(all(any(i in EDGES[k][2:] for k in samples) for i in range(2, 6)),
         "unobserved_extent")
    uv, right = initial, None
    edges = {k: rays(v, cam) for k, v in samples.items()}
    for pass_id in range(2):
        walls = [wall(frames, cam, uv[list(face)], None if right is None else right[list(face)])
                 for face in FACES]
        pose, c = solve(walls, edges, rays(uv[[3, 7]], cam), cam)
        need(pose.visible(cam) == cap, "visibility_change")
        uv, right = borders.projection(pose.xyz(), cam)
        need(np.linalg.norm(uv-initial, axis=1).max() <= 9., "left_basin_lost")
        if pass_id == 0:
            # Re-sample inside the measured polygons. The second fit receives
            # neither initial scale nor offsets from the first fit.
            need((uv >= 1.).all() and (uv < np.array(frames[0].shape[::-1])-1).all(),
                 "off_image")
    trace["patches"] = []
    for axis, p in enumerate(walls):
        face = list(FACES[axis])
        partner = p.uv - np.column_stack((p.d+cam["d_cx"], np.zeros(len(p.d))))
        keep = diagonal.interior(p.uv, uv[face]) & diagonal.interior(partner, right[face])
        need(keep.sum() >= 12 and keep.mean() >= .65, "thin_stereo_wall")
        d = cam["fx"]*cam["baseline_mm"]*(p.ray@pose.axes[axis])/c[axis]
        err = d-p.d
        cells = [np.median(err[keep & (p.cells == k)]) for k in np.unique(p.cells[keep])]
        mae = float(np.median(abs(np.asarray(cells))))
        trace["patches"].append(dict(count=int(keep.sum()), cells=len(cells), median_abs_px=mae))
        need(len(cells) >= 4 and mae <= .5 and abs(np.median(cells)) <= .35,
             "native_disagreement")
    worst, median = audit_edges(samples, uv)
    trace["left_error_px"] = worst
    need(worst < 2.5 and median < 1., "left_edge_disagreement")
    held = observed(frames, "right", right, cap)
    trace["right_support"] = {str(k): len(v) for k, v in held.items()}
    worst, median = audit_edges(held, right)
    trace["right_error_px"] = worst
    need(worst < 3. and median < 1.5, "right_edge_disagreement")
    # Convert from A,B,H to the H,A,B convention of measure.geometry.
    return measure.geometry(pose.lengths, pose.xyz()[[0, 4, 1, 5, 2, 6, 3, 7]], cam)


def analyze(frames, cam, seed):
    """Caller checks stationarity and exposure IDs, as in diagonal.analyze."""
    trace = {}
    out = dict(model=None, reason="no_seed", diagnostic_only=True, metric_authorized=False,
               trace=trace)
    if seed is None:
        return out
    try:
        shape = (cam.get("height", 480), cam.get("width", 640))
        need(len(frames) == 8 and all(isinstance(f, np.ndarray) and f.shape == shape and
             f.dtype.names is not None and set(measure.PLANES) <= set(f.dtype.names) and
             f["left"].dtype == f["right"].dtype == f["conf"].dtype == np.uint8 and
             f["disp_q"].dtype == np.uint16 for f in frames), "unexpected_sampling")
        need(all(not np.shares_memory(f, other) for i, f in enumerate(frames)
                 for other in frames[:i]), "duplicate_images")
        need(np.isfinite([cam[k] for k in measure.PARAMS]).all() and
             min(cam["fx"], cam["fy"], cam["baseline_mm"]) > 0., "invalid_camera")
        seed_pose = borders.Pose.read(seed, cam)
        cap = seed_pose.visible(cam)
        initial = np.round(borders.projection(seed_pose.xyz(), cam)[0], 7)
        need((initial >= 1.).all() and (initial < np.array(shape[::-1])-1).all(), "off_image")
        box = attempt(frames, cam, initial, cap, trace)
        trace["replicate_span_mm"] = trace["dimension_span"] = 0.
        for part in (frames[:4], frames[4:]):
            half = attempt(part, cam, initial, cap, {})
            dist = np.linalg.norm(np.asarray(box["xyz"])-half["xyz"])
            span = np.max(abs(np.asarray(half["dims"])/box["dims"]-1.))
            trace["replicate_span_mm"] = max(trace["replicate_span_mm"], float(dist))
            trace["dimension_span"] = max(trace["dimension_span"], float(span))
            need(dist <= .01*box["rig_range_mm"] and span <= .03, "split_disagreement")
        out.update(model=box, reason="supported")
    except measure.NUMERIC as exc:
        out["reason"] = str(exc)[:96] or "not_measurable"
    except (TypeError, KeyError, AttributeError, OverflowError, IndexError, ZeroDivisionError):
        out["reason"] = "invalid_input"
    return out
