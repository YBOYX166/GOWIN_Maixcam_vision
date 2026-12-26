"""Offline top-visible cuboid hypothesis from an optical support cone.

Only two coarse, 32-pixel aligned rectangles nominate the search. There is
no existing cuboid, plane, camera tilt, dimensions, range, class, material,
or exposure metadata in solve(). No media or device I/O. The surrounding
driver owns transport and calibration identity. A result is a geometric
diagnostic under the rectangularity assumption, never a production release.

A pinhole view showing a lid and one or two walls has six exterior edges.
Each world direction occurs exactly twice on that cycle, even if the fold
between the visible faces has no contrast. Two independent cycles vote for
one orthogonal triad through the finite or infinite vanishing families.
A dual-eye line/vertex incidence solve gives an optical, scale-free box.
An interior partition of a wall supplies metric scale via native Q6, while
held-out tiles, the lid, a second half-burst and exterior checks may veto.
A shared calibration bias remains unobservable without an external target.
"""
from collections import Counter
from dataclasses import dataclass
from zlib import crc32

import cv2
import numpy as np

from geometry_v11 import burst, measure, panels
from geometry_v11.joint import lines
from geometry_v11.panels import need
from geometry_v11.quality import solid_evidence, visibility
from udp_contest_v9 import DTYPE
from ridgefit_graph import contained, cross, detect, refine


# A cyclic relabeling is immaterial for three faces. For two faces, either
# end of the span shared by both faces can be the first point on the cycle.
FAMILIES = (np.array([0, 1, 2, 0, 1, 2]),) + tuple(
    np.roll([0, 1, 2, 0, 2, 1], i) for i in range(3))
PAIR = np.column_stack((np.arange(6), np.roll(np.arange(6), -1)))


def coarse(proposal):
    """Quantize a search area, discarding the old shape and correspondences."""
    rects = []
    for name in ("left", "right"):
        uv = np.asarray(proposal[name], float)
        need(uv.shape == (8, 2) and np.isfinite(uv).all(), "invalid_region")
        lo = np.maximum(0, 32*np.floor((uv.min(0)-16.)/32.))
        hi = np.minimum([640, 480], 32*np.ceil((uv.max(0)+16.)/32.))
        rects.append(tuple(map(int, np.r_[lo, hi-lo])))
    return rects


@dataclass(frozen=True)
class Hull:
    vertices: np.ndarray      # 6 x 2, successive intersections
    planes: np.ndarray        # 6 x 3, outward unit image normal and offset


def _bridge(edges, image, center):
    """Join interrupted supports, only on actual coherent image gradients.

    High-frequency print can fragment the lid boundary at a fold or shadow.
    A chord between optical endpoints is a nomination, never a measurement.
    Re-scan its length in the original image. Do the same for two apparently
    collinear fragments before permitting them to vote as a long support.
    """
    if len(edges) < 4:
        return edges
    gradient = np.stack([cv2.Sobel(image, cv2.CV_32F, i, 1-i, scale=.125)
                         for i in (1, 0)], -1)
    tips = np.stack([e.ends for e in edges[:24]]).reshape(-1, 2)
    i, j = np.triu_indices(len(tips), 1)
    a, b = tips[i], tips[j]
    length = np.linalg.norm(b-a, axis=1)
    distance = abs(cross(a-center, b-center))/np.maximum(1., length)
    keep = (length >= 10.) & (distance >= .2*np.linalg.norm(tips-center, axis=1).max())
    chords = np.stack([a[keep], b[keep]], axis=1)
    out = list(edges)

    def add(pair):
        stroke = refine(pair, gradient)
        if stroke is not None and not contained(stroke, out):
            out.append(stroke)
            need(len(out) <= 384, "ambiguous_strokes")

    # Require oriented gradients along the putative chord before the full
    # robust scan. Never spend a depth observation to complete a line.
    if len(chords):
        unit = (b[keep]-a[keep])[:, ::-1]*[-1., 1.]/length[keep, None]
        probes = a[keep, None]+(b[keep]-a[keep])[:, None]*np.linspace(.10, .90, 23)[:, None]
        strength = []
        for step in (-1., 0., 1.):
            field = cv2.remap(gradient, (probes+step*unit[:, None]).astype("f"), None, cv2.INTER_LINEAR)
            strength.append(np.abs(np.sum(field*unit[:, None], axis=2)))
        selected = (np.maximum.reduce(strength) >= 3.).sum(1) >= 8
        for pair in chords[selected]:
            add(pair*.92+pair[::-1]*.08)
    ends = np.stack([e.ends for e in out])
    plane = np.stack([e.line for e in out])
    gap = abs(plane[:, :2]@ends.reshape(-1, 2).T+plane[:, 2:]).reshape(len(out), len(out), 2).max(2)
    similar = (np.minimum(gap, gap.T) < 1.4) & (abs(plane[:, :2]@plane[:, :2].T) > .99)
    for i, j in zip(*np.nonzero(np.triu(similar, 1)), strict=True):
        points = ends[[i, j]].reshape(-1, 2)
        span = np.linalg.norm(points[:, None]-points, axis=2)
        indices = np.unravel_index(np.argmax(span), span.shape)
        # Skip a duplicate stripe unless it adds real gradient coverage.
        if span[indices]-max(out[i].length, out[j].length) > 3.:
            add(points[list(indices)])
    final = []
    for e in sorted(out, key=lambda stroke: -stroke.length):
        if not contained(e, final):
            final.append(e)
    return final


def _hulls(image, roi):
    """Find a closed circuit of optical supports surrounding the ROI centre.

    The intersection can occur in the unmeasured part of a short stroke,
    but each support needs its own finite coherent gradient and coverage.
    A missing side cannot be fitted from five straight lines.
    """
    x, y, w, h = roi
    center = np.array([x+.5*w, y+.5*h])
    edges = _bridge(detect(image, roi), image, center)
    if len(edges) < 6:
        return []
    need(len(edges) <= 256, "ambiguous_strokes")
    plane = np.stack([e.line for e in edges])
    dist = plane[:, :2]@center+plane[:, 2]
    plane[dist > 0.] *= -1.
    phase = np.arctan2(plane[:, 1], plane[:, 0])
    order = np.argsort(phase)
    mid = np.stack([e.ends.mean(0) for e in edges])[order]
    span = np.asarray([e.length for e in edges])[order]
    plane = plane[order]
    n = plane[:, :2]
    t = n[:, ::-1]*[-1., 1.]
    # Signed tangent distances from two adjacent strokes to their corner.
    turn = n[:, None, 0]*n[None, :, 1]-n[:, None, 1]*n[None, :, 0]
    valid = turn > .085
    safe = np.where(valid, turn, 1.)
    end = -(mid@n.T+plane[:, 2])/safe
    start = -(mid@n.T+plane[:, 2]).T/safe
    points = mid[:, None] + t[:, None]*end[:, :, None]
    valid &= ((end > .13*span[:, None]) & (end < 1.03*span[:, None]+6.) &
              (start > .13*span[None]) & (start < 1.03*span[None]+6.) &
              (points >= [x+2, y+2]).all(2) & (points < [x+w-2, y+h-2]).all(2))
    # Outward normals are sorted. The only wrap is the closing side.
    arc = [np.flatnonzero(row) for row in np.triu(valid, 1)]
    paths = []
    visits = 0

    def visit(path):
        nonlocal visits
        visits += 1
        need(visits <= 25000, "ambiguous_outline")
        i = path[-1]
        if len(path) < 6:
            for j in arc[i]:
                visit(path+[j])
            return
        if not valid[i, path[0]]:
            return
        k = np.asarray(path)
        p = points[np.roll(k, 1), k]
        length = np.linalg.norm(np.roll(p, -1, axis=0)-p, axis=1)
        if (length < 8.).any() or (length > 2.1*span[k]).any():
            return
        if cv2.contourArea(p.astype("f")) < .10*w*h:
            return
        # Tangent half-spaces must contain the entire putative hexagon.
        if (p@n[k].T+plane[k, 2]).max() > 1.e-5:
            return
        paths.append(Hull(p, plane[k]))
        need(len(paths) <= 64, "ambiguous_outline")

    for i in range(len(plane)-5):
        visit([i])
    return paths


def _pair(left, right, cam):
    # Group by left circuit. A cyclic shift is the only permissible
    # correspondence between two identically wound convex outlines.
    rot = (np.arange(6)[None]-np.arange(6)[:, None]) % 6
    cycles = np.stack([b.vertices for b in right])[:, rot]
    count = 0
    for a in left:
        dx, dy = np.moveaxis(a.vertices-cycles, -1, 0)
        valid = (abs(dy) <= 4.) & (dx > max(cam["d_cx"], 0.)) & (dx < 96.)
        for i, j in zip(*np.nonzero(valid.all(2)), strict=True):
            count += 1
            need(count <= 48, "ambiguous_correspondence")
            yield np.stack([a.vertices, cycles[i, j]]), np.stack([a.planes, right[i].planes[rot[j]]])


def _pencils(plane, cam):
    """K^T l back-projects the measured line to an observer plane."""
    f = np.array([cam["fx"], cam["fy"]])
    center = np.array([[cam["cx"], cam["cy"]], [cam["cx"]-cam["d_cx"], cam["cy"]]])
    eq = plane.copy()
    eq[:, :, 2] += np.sum(plane[:, :, :2]*center[:, None], axis=2)
    eq[:, :, :2] *= f
    return eq


def _vanish(eq, family, chord):
    """Weighted orthogonal Procrustes on three calibrated line pencils.

    A poorly conditioned intersection contributes less. No division by
    the last homogeneous coordinate, so frontoparallel spans are allowed.
    """
    directions = []
    strength = []
    for k in range(3):
        idx = family == k
        matrix = eq[:, idx].reshape(-1, 3)
        matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)
        weight = chord[:, idx].ravel()
        _, s, vt = np.linalg.svd(weight[:, None]*matrix, full_matrices=False)
        directions.append(vt[-1])
        strength.append(s[1])
    u, s, vt = np.linalg.svd(np.array(directions)*np.asarray(strength)[:, None])
    need(s[1] > .03*s[0] and s[0] > 0., "unresolved_pencils")
    return u@vt


@dataclass(frozen=True)
class Shape:
    center: np.ndarray      # coordinates in units of centre Z
    axes: np.ndarray        # one unit row per family
    size: np.ndarray
    beta: float             # B / centre_Z, initially *optical*

    def shift(self, dx):
        rotation = cv2.Rodrigues(dx[2:5])[0]
        return Shape(self.center+np.r_[dx[:2], 0.], self.axes@rotation.T,
                     self.size+dx[5:8], self.beta+dx[8])

    def metric(self, cam):
        up = int(np.argmax(abs(self.axes[:, 1])))
        order = [up]+[i for i in range(3) if i != up]
        axes = self.axes[order]
        need(abs(axes[0, 1]) > .72, "ambiguous_up")
        if axes[0, 1] > 0.:
            axes[0] *= -1.
        xyz = self.center+((lines.COEFFICIENTS-.5)*self.size[order])@axes
        return xyz*(cam["baseline_mm"]/self.beta)


def _start(eq, bits, axes):
    # The centre's unit Z fixes one projective gauge. The remaining six
    # unknowns (C_x,C_y,three spans,baseline) enter the system linearly.
    coeff = np.empty((2, 6, 2, 6))
    coeff[:, :, :, :2] = eq[:, :, None, :2]
    coeff[:, :, :, 2:5] = (eq@axes.T)[:, :, None]*bits[PAIR]
    coeff[:, :, :, 5] = -np.arange(2)[:, None, None]*eq[:, :, None, 0]
    rhs = np.broadcast_to(-eq[:, :, None, 2], (2, 6, 2))
    x, _, rank, _ = np.linalg.lstsq(coeff.reshape(-1, 6), rhs.ravel(), rcond=None)
    need(rank == 6 and x[5] > 0. and min(abs(x[2:5])) > 0., "degenerate_support")
    return Shape(np.r_[x[:2], 1.], axes*np.sign(x[2:5])[:, None], abs(x[2:5]), x[5])


def _system(pose, bits, eq):
    """Endpoint-to-measured-line residual in pixels and its 9-DOF derivative."""
    arm = (bits*pose.size)@pose.axes
    observers = np.array([[0., 0., 0.], [pose.beta, 0., 0.]])
    xyz = (pose.center+arm)[PAIR][None]-observers[:, None, None]
    z = xyz[..., 2]
    need(z.min() > 0. and pose.size.min() > 0. and pose.beta > 0., "behind_camera")
    r = np.sum(eq[:, :, None]*xyz, axis=-1)/z
    grad = (eq[:, :, None]-r[..., None]*[0., 0., 1.])/z[..., None]
    J = np.empty((*r.shape, 9))
    J[..., :2] = grad[..., :2]
    J[..., 2:5] = np.cross(arm[PAIR], grad)
    J[..., 5:8] = (grad@pose.axes.T)*bits[PAIR]
    J[..., 8] = -np.arange(2)[:, None, None]*grad[..., 0]
    return r.ravel(), J.reshape(-1, 9)


def _iterate(pose, bits, eq, *, fixed=False):
    step = 8 if fixed else 9
    for _ in range(10):
        r, J = _system(pose, bits, eq)
        dx, _, rank, s = np.linalg.lstsq(J[:, :step], -r, rcond=None)
        need(rank == step and s[0] < 2.e4*s[-1], "weak_geometry")
        pose = pose.shift(np.r_[dx, 0.] if fixed else dx)
        if np.linalg.norm(dx) < 1.e-9:
            break
    need(np.linalg.norm(dx) < 1.e-6, "unstable_fit")
    r, J = _system(pose, bits, eq)
    need(np.max(abs(r)) < 1.6 and np.mean(r*r) < .65**2, "bad_reprojection")
    return pose, J, float(np.sqrt(np.mean(r*r)))


def _optical(uv, eq, family, cam):
    # Flip the corresponding box-coordinate bit as the cycle advances.
    # The first vertex is arbitrary. Each bit returns to its original
    # value at the end, yielding a closed six-edge walk through the cube.
    moves = np.arange(3)[None, :] == family[:, None]
    bits = np.vstack([np.zeros(3), np.cumsum(moves[:-1], axis=0) % 2])-.5
    chord = np.linalg.norm(np.roll(uv, -1, axis=1)-uv, axis=2)
    pose = _start(eq, bits, _vanish(eq, family, chord))
    pose, _, rms = _iterate(pose, bits, eq)
    v = pose.metric(cam)
    faces = lines.facing(v, cam)
    need(faces[1, 0] and faces[0, 1:].sum()+faces[1, 1:].sum() >= 1, "no_lid_or_wall")
    hull = pose.center+(bits*pose.size)@pose.axes
    proj = lines.projection(hull*(cam["baseline_mm"]/pose.beta), cam)
    need(np.max(np.linalg.norm(proj-uv, axis=2)) < 4., "unresolved_corners")
    # A projected *interior* edge cannot certify an exterior support.
    _enclosed(v, family, proj, cam)
    return pose, bits, rms


def _enclosed(v, family, proj, cam):
    expected = 3 if np.array_equal(family, FAMILIES[0]) else 2
    n = lines.facing(v, cam)
    need(n.sum() == expected and n[1, 0], "wrong_topology")
    all_uv = lines.projection(v, cam)
    for i, p in enumerate(proj):
        ids = cv2.convexHull(all_uv[i].astype("f"), returnPoints=False).ravel()
        distance = np.linalg.norm(p[:, None]-all_uv[i, ids], axis=2)
        need(len(ids) == 6 and distance.min(0).max() < .01 and distance.min(1).max() < .01,
             "not_the_outline")


@dataclass(frozen=True)
class Cells:
    normal: np.ndarray
    rays: np.ndarray
    q: np.ndarray
    train: np.ndarray


def _cells(ev, cam, v, k, part):
    """One representative existing sample per supported 11x11 cell.

    No synthetic disparity and no correction toward the candidate. Selection
    is by distance to cell centre, never the candidate's depth error.
    Both rays must hit the same eroded face, with actual last-frame support.
    """
    face = lines.facing(v, cam)
    bit = lines.BITS[k]
    a, b = lines.BITS[lines.BITS != bit]
    start = int(bit) if face[1, k] else 0
    uv = lines.projection(v[start+np.array([0, a, a+b, b])], cam)
    masks = np.zeros((2, 480, 640), "u1")
    for image, poly in zip(masks, uv, strict=True):
        cv2.fillConvexPoly(image, np.rint(poly*32).astype("i"), 1, shift=5)
        cv2.erode(image, np.ones((11, 11), "u1"), dst=image, borderValue=0)
    q = ev.med[part]
    last = ev.items[part]
    valid = ((masks[0] > 0) & ev.pairs[part] & (q > 0) & (q < 6144) &
             ((last["conf"] & 0xd2) == 0xc2) & (last["disp_q"] > 0) &
             (last["disp_q"] < 6144) & (cv2.absdiff(last["disp_q"].copy(), q) <= 16))
    y, x = np.nonzero(valid)
    raw = q[y, x].astype(float)/64.
    col = x-raw
    keep = (col >= 0.) & (col < 639.) & (raw > cam["d_cx"])
    col = col.clip(0., 639.)
    keep &= (masks[1, y, np.floor(col).astype(int)] & masks[1, y, np.ceil(col).astype(int)]) > 0
    x, y, raw = x[keep], y[keep], raw[keep]
    label = x//11+64*(y//11)
    order = np.lexsort(((x % 11-5)**2+(y % 11-5)**2, label))
    _, ids, counts = np.unique(label[order], return_index=True, return_counts=True)
    idx = order[ids[counts >= 4]]
    rays = panels.rays(np.column_stack([x[idx], y[idx]]), cam)
    train = ((x[idx]//11 + y[idx]//11) % 2) == 0
    axis = lines.basis(v)[0][k]
    return Cells(axis/(axis@v[start]), rays, raw[idx]-cam["d_cx"], train)


def _sensitivity(J, pose, cam):
    """First-order resolution probes for an otherwise valid rigid solution.

    Shift a single supporting line by 0.30 px in both eyes, or the native
    disparity anchor by 0.08 px. Not a joint error bound, not calibration.
    """
    inverse = np.linalg.pinv(J[:, :8])[5:8]/pose.size[:, None]
    shifts = np.tile(np.repeat(np.eye(6), 2, axis=0), (2, 1))
    edge = np.max(abs(.30*inverse@shifts), axis=1)
    delta = .08/cam["fx"]
    scale = abs((inverse@J[:, 8])*delta+delta/pose.beta)
    return np.maximum(edge, scale)


def _metric(ev, cam, pose, bits, eq):
    optical = pose.metric(cam)
    visible = np.flatnonzero(lines.facing(optical, cam).any(0))
    obs = {i: _cells(ev, cam, optical, i, 1) for i in visible if i != 0}
    wall = max(obs.values(), key=lambda cell: int(np.sum(cell.train)))
    use = wall.train
    need(use.sum() >= 6, "no_scale_tiles")
    fb = cam["fx"]*cam["baseline_mm"]
    predicted = fb*(wall.rays[use]@wall.normal)
    need(predicted.min() > 0., "invalid_anchor")
    beta = pose.beta*float(np.median(wall.q[use]/predicted))
    gap = abs(beta-pose.beta)*cam["fx"]
    need(gap < .8, "stereo_scale_conflict")
    anchored = Shape(pose.center, pose.axes, pose.size, beta)
    anchored, J, rms = _iterate(anchored, bits, eq, fixed=True)
    stress = float(np.max(_sensitivity(J, anchored, cam)))
    need(stress < .03, "insufficient_metric_resolution")
    return anchored, dict(optical_gap_px=gap, anchored_rms_px=rms, stress_fraction=stress,
                          anchor_tiles=int(use.sum()))


def _native(ev, cam, v, part):
    """Reserve other wall cells, all lid cells and the second half-burst.

    A printed hexagon on a plane must also lose the held-out flat challenge.
    The null plane is estimated freely, without any optical pose in the fit.
    """
    fb = cam["fx"]*cam["baseline_mm"]
    visible = np.flatnonzero(lines.facing(v, cam).any(0))
    errors, train, test = [], [], []
    for k in visible:
        c = _cells(ev, cam, v, k, part)
        fit = c.train
        need(min(fit.sum(), (~fit).sum()) >= 3, "unresolved_lid" if k == 0 else "unresolved_wall")
        delta = abs(c.q-fb*(c.rays@c.normal))
        for mask in (fit, ~fit):
            need(np.median(delta[mask]) < .28 and np.mean(delta[mask] < .45) >= .65,
                 "native_lid_conflict" if k == 0 else "native_wall_conflict")
        train.append(np.column_stack((c.rays[fit], c.q[fit])))
        test.append((c.rays[~fit], c.q[~fit]))
        errors.append(float(np.median(delta[~fit])))
    # Give the flat alternative the same weight per face and cap outlier
    # influence. A handful of wild samples cannot decide the null comparison.
    A = np.concatenate(train)
    balance = np.hstack([np.full(len(t), 1./np.sqrt(len(t))) for t in train])
    w = balance
    for _ in range(5):
        flat, _, rank, _ = np.linalg.lstsq(A[:, :3]*w[:, None], A[:, 3]*w, rcond=None)
        w = balance/np.sqrt(np.hypot(1., (A[:, :3]@flat-A[:, 3])/.15))
    null = np.mean([np.median(abs(r@flat-q)) for r, q in test])
    gain = float(null-np.mean(errors))
    need(rank == 3 and gain > .08, "flat_alternative")
    return dict(held_tiles=[len(r) for r, _ in test], held_abs_px=errors, flat_gain_px=gain)


def _held(images, cam, pose, bits):
    """Re-measure each projected support independently in the last 4 frames."""
    xyz = (pose.center+(bits*pose.size)@pose.axes)*(cam["baseline_mm"]/pose.beta)
    uv = lines.projection(xyz, cam)
    residuals = []
    for p, image in zip(uv, images, strict=True):
        gradient = np.stack([cv2.Sobel(image, cv2.CV_32F, i, 1-i, scale=.125)
                             for i in (1, 0)], -1)
        for a, b in p[PAIR]:
            found = refine(np.array([a, b]), gradient)
            need(found is not None, "missing_held_outline")
            residuals.extend(found.residual(np.array([a, b])))
    rms = float(np.sqrt(np.mean(np.square(residuals))))
    need(np.max(np.abs(residuals)) < 1.65 and rms < .68, "unstable_outline")
    return rms


def _review(ev, cam, frames, pose, bits, family, held, audit):
    v = pose.metric(cam)
    xyz = (pose.center+(bits*pose.size)@pose.axes)*(cam["baseline_mm"]/pose.beta)
    _enclosed(v, family, lines.projection(xyz, cam), cam)
    side = lines.basis(v)[1]
    uv = lines.projection(v, cam)
    need(np.min(uv) > 5. and (uv < [635., 475.]).all(), "truncated_box")
    model = measure.geometry(side[[1, 2, 0]], v, cam)
    audit["held_rms_px"] = _held(held, cam, pose, bits)
    audit["half"] = [_native(ev, cam, v, part) for part in (1, 2)]
    visibility.check(frames, cam, model)
    bands = solid_evidence.outside(model, cam, ev.observed)
    need(not any(b["continues"] for b in bands), "continued_outline")
    return dict(model, method="vanishing_research", diagnostic_only=True,
                floor_observed=False, scale_source="native_wall_q6")


def _images(frames):
    return tuple(np.rint(np.mean([f[key] for f in frames], axis=0)).astype("u1")
                 for key in ("left", "right"))


def solve(ev, cam, frames, *, rects, trace=None):
    """Only for an immutable stationary burst and coarse two-eye regions.

    Returns a diagnostic measure.geometry dict, or raises ValueError to
    abstain. A failed trace never contains a usable candidate or dimensions.
    """
    trace = {} if trace is None else trace
    need(not trace, "nonempty_trace")
    need(len(frames) == 8 and all(f.dtype == DTYPE and not f.flags.writeable and
         f.flags.c_contiguous and f.shape == (480, 640) for f in frames), "read_only_burst")
    need(len(ev.items) == 3 and all(f.ctypes.data == t.ctypes.data for f, t in
         zip(ev.items, (frames[7], frames[3], frames[7]), strict=True)), "unrelated_evidence")
    need(set(cam) == set(measure.PARAMS) and np.isfinite(list(cam.values())).all() and
         min(cam["fx"], cam["fy"], cam["baseline_mm"]) > 0., "invalid_camera")
    need(np.shape(rects) == (2, 4), "invalid_regions")
    for x, y, w, h in rects:
        need(all(isinstance(i, (int, np.integer)) and i % 32 == 0 for i in (x, y, w, h)) and
             0 <= x < x+w <= 640 and 0 <= y < y+h <= 480, "invalid_region")
    for name in ("raw_left", "raw_right"):
        need(len({crc32(f[name].tobytes()) for f in frames}) == 8, "replayed_eye")
    trace["motion"] = float(burst.check([(f["raw_left"].copy(), f["raw_right"].copy()) for f in frames]))
    need(trace["motion"] <= 1., "moved_surface")
    early, late = _images(frames[:4]), _images(frames[4:])
    rings = [_hulls(image, roi) for image, roi in zip(early, rects, strict=True)]
    trace["cycles"] = [len(r) for r in rings]
    need(all(rings), "missing_hexagon")
    rejects = Counter()
    accepted = []
    pairs = optical = 0
    for uv, support in _pair(*rings, cam):
        pairs += 1
        eq = _pencils(support, cam)
        for family in FAMILIES:
            try:
                pose, bits, rms = _optical(uv, eq, family, cam)
                optical += 1
                pose, audit = _metric(ev, cam, pose, bits, eq)
                audit.update(topology=family.tolist(), optical_rms_px=rms)
                model = _review(ev, cam, frames, pose, bits, family, late, audit)
                accepted.append((audit["anchored_rms_px"], model, audit))
            except panels.Rejected as exc:
                rejects[str(exc)] += 1
    trace.update(stereo_pairs=pairs, optical=optical, rejected=dict(rejects), retained=len(accepted))
    need(accepted, "no_supported_outline")
    accepted.sort(key=lambda r: r[0])
    _, best, audit = accepted[0]
    for _, other, _ in accepted[1:]:
        p, q = np.asarray(best["left"]), np.asarray(other["left"])
        error = np.linalg.norm(p[:, None]-q, axis=2)
        need(error.min(0).max() < 2. and error.min(1).max() < 2. and
             np.max(np.abs(np.log(np.asarray(best["dims"])/other["dims"]))) < .02,
             "ambiguous_solid")
    trace["fit"] = audit
    return best
