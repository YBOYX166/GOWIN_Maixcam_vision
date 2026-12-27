"""Joint rigid bundle for independently observed poses of the same printed box.

The common unknowns are the three side lengths in millimetres. Each pose has
a separate translation and rotation. All residuals are remeasured stereo
edges, native interior Q6 rays or a measured support plane. Neither a previous
reported size nor its uncertainty occurs as an observation or prior.
"""
from dataclasses import dataclass

import cv2
import numpy as np

from .. import measure
from ..joint import bundle, lines
from ..optics import projective as pg
from ..panels import need
from ..quality import silhouette
from ..v19 import refine
from .partial_match import Private

# Origin is the midpoint of the printed face's lower edge. The front face is
# exactly independent of hidden depth even if its initial guess is changed.
COEFF = lines.COEFFICIENTS - np.array([0., .5, 0.])


@dataclass(frozen=True, repr=False)
class Example(Private):
    chart: object
    origin: np.ndarray
    axes: np.ndarray
    init: np.ndarray
    edges: tuple
    native: object
    halves: tuple
    query: bool
    measured_rim: bool = False


def _optics(eyes, points, cam, query):
    groups = []
    for method, args in ((lines.extract, (5.5 if query else 4.,)),
                         (silhouette.paired, (4.,)), (refine._ridges, ())):
        try:
            group = method(eyes, points, cam, *args)
        except measure.NUMERIC:
            continue
        keep = ((group.edges < 4).all(axis=1) if query else np.ones(len(group.edges), bool))
        if keep.any():
            groups.append(lines.Lines(group.edges[keep], group.target[:, keep], group.spread[keep],
                                      group.strength, group.outer, group.paired))
    need(groups, "missing_stereo_edges")
    all_ids = np.vstack([g.edges for g in groups])
    observed = set(map(tuple, np.unique(all_ids, axis=0)))
    if query:
        need(len(observed) >= 3, "partial_unbounded_face")
    else:
        # A visible side and a measured far edge, not a box prior, are
        # required to give metric leverage on the unobserved third span.
        need(len(observed) >= 4 and any(a >= 4 and b >= 4 for a, b in observed),
             "no_auxiliary_back_edge")
    return tuple(groups)


def _samples(cam, points, q, valid, query):
    data = bundle.quantized_observations(cam, points, q, valid)
    need(data.counts[2] >= 6, "unmeasured_front")
    if query:
        # No current-frame proxy for the far boundary. Remove every ray
        # except the printed face, including any coincidental background.
        use = data.ray[:, 3] == 2
        return bundle.Interior(data.index, data.ray[use], data.code[use], data.inverse_sigma[use],
                               (0, 0, data.counts[2]))
    need(data.counts[1] >= 6, "no_auxiliary_wall")
    return data


def observe(chart, ev, points, *, query):
    axes, span = lines.basis(points)
    need(np.linalg.det(axes) > .99 and axes[0] @ chart.n > .997, "non_upright")
    cam = chart.cam
    measure.geometry(span[[1, 2, 0]], points, cam)
    need(lines.facing(points, cam)[0, 2], "wrong_face")
    depth = _samples(cam, points, *ev.observed, query)
    halves = tuple(_samples(cam, points, ev.med[i], ev.pairs[i], query) for i in (1, 2))
    groups = _optics(ev.eyes, points, cam, query)
    return Example(chart, points[[0, 2]].mean(0), axes, span, groups, depth, halves, query)


def _linearize(view, origin, axes, side):
    """Derivatives in mm and radians. Shape is shared, poses are local."""
    offsets = (COEFF * side) @ axes
    pts = origin + offsets
    need(pts[:, 2].min() > 60., "behind_camera")
    g = np.empty((8, 3, 9))
    g[:, :, :3] = np.eye(3)
    g[:, :, 3:6] = np.cross(np.eye(3)[None], offsets[:, None]).transpose(0, 2, 1)
    g[:, :, 6:] = COEFF[:, None, :] * axes.T
    da = np.cross(np.eye(3)[None], axes[:, None]).transpose(0, 2, 1)
    pose = pg.Pose(pts.mean(0), axes, side, view.chart.cam)
    uv, du = pg.optical(pose.cam, pts, g)
    rows = []
    for band in view.edges:
        error, jac = pg.strokes(band, uv, du)
        weights = np.tile(band.spread ** -2 / len(view.edges), 2)
        rows.append((error.ravel(), jac.reshape(-1, 9), weights, .62))
    depth = view.native
    err, jac = pg.native(pose, depth, pts, g, da)
    axis = depth.ray[:, 3].astype(int)
    w = depth.inverse_sigma ** 2
    mass = np.bincount(axis, weights=w, minlength=3)
    rows.append((err, jac, w / (1. + mass[axis] * .025**2), .18))
    # Ground orientation is a separate optical measurement. Keep its
    # quadratic penalty: allowing a redescending influence here let a
    # single misaligned edge rotate a view several degrees off support.
    r, j = pg.ground(view.chart, pose, pts, g, da, direction=.005)
    # Gravity and the floor constrain the pose. The front midpoint is
    # itself on the contact line, so it does not assert any unseen depth.
    if view.query:
        sigma = np.hypot(2., .004 * origin[2])
        r[-1] = (origin @ view.chart.n + view.chart.h) / sigma
        j[-1] = 0.
        j[-1, :3] = view.chart.n / sigma
        j[-1, 2] -= r[-1] * .004**2 * origin[2] / sigma**2
    h, b, energy = j.T @ j, j.T @ r, .5 * float(r @ r)
    for err, jac, weight, radius in rows:
        rho = np.hypot(1., err / radius)
        normal = jac.T * (weight / rho)
        h += normal @ jac
        b += normal @ err
        energy += radius**2 * (weight @ (rho - 1.))
    need(np.isfinite(energy) and np.linalg.cond(h[:6, :6]) < 1.e12, "unstable_pose")
    if view.query and not view.measured_rim:
        need(np.all(h[8] == 0.) and b[8] == 0., "hidden_depth_leak")
    return h, b, energy


def _normal(views, poses, sides):
    """Eliminate the independent poses. A lone plane must be singular."""
    terms = []
    information, score, cost = np.zeros((3, 3)), np.zeros(3), 0.
    for view, (origin, axes) in zip(views, poses, strict=True):
        h, b, loss = _linearize(view, origin, axes, sides)
        cross = h[:6, 6:]
        coupling = np.linalg.solve(h[:6, :6], np.column_stack([cross, b[:6]]))
        reduced = h[6:, 6:] - cross.T @ coupling[:, :3]
        information += reduced
        score += b[6:] - cross.T @ coupling[:, 3]
        terms.append((coupling, reduced))
        cost += loss
    need(np.linalg.eigvalsh(information)[0] > 1.e-7, "unobservable_side")
    return information, score, terms, cost


def solve(views, perturb=1.):
    # No source model is fixed. The auxiliary dimensions only initialize
    # the iteration. The common solution is entirely data-constrained.
    sides = np.median([v.init for v in views if not v.query], axis=0)
    sides[2] *= perturb
    poses = [(v.origin, v.axes) for v in views]
    h, rhs, terms, cost = _normal(views, poses, sides)
    initial = cost
    for _ in range(14):
        ds = -np.linalg.solve(h, rhs)
        shifts = [-m[:, :3] @ ds - m[:, 3] for m, _ in terms]
        if (np.max(abs(ds)) < .001 and max(np.linalg.norm(s[:3]) for s in shifts) < .003
                and max(np.linalg.norm(s[3:]) for s in shifts) < 1.e-5):
            break
        for step in (1., .5, .25, .125, .0625):
            span = sides + step * ds
            if np.min(span) <= 1.:
                continue
            moved = [(p + step * delta[:3], a @ cv2.Rodrigues(step * delta[3:])[0].T)
                     for (p, a), delta in zip(poses, shifts, strict=True)]
            linear = _normal(views, moved, span)
            if linear[-1] <= cost:
                sides, poses = span, moved
                h, rhs, terms, cost = linear
                break
        else:
            break
    sigma = np.sqrt(np.diag(np.linalg.inv(h)))
    need(np.max(sigma / sides) < .08, "insufficient_metric_leverage")
    # Positive independent contributions from two auxiliary captures.
    contribution = np.array([part[2, 2] for _, part in terms])
    need((contribution[1:] > .02 * h[2, 2]).sum() >= 2, "single_depth_witness")
    points = [p + (COEFF * sides) @ a for p, a in poses]
    return points, dict(cost=[float(initial), float(cost)], sigma_mm=sigma.tolist(),
                        hidden_information_fraction=(contribution / h[2, 2]).tolist())


def check(view, result):
    """Challenge each measured face in both temporal halves after fitting."""
    cam = view.chart.cam
    axes, sizes = lines.basis(result)
    model = measure.geometry(sizes[[1, 2, 0]], result, cam)
    target = lines.projection(result, cam)
    initial = lines.projection(view.origin + (COEFF * view.init) @ view.axes, cam)
    active = slice(4) if view.query else slice(8)
    delta = float(np.linalg.norm((target - initial)[:, active], axis=2).max())
    need(delta <= 8., "outside_capture_basin")
    need(axes[0] @ view.chart.n > .998, "inconsistent_gravity")
    need(abs(result[::2].mean(0) @ view.chart.n + view.chart.h) < np.hypot(5., .012 * result[0, 2]),
         "off_ground")
    optical = np.concatenate([abs(group.distance(target)).ravel() for group in view.edges])
    need(np.median(optical) < .92, "new_edges_unexplained")
    report = []
    for half in view.halves:
        residual = abs(half.error(result, cam))
        face = half.ray[:, 3].astype(int)
        for k in ((2,) if view.query else (1, 2)):
            patch = residual[face == k]
            need(len(patch) >= 6 and np.median(patch) < .32 and np.mean(patch < .5) >= .6,
                 "temporal_depth_mismatch")
            report.append(float(np.median(patch)))
    return model, dict(tiles=list(view.native.counts), median_q6_px=report, shift_px=delta,
                       edge_px=float(np.median(optical)))
