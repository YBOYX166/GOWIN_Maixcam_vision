"""Alternative geometric evidence from reciprocal printed landmarks.

A feature lies *somewhere* on the same physical front face. Its unknown
location is eliminated by intersecting two rays with their two fitted
planes and differencing the local metric coordinates. No landmark supplies
a catalogue position, absolute scale or a direct hidden-side constraint.
"""
from dataclasses import dataclass
from itertools import combinations
from time import perf_counter

import cv2
import numpy as np

from geometry_v11 import measure
from geometry_v11.joint import lines
from geometry_v11.panels import need
from geometry_v11.quality import solid_evidence, visibility
from geometry_v11.v20 import hd_probe, partial, partial_fit as fit, partial_match as match


@dataclass(frozen=True, repr=False)
class Link(match.Private):
    i: int
    j: int
    eye: int
    first: np.ndarray
    second: np.ndarray


def _pixels(view, eye, coords):
    points = view.origin + (fit.COEFF * view.init) @ view.axes
    screen = lines.projection(points[[1, 3, 2, 0]], view.chart.cam)[eye]
    transform = cv2.getPerspectiveTransform(match.SQUARE, np.float32(screen))
    return cv2.perspectiveTransform(coords.reshape(-1, 1, 2), transform)[:, 0]


def connect(views, marks):
    images = np.clip(np.rint(128. + 48. * np.asarray(marks)), 0., 255.).astype("u1")
    mask = np.zeros_like(images[0, 0])
    mask[match.INNER] = 255
    links = []
    for i, j in combinations(range(len(views)), 2):
        for eye in (0, 1):
            a, b = images[i, eye], images[j, eye]
            p = cv2.goodFeaturesToTrack(a, 48, .03, 6., mask=mask)
            if p is None or len(p) < 8:
                continue
            cfg = dict(winSize=(13, 13), maxLevel=1)
            q, good, forward = cv2.calcOpticalFlowPyrLK(a, b, p, None, **cfg)
            r, ok, backward = cv2.calcOpticalFlowPyrLK(b, a, q, None, **cfg)
            valid = ((good & ok).ravel().astype(bool) &
                     (np.linalg.norm(r[:, 0] - p[:, 0], axis=1) < .5) &
                     (np.linalg.norm(q[:, 0] - p[:, 0], axis=1) < 4.) &
                     (np.maximum(forward, backward).ravel() < 24.) &
                     (q[:, 0].min(1) > 7.) & (q[:, 0].max(1) < match.SIZE - 8.))
            if valid.sum() < 8 or np.ptp(p[valid, 0], axis=0).min() < .3 * match.SIZE:
                continue
            uv = _pixels(views[i], eye, p[valid])
            other = _pixels(views[j], eye, q[valid])
            links.append(Link(i, j, eye, uv, other))
    for index in range(len(views)):
        need({l.eye for l in links if index in (l.i, l.j)} == {0, 1},
             "incomplete_print_tracks")
    return links


def local(cam, eye, uv, origin, axes):
    """Metric coordinate, d/local_pose and d/sensor_pixel for a bundle of rays."""
    o = np.array([cam["baseline_mm"] * eye, 0., 0.])
    focal = np.asarray([cam["fx"], cam["fy"]])
    ray = np.column_stack([np.subtract(uv, [cam["cx"]-eye*cam["d_cx"], cam["cy"]]) / focal,
                           np.ones(len(uv))])
    n, basis = axes[2], axes[:2]
    den = ray @ n
    need(den.min() > .15, "grazing_track")
    t = (origin - o) @ n / den
    offset = ray * t[:, None] + o - origin
    ratio = (ray @ basis.T) / den[:, None]
    jac = np.empty((len(uv), 2, 6))
    jac[:, :, :3] = ratio[:, :, None] * n - basis
    jac[:, :, 3:] = np.cross(basis, offset[:, None]) - (
        ratio[:, :, None] * np.cross(n, offset)[:, None])
    image_jac = -jac[:, :, :2] * t[:, None, None] / focal
    return offset @ basis.T, jac, image_jac


def _linear(views, links, poses, spans):
    n = len(views)
    h = np.zeros((6*n + 3, 6*n + 3))
    b, cost = np.zeros(len(h)), 0.
    for i, (view, (origin, axes)) in enumerate(zip(views, poses, strict=True)):
        ids = np.r_[6*i:6*i+6, 6*n:6*n+3]
        a, p, e = fit._linearize(view, origin, axes, spans)
        h[np.ix_(ids, ids)] += a
        b[ids] += p
        cost += e
    for link in links:
        i, j = link.i, link.j
        x, dx, px = local(views[i].chart.cam, link.eye, link.first, *poses[i])
        y, dy, py = local(views[j].chart.cam, link.eye, link.second, *poses[j])
        ids = np.r_[6*i:6*i+6, 6*j:6*j+6]
        res = x - y
        # One shared optical displacement per matched region. Limit
        # evidence per pair and divide by repeated visits to each eye.
        cov = (px @ px.transpose(0, 2, 1) + py @ py.transpose(0, 2, 1)) * .5**2
        precision = np.linalg.inv(cov)
        radius = np.sqrt(1. + np.einsum("ni,nij,nj->n", res, precision, res))
        weight = min(1., 12. / len(x)) / (n - 1)
        jac = np.concatenate((dx, -dy), axis=2)
        g = (jac.transpose(0, 2, 1) @ precision) * (weight / radius)[:, None, None]
        h[np.ix_(ids, ids)] += np.einsum("nij,njk->ik", g, jac)
        b[ids] += np.einsum("nij,nj->i", g, res)
        cost += float(weight * np.sum(radius - 1.))
    return h, b, cost


def solve(views, links, initial):
    poses = [(p[[0, 2]].mean(0), lines.basis(p)[0]) for p in initial]
    side = lines.basis(initial[0])[1]
    h, b, cost = _linear(views, links, poses, side)
    first = cost
    for _ in range(12):
        step = np.linalg.solve(h, -b)
        if abs(step).max() < 1.e-4:
            break
        for fraction in (1., .5, .25, .125):
            ds = step * fraction
            span = side + ds[-3:]
            angles = ds[:-3].reshape(-1, 6)
            update = [(o + s[:3], a @ cv2.Rodrigues(s[3:])[0].T)
                      for (o, a), s in zip(poses, angles, strict=True)]
            trial = _linear(views, links, update, span)
            if trial[2] <= cost:
                h, b, cost = trial
                poses, side = update, span
                break
        else:
            break
    points = [o + (fit.COEFF * side) @ a for o, a in poses]
    return points, dict(cost=[first, cost], tracks=sum(len(k.first) for k in links),
                        links=len(links))


def reconstruct(frames, camera, gallery, *, ablation=False):
    start = perf_counter()
    original, detail = partial.reconstruct(frames, camera, gallery, ablation=ablation)
    audit = dict(reason=detail["reason"], publishable=False, accuracy_verified=False)
    try:
        if original is None:
            return None, audit, original, detail
        keys, evidence, chart = partial._observe(frames, camera)
        images = match.eyes(frames)
        choices = partial._matches(gallery, keys, chart, evidence, images, {})
        selected = [a for a in choices if a[0] in detail["support"]]
        direction = next(k for k, v in detail["directions"].items() if v == "ok")
        points = dict(partial._directions(choices[0][1].points, chart.cam))[direction]
        query = fit.observe(chart, evidence, points, query=True)
        uv = lines.projection(points[[1, 3, 2, 0]], chart.cam)
        pair = tuple(match._field(im, quad, np.array([0, 0]))
                     for im, quad in zip(images, uv, strict=True))
        marks = [pair] + [mark.fields for _, _, mark, _ in selected]
        views = [query] + [v for _, _, _, v in selected]
        initial, _ = fit.solve(views)
        need(np.allclose(initial[0],original["corners"], atol=.001), "different_start")
        links = connect(views, marks)
        fitted, report = solve(views, links, initial)
        audit["landmarks"] = report
        checks = [fit.check(v, p) for v, p in zip(views, fitted, strict=True)]
        rim = partial._held_rim(evidence.eyes, fitted[0], chart.cam)
        need(rim["edge"] == detail["held_rim"]["edge"], "changed_visibility")
        answer = checks[0][0]
        hd_probe.geometry(answer, chart.cam)
        visibility.check(frames, chart.cam, answer)
        solid_evidence.outside(answer, chart.cam, evidence.observed)
        audit.update(reason="ok", rim=rim)
        return answer, audit, original, detail
    except measure.NUMERIC as exc:
        audit["reason"] = str(exc)[:72]
        return None, audit, original, detail
    finally:
        audit["elapsed_ms"] = 1000. * (perf_counter() - start)
