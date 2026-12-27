"""Conditioning audit for the independent wall ruler, never an identity bypass.

Three bounds on the same six length and ratio coordinates. The nested sets
are a local first-order calculation, not a confidence interval. Only the last
set uses held LIVE Q6. No model is produced or changed.
"""

from itertools import combinations
from collections import Counter

import numpy as np
import cv2

from . import _input, borders, dual, phase
from .borders import RATIOS, TESTS, need, projection

SELECT = np.column_stack([np.zeros((6, 6)), RATIOS])
LIMIT = np.log(2.0) * 0.5


def envelope(jac, epsilon, residual, base=None):
    """Explicit witnesses for |J dx| <= epsilon+|residual|.

    Minimize the L1 norm of coefficients w satisfying w @ A == target.
    An IRLS step may fail to find the optimum, but it can never shrink a
    bound on the strength of approximate stationarity alone. Verify each
    row in the original coordinates. No independent-pixel assumption.
    """
    n = len(epsilon)
    need(n >= 9 and jac.shape == (n, 9) and residual.shape == epsilon.shape == (n,), "jacobian_shape")
    budget = epsilon + abs(residual)
    need(np.isfinite(budget).all() and np.isfinite(jac).all() and min(epsilon) > 0, "invalid_budget")
    matrix = jac / budget[:, None]
    norm = np.linalg.norm(matrix, axis=0)
    need(min(norm) > 0 and np.linalg.cond(matrix / norm) < 2.0e3, "unobservable_scale")
    unit = matrix / norm
    pinv = np.linalg.pinv(unit)
    out = SELECT / norm
    w = out @ pinv
    if base is not None:
        need(base.shape[0] == len(out) and base.shape[1] <= n, "wrong_parent")
        parent = np.pad(base, ((0, 0), (0, n - base.shape[1])))
        need(np.max(abs(parent @ matrix - SELECT)) < 1.0e-9, "unrelated_witness")
        w = np.where((abs(parent).sum(1) < abs(w).sum(1))[:, None], parent, w)
    best = w.copy()
    for t in range(28):
        # Majorize |w_i| by a quadratic at each iterate.
        scale = np.maximum(abs(w), np.max(abs(w), axis=1)[:, None] * max(1.0e-6, 0.5 ** (t + 3)))
        system = (unit.T[None] * scale[:, None]) @ unit
        coeff = np.linalg.solve(system, out[:, :, None])[:, :, 0]
        w = (coeff @ unit.T) * scale
        # Project away solver residual; explicitly fail closed if unstable.
        w += (out - w @ unit) @ pinv
        need(np.isfinite(w).all() and np.max(abs(w @ matrix - SELECT)) < 1.0e-9, "weak_witness")
        best = np.where((abs(w).sum(1) < abs(best).sum(1))[:, None], w, best)
    need(np.max(abs(best @ matrix - SELECT)) < 1.0e-9, "no_certificate")
    return best, 1.25 * abs(best).sum(1)


def wall_system(pose, cam, rays, axes):
    """d = fx B (n dot ray)/(n dot C + l/2). Pose increment per Pose.modify."""
    normals = pose.axes[axes]
    half = pose.lengths[axes] * 0.5
    den = normals @ pose.center + half
    need((den < -0.01).all(), "behind_wall")
    fr = cam["fx"] * cam["baseline_mm"] * rays
    d = np.sum(normals * fr, axis=1) / den
    need(np.isfinite(d).all() and d.min() > 0.0, "invalid_depth")
    dc = -normals * (d * pose.lengths[2])[:, None]
    dr = np.cross(normals, fr - d[:, None] * pose.center)
    dl = -np.eye(3)[axes] * (d * half)[:, None]
    return d, np.column_stack([dc, dr, dl]) / den[:, None]


def locations(pose, cam, axis):
    """Interior of a wall in BOTH eyes. No search using a predicted disparity."""
    quad = projection(pose.xyz()[pose.panel(axis)], cam)
    opposite = 1 - axis
    offsets = np.linspace(-0.375, 0.375, 7)
    u, v = np.meshgrid(offsets, offsets)
    local = np.zeros((u.size, 3))
    local[:, axis] = 0.5
    local[:, opposite] = u.ravel()
    local[:, 2] = v.ravel()
    uv = projection(pose.center + (local * pose.lengths) @ pose.axes, cam)
    limits = np.array([cam["width"], cam["height"]])
    keep = np.ones(u.size, bool)
    for points, polygon in zip(uv, quad, strict=True):
        # Margin for a complete 11x11 support, a one-pixel search and rounding.
        edge = np.roll(polygon, -1, axis=0) - polygon
        inward = edge[:, [1, 0]] * np.array([-1.0, 1.0])
        inward /= np.maximum(1.0e-9, np.linalg.norm(edge, axis=1))[:, None]
        sign = np.sign(np.sum(inward * (polygon.mean(0) - polygon), axis=1))
        inside = np.sum((points[:, None] - polygon) * inward, axis=-1) * sign
        keep &= (inside > np.sum(abs(inward) * [6.5, 5.5], axis=1)).all(1)
        keep &= np.all((points >= 8) & (points < limits - 8), axis=1)
    return np.rint(uv[0, keep]).astype(int), local[keep][:, [opposite, 2]]


def native(pose, cam, tails):
    from ..wire import reliable

    need(len(tails) == 3, "need_three_live")
    data = []
    for axis in (0, 1):
        pts, local = locations(pose, cam, axis)
        if len(pts) < 4:
            continue
        x, y = pts.T
        samples = np.stack([q[y, x] for q, c in tails])
        flags = np.stack([c[y, x] for q, c in tails])
        valid = reliable(samples, flags).all(0)
        if valid.sum() < 4 or np.min(np.ptp(local[valid], axis=0)) < 0.25:
            continue
        xy = pts[valid]
        rays = (xy - [cam["cx"], cam["cy"]]) / [cam["fx"], cam["fy"]]
        rays = np.column_stack([rays, np.ones(len(rays))])
        q = samples[:, valid].astype(float) / 64.0 - cam["d_cx"]
        center = np.median(q, axis=0)
        # A full integer pixel in total plus all observed temporal spread.
        # All three samples must exist. Never throw away a large residual.
        eps = 0.5 + np.max(abs(q - center), axis=0)
        d, j = wall_system(pose, cam, rays, np.full(len(rays), axis))
        data.append((d - center, j, eps))
    return data


def visit(view, cam, tail):
    r, j, e = borders.system(view.pose, cam, view.observations)
    original = (SELECT @ np.linalg.pinv(j / e[:, None])) * (1.0 + abs(r) / e)
    need(np.allclose(1.25 * abs(original).sum(1), view.guard), "changed_reference")
    witness, lines = envelope(j, e, r, original)
    pieces = native(view.pose, cam, tail)
    if len(pieces) == 2:
        rr, jj, ee = [np.concatenate(s) for s in zip((r, j, e), *pieces, strict=True)]
        _, both = envelope(jj, ee, rr, witness)
    else:
        both = lines
    need(np.all(both <= lines + 1.0e-9) and np.all(lines <= view.guard + 1.0e-9), "non_nested")
    return dict(
        original=view.guard,
        lines=lines,
        with_live=both,
        coverage=[len(t[0]) for t in pieces],
        native_max_error=[float(max(abs(t[0]))) for t in pieces],
        median_in_budget=[bool(np.median(abs(t[0]) / t[2]) <= 1.0) for t in pieces],
    )


def width(views, rows, name):
    values = np.stack([v.value for v in views])
    spread = np.stack([v[name] for v in rows])
    delta = (values - spread).max(0) - (values + spread).min(0)
    gap = {k: float(v) for k, v in zip(TESTS, delta, strict=True) if v > 0}
    state = (
        "axis_ambiguity"
        if np.min(values[:, 3] - spread[:, 3]) <= 0
        else (
            "metric_disagreement"
            if gap
            else "unobserved_scale" if spread.max() >= LIMIT else "bounded"
        )
    )
    return dict(status=state, worst=float(spread.max()), gaps=gap)


def audit(seeds, cam, eyes, live):
    """Diagnostic conditioning study. Does not issue a measurement or lift a veto."""
    result = dict(
        diagnostic_only=True,
        identity_verified=False,
        metric_authorized=False,
        accepted=False,
        reason="unresolved",
    )
    try:
        _input(cam, eyes)
        need(len(seeds) == len(live) == 3 and all(len(t) == 3 for t in live), "three_stops")
        need(all(m is not None for m in seeds), "missing_independent_seed")
        for tail in live:
            for q, co in tail:
                need(
                    isinstance(q, np.ndarray)
                    and isinstance(co, np.ndarray)
                    and q.shape == co.shape == (720, 1280)
                    and q.dtype == np.uint16
                    and co.dtype == np.uint8
                    and not np.any(co & 0x6D),
                    "expected_live_only",
                )
        for k in (0, 1):
            data = [f[k] for t in live for f in t]
            need(not any(np.shares_memory(a, b) for a, b in combinations(data, 2)), "reused_exposure")
        views = [borders.estimate(s, cam, images) for s, images in zip(seeds, eyes, strict=True)]
        rows = [visit(v, cam, t) for v, t in zip(views, live, strict=True)]
        bands = {k: width(views, rows, k) for k in ("original", "lines", "with_live")}
        result.update(
            bounds=bands,
            rows=[
                {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in z.items()}
                for z in rows
            ],
        )
        need(bands["with_live"]["status"] == "bounded", bands["with_live"]["status"])
        need(all(len(r["coverage"]) == 2 for r in rows), "not_all_walls")
        need(all(all(r["median_in_budget"]) for r in rows), "depth_conflict")
        shape = dual.challenge(views, cam)
        result["independent_shape"] = shape
        need(max(shape.values()) <= 1.25, "shape_disagreement")
        pivot = dual.challenge(views, cam, fixed=True)
        result["independent_pivot"] = pivot
        need(max(pivot.values()) <= 1.25, "pivot_or_shape_disagreement")
        contacts, linked = phase.links(dict(enumerate(views)), cam, eyes)
        counts = Counter(k[-1] for k in contacts)
        result["print"] = dict(counts)
        need(not counts["repeat"] and not counts["unlinked"] and linked, "unresolved_print")
        result["reason"] = "bounded_and_consistent"
    except (
        ValueError,
        KeyError,
        TypeError,
        IndexError,
        AttributeError,
        cv2.error,
        np.linalg.LinAlgError,
        FloatingPointError,
        OverflowError,
    ) as exc:
        result["reason"] = str(exc)[:100] or "unresolved"
    return result
