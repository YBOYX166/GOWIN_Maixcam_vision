"""Estimate common dimensions while allowing the carton to move freely.

Independent six-DOF pose per visit, three lengths for the whole registered
group. No absolute position, angle or shared pivot constraint is supplied.
An association from a printed patch is not proof of physical identity.
"""

from __future__ import annotations
import numpy as np
from ... import measure
from ...panels import need
from .. import registration
from ..registration import photometry as photo, solve, tangent
from . import material

ARMS = ("tethered", "optical", "native")


def differential(problem, poses, matches, mode):
    """Robust normal equations, shared lengths occur only once."""
    n = len(poses)
    h = np.zeros((6 * n + 3, 6 * n + 3))
    g = np.zeros(6 * n + 3)
    loss = 0.0
    lifts = []
    for i, (pose, visit, order) in enumerate(zip(poses, problem.visits, problem.order, strict=True)):
        loc = solve._block(i, n)
        lifts.append(photo.lifting(pose, order))
        if mode == "tethered":
            a, b, c = tangent.linearize(visit, problem.factors[i], pose, order)
            h[np.ix_(loc, loc)] += a
            g[loc] += b
            loss += c
        else:
            mix = (1.0, 1.0, 1.0) if mode == "optical" else (0.5, 1.0, 1.0)
            er, jac, w, soft = visit.packet.linearize(pose, mix)
            jac = jac @ lifts[-1]
            robust = np.hypot(1.0, er / soft)
            tmp = jac.T * (w * w / robust)
            h[np.ix_(loc, loc)] += tmp @ jac
            g[loc] += tmp @ er
            loss += np.sum((w * soft) ** 2 * (robust - 1.0))
    # A pair has two independent eyes. Adjacent corners on one small
    # drawing do not each contribute an entire independent 2-D observation.
    for terms in matches:
        i, j = terms.A.visit, terms.B.visit
        idx = np.r_[6 * i : 6 * i + 6, 6 * j : 6 * j + 6, 6 * n : 6 * n + 3]

        r, J = terms.residual(poses, lifts)
        soft = 0.5
        c = np.hypot(1.0, np.linalg.norm(r, axis=1) / soft)
        gain = min(1.0, 36.0 / len(r))
        z = J.T * np.repeat(gain / c, 2)
        h[np.ix_(idx, idx)] += z @ J
        g[idx] += z @ r.ravel()
        loss += gain * soft**2 * float(np.sum(c - 1.0))
    return float(loss), h, g


def adjust(problem, correspondences, mode):
    poses = problem.seed()
    value = differential(problem, poses, correspondences, mode)
    original = value[0]
    for _ in range(12):
        loss, h, g = value
        scale = np.sqrt(np.diag(h))
        need(np.isfinite(h).all() and np.min(scale) > 1e-7, "unsupported_pose")
        equilibrated = h / scale / scale[:, None]
        need(np.linalg.cond(equilibrated) < 1.0e8, "degenerate_directions")
        step = np.linalg.solve(equilibrated + np.eye(len(g)) * 1e-5, -g / scale) / scale
        if np.max(abs(step)) < 1e-5:
            break
        for alpha in (1.0, 0.5, 0.25, 0.125):
            try:
                proposal = solve.step(poses, problem.order, alpha * step)
                new = differential(problem, proposal, correspondences, mode)
            except measure.NUMERIC:
                continue
            if new[0] < loss:
                poses, value = proposal, new
                break
        else:
            break
        if loss - value[0] < 1e-7 * max(1.0, loss):
            break
    need(value[0] < original, "no_print_improvement")
    return poses


def score(links, poses):
    total = np.zeros((len(poses), 2))
    size = np.zeros_like(total)
    for t in links:
        z = t.residual(poses)
        mag = np.linalg.norm(z, axis=1)
        for endpoint in (t.A, t.B):
            k = (endpoint.visit, endpoint.eye)
            total[k] += np.sum(np.minimum(mag, 3.0))
            size[k] += len(mag)
    need(size.min() >= 6, "no_test_coverage")
    return total / size


def failed(ex):
    reason = str(ex)[:75] or "print_refused"
    return registration.Trial({"reason": reason}, (), dict(reason=reason))


def resolve(visits, group):
    ids = group[0]
    try:
        problem = solve.Problem.build(visits, group)
        train = material.collect(problem, False)
        validation = material.collect(problem, True)
        before = score(validation, [v.pose for v in problem.visits])
    except measure.NUMERIC as ex:
        return {key: [failed(ex)] * len(ids) for key in ARMS}
    answer = {}
    for mode in ARMS:
        try:
            poses = adjust(problem, train, mode)
            errors = score(validation, poses)
            photometric = solve.held(problem, poses)
        except measure.NUMERIC as ex:
            answer[mode] = [failed(ex)] * len(ids)
            continue
        row = []
        for i, p in enumerate(poses):
            try:
                need(
                    (errors[i] <= before[i] + 0.05).all() and errors[i].max() < 1.25,
                    "unconfirmed_correspondence",
                )
                need(
                    photometric[i, 0] <= 1.05 and photometric[i, 1] <= 1.1, "new_photometric_conflict"
                )
                box = measure.geometry(p.side[[1, 2, 0]], p.points(), p.cam)
                others = tuple(v for v in ids if v != ids[i])
                trace = dict(
                    links=len(train),
                    worst_before=float(before[i].max()),
                    worst_after=float(errors[i].max()),
                )
                row.append(registration.Trial(box, others, trace))
            except measure.NUMERIC as ex:
                row.append(failed(ex))
        answer[mode] = row
    return answer


def propose(visits):
    """Support must be all-to-all via a verified signed face mapping."""
    direct, by_item = registration._assignment(visits)
    answers = []
    pool = {}
    for i, _ in enumerate(visits):
        if i not in by_item:
            answers.append({mode: failed("no_direct_support") for mode in ARMS})
            continue
        assignment = by_item[i]
        key = assignment[0]
        if key not in pool:
            pool[key] = resolve(visits, assignment)
        answers.append({m: pool[key][m][key.index(i)] for m in ARMS})
    return answers, direct
