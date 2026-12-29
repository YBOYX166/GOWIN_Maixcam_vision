"""Shape information in the canonical coordinates of partial_fit.

Ordering is up, across the print, away from the print. The last coordinate
has exactly zero information in the query. Two arms combine independent
log spans. A third profiles all views at the same physical dimensions.
"""
from dataclasses import dataclass

import cv2
import numpy as np

from ...joint import lines
from ...panels import need
from .. import partial_fit as fit


INDEPENDENT = ("full", "excess")
METHODS = (*INDEPENDENT, "coupled")


def _sym(matrix):
    return (matrix + matrix.T) * .5


def _check(matrix):
    need(matrix.shape == (3, 3) and np.isfinite(matrix).all()
         and np.allclose(matrix, matrix.T, atol=1.e-10, rtol=1.e-10), "invalid_precision")
    eigen = np.linalg.eigvalsh(matrix)
    need(eigen[-1] > 0. and eigen[0] >= -1.e-12 * eigen[-1], "negative_precision")


def excess(current, witness):
    """Positive directions of Q-P in the metric of P+Q, without a ridge.

    For positive definite P this equals leverage.excess: in coordinates
    where P=I and Q=diag(q), the result is diag(max(0,q-1)). Whitening
    their sum also works when P has an unmeasured dimension.
    """
    _check(current)
    _check(witness)
    total = current + witness
    eigen = np.linalg.eigvalsh(total)
    need(eigen[0] > 1.e-12 * eigen[-1], "unobserved_joint_direction")
    root = np.linalg.cholesky(total)
    left = np.linalg.solve(root, witness - current)
    value, basis = np.linalg.eigh(_sym(np.linalg.solve(root, left.T)))
    modes = root @ basis
    return _sym((modes * np.where(value > 1.e-10, value, 0.)) @ modes.T)


@dataclass(frozen=True, repr=False)
class Local(fit.Private):
    origin: np.ndarray
    axes: np.ndarray
    sides: np.ndarray
    precision: np.ndarray


def _minimize(view, origin, axes, sides, *, fixed):
    """Fit one pose and its observable spans, or just its six pose terms."""
    n = 6 if fixed else (8 if view.query else 9)
    h, b, cost = fit._linearize(view, origin, axes, sides)
    for _ in range(14):
        delta = np.zeros(9)
        delta[:n] = -np.linalg.solve(h[:n, :n], b[:n])
        need(np.isfinite(delta).all(), "unstable_local_fit")
        if (np.linalg.norm(delta[:3]) < .003 and np.linalg.norm(delta[3:6]) < 1.e-5
                and np.max(abs(delta[6:])) < .001):
            break
        for step in (1., .5, .25, .125, .0625):
            span = sides + step * delta[6:]
            if span.min() <= 1.:
                continue
            moved = origin + step * delta[:3]
            turned = axes @ cv2.Rodrigues(step * delta[3:6])[0].T
            # An infeasible Newton trial is not evidence against the view.
            # Backtrack before projecting through the camera. The original
            # visibility limit still applies to all eight final vertices.
            if np.min(moved[2] + (fit.COEFF * span) @ turned[:, 2]) <= 60.:
                continue
            trial = fit._linearize(view, moved, turned, span)
            if trial[2] <= cost:
                origin, axes, sides = moved, turned, span
                h, b, cost = trial
                break
        else:
            break
    return origin, axes, sides, h


def independent(view, perturb=1.):
    need(not view.measured_rim, "rear_edge_reserved")
    initial = view.init.copy()
    initial[2] *= perturb
    origin, axes, sides, h = _minimize(view, view.origin, view.axes, initial, fixed=False)
    cross = h[:6, 6:]
    reduced = _sym(h[6:, 6:] - cross.T @ np.linalg.solve(h[:6, :6], cross))
    active = 2 if view.query else 3
    need(np.linalg.eigvalsh(reduced[:active, :active])[0] > 1.e-7, "unobservable_local_side")
    need(not view.query or np.all(reduced[2] == 0.), "hidden_depth_leak")
    # ds = diag(s) d(log s). Keep the null row exactly zero.
    return Local(origin, axes, sides, reduced * np.outer(sides, sides))


def combine(locals_, method):
    need(method in INDEPENDENT, "unknown_estimator")
    need(len(locals_) >= 3, "single_depth_witness")
    base = locals_[0].precision
    _check(base)
    need(np.all(base[2] == 0.) and np.linalg.eigvalsh(base[:2, :2])[0] > 0.,
         "invalid_query_rank")
    weights = [base]
    for donor in locals_[1:]:
        _check(donor.precision)
        weights.append(excess(base, donor.precision) if method == "excess" else donor.precision)
    total = np.sum(weights, axis=0)
    eigen = np.linalg.eigvalsh(total)
    need(eigen[0] > 1.e-12 * eigen[-1], "unobservable_side")
    # No hidden side enters the query vector, even as a provisional value.
    rhs = base[:, :2] @ np.log(locals_[0].sides[:2])
    for w, donor in zip(weights[1:], locals_[1:], strict=True):
        rhs += w @ np.log(donor.sides)
    log_sides = np.linalg.solve(total, rhs)
    need(np.isfinite(log_sides).all() and min(log_sides) > 0.
         and max(log_sides) < np.log(np.finfo(float).max), "invalid_span")
    return np.exp(log_sides), _leverage(total, weights)


def _leverage(total, weights):
    relative = np.sqrt(np.diag(np.linalg.inv(total)))
    need(relative.max() < .08, "insufficient_metric_leverage")
    fractions = np.array([w[2, 2] / total[2, 2] for w in weights])
    need((fractions[1:] > .02).sum() >= 2, "single_depth_witness")
    return dict(relative_sigma=relative.tolist(), hidden_information_fraction=fractions.tolist())


def _observable(matrix, gradient):
    """Discard numerical null modes and their gradients. Never add a ridge."""
    need(matrix.shape == (3, 3), "invalid_precision")
    need(gradient.shape == (3,) and np.isfinite(gradient).all(), "invalid_shape_gradient")
    if not np.any(matrix):
        return np.zeros((3, 3)), np.zeros(3)
    _check(matrix)
    values, basis = np.linalg.eigh(matrix)
    keep = values > 1.e-12 * values[-1]
    if keep.all():
        return matrix, gradient
    span = basis[:, keep]
    return _sym((span * values[keep]) @ span.T), span @ (span.T @ gradient)


def _transfer(current, witness, gradient):
    """Transfer only incremental curvature and its matching linear term.

    In coordinates whitening P+Q, the two matrices are I-diag(q), diag(q).
    Replacing q by e=max(2q-1,0) scales its gradient by e/q. Only q>1/2
    contributes, so even a singular Q needs no inverse or fitted length.
    """
    witness, gradient = _observable(witness, gradient)
    values, basis = np.linalg.eigh(current + witness)
    keep = values > 1.e-12 * values[-1]
    if not keep.any():
        return np.zeros((3, 3)), np.zeros(3)
    root = np.sqrt(values[keep])
    whiten = basis[:, keep] / root
    q, unit = np.linalg.eigh(_sym(whiten.T @ witness @ whiten))
    positive = 2. * q - 1. > 1.e-10
    q, unit = q[positive], unit[:, positive]
    # Rounding a unit eigenvalue upward cannot give a witness extra weight.
    e = np.minimum(2. * q - 1., q)
    modes = (basis[:, keep] * root) @ unit
    score = unit.T @ (whiten.T @ gradient)
    return _sym((modes * e) @ modes.T), modes @ ((e / q) * score)


def _step(profiles):
    """One log-side update. Only the complete system must identify all axes."""
    need(len(profiles) >= 3, "single_depth_witness")
    p, g = profiles[0]
    need(np.all(p[2] == 0.) and g[2] == 0., "hidden_depth_leak")
    base, score = _observable(p, g)
    terms = [(base, score)] + [_transfer(base, q, grad) for q, grad in profiles[1:]]
    weights, gradients = zip(*terms)
    total = np.sum(weights, axis=0)
    values = np.linalg.eigvalsh(total)
    need(values[0] > 1.e-12 * values[-1], "unobservable_side")
    delta = -np.linalg.solve(total, np.sum(gradients, axis=0))
    need(np.isfinite(delta).all(), "invalid_shape_step")
    return delta, _leverage(total, weights)


def _profile(h, b, sides):
    """Eliminate one pose while preserving both sides of its normal equation."""
    cross = h[:6, 6:]
    solved = np.linalg.solve(h[:6, :6], np.column_stack((cross, b[:6])))
    reduced = _sym(h[6:, 6:] - cross.T @ solved[:, :3])
    score = b[6:] - cross.T @ solved[:, 3]
    return reduced * np.outer(sides, sides), score * sides


def _coupled(views, perturb):
    need(not any(view.measured_rim for view in views), "rear_edge_reserved")
    points, _ = fit.solve(views, perturb=perturb)
    _, sides = lines.basis(points[0])
    initial, profiles = [], []
    for view, corners in zip(views, points, strict=True):
        axes, _ = lines.basis(corners)
        origin = corners[[0, 2]].mean(0)
        h, b, _ = fit._linearize(view, origin, axes, sides)
        precision, score = _profile(h, b, sides)
        profiles.append((precision, score))
        initial.append(Local(origin, axes, sides, precision))
    delta, report = _step(profiles)
    log_sides = np.log(sides) + delta
    need(min(log_sides) > 0. and max(log_sides) < np.log(np.finfo(float).max), "invalid_span")
    return initial, np.exp(log_sides), report


def solve(views, method, *, perturb=1.):
    need(len(views) >= 3 and views[0].query and not any(v.query for v in views[1:]),
         "one_query_and_two_witnesses")
    if method == "coupled":
        locals_, sides, report = _coupled(views, perturb)
    else:
        locals_ = [independent(view, perturb) for view in views]
        sides, report = combine(locals_, method)
    need(all(np.min(d.origin[2] + (fit.COEFF * sides) @ d.axes[:,2]) > 60. for d in locals_),
         "unprojectable_combination")
    poses = [_minimize(v, data.origin, data.axes, sides, fixed=True)[:2]
             for v, data in zip(views, locals_, strict=True)]
    # Re-evaluate the original leverage requirements on the final physical
    # poses as well as the weights used for the shape update.
    h, _, terms, _ = fit._normal(views, poses, sides)
    sigma = np.sqrt(np.diag(np.linalg.inv(h)))
    support = np.array([p[2, 2] / h[2, 2] for _, p in terms])
    need(sigma.max() > 0. and (sigma / sides).max() < .08, "insufficient_metric_leverage")
    need(support[0] == 0. and (support[1:] > .02).sum() >= 2, "single_depth_witness")
    report.update(canonical_sides_mm=sides.tolist(), final_sigma_mm=sigma.tolist(),
                  final_depth_fraction=support.tolist())
    return [p + (fit.COEFF * sides) @ a for p, a in poses], report
