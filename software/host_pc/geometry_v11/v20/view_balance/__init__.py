"""Shape consensus for different camera poses, with no independence assumption.

The local metric of each *observed* triplet is the visible stereo vertex
Jacobian with six pose directions projected out. It is a unit-pixel proxy,
not a covariance calibrated from ground truth or an accuracy certificate.
"""
from dataclasses import dataclass

import numpy as np

from ...panels import need
from .. import triad
from ..registration import gram, leverage


METHODS = ("intersection", "worst_view")


@dataclass(frozen=True)
class Fit:
    spans: np.ndarray
    weights: np.ndarray
    gap: float
    steps: int


def _prepare(items):
    need(3 <= len(items) <= 32, "insufficient_or_excess_views")
    sides = np.asarray([v.spans for v in items], dtype=np.float64)
    matrix = np.asarray([v.p for v in items], dtype=np.float64)
    need(sides.shape == (len(items), 3) and np.isfinite(sides).all()
         and (sides > 0).all() and (sides[:, 0] > sides[:, 1]).all(), "invalid_dimensions")
    need(matrix.shape == (len(items), 3, 3) and np.isfinite(matrix).all()
         and np.allclose(matrix, matrix.transpose(0, 2, 1), rtol=1e-10, atol=1e-10), "bad_metric")
    matrix = (matrix + matrix.transpose(0, 2, 1)) * .5
    value = np.linalg.eigvalsh(matrix)
    need((value[:, 0] > value[:, 2] * 1e-12).all(), "singular_metric")
    logs = np.log(sides)
    need(np.ptp(logs, axis=0).max() < np.log(1.18), "inconsistent_rigid_spans")
    # Only numeric observations enter the result. Exact repeats add no
    # information and cannot manufacture a third view.
    features = np.column_stack((logs, matrix.reshape(len(logs), 9)))
    _, keep = np.unique(features, axis=0, return_index=True)
    need(len(keep) >= 3, "no_distinct_views")
    return logs[keep], matrix[keep], keep


def estimate(items, method):
    """Solve one concave optimization over the observation simplex.

    intersection: maximize log det of a convex combination of precision
    matrices, then use the same weights on the information vectors.
    worst_view: minimize the largest pose-marginalized squared pixel
    discrepancy. Solve the equivalent max of weighted least-squares minima.
    Their gradients are the trace leverage and residual energy respectively.
    """
    need(method in METHODS, "unknown_method")
    logs, metric, keep = _prepare(items)
    origin = logs.mean(axis=0)
    # Common coordinates improve the conditioning without reweighting views.
    normalizer = np.linalg.cholesky(metric.mean(axis=0))
    t = np.linalg.inv(normalizer)
    p = t @ metric @ t.T
    y = (logs - origin) @ normalizer
    b = (p @ y[..., None])[..., 0]
    w = np.full(len(p), 1.0 / len(p))
    flat = p.reshape(len(p), 9)

    def point(weights):
        m = (weights @ flat).reshape(3, 3)
        x = np.linalg.solve(m, weights @ b)
        if method == "intersection":
            g = flat @ np.linalg.inv(m).T.ravel()
        else:
            delta = y - x
            g = np.einsum("bi,bij,bj->b", delta, p, delta)
        return x, g

    # Move mass from the least useful *active* term to the largest gradient.
    # Exact line search stays inside the simplex. A duality gap, not an
    # iteration count or success on a particular box, controls publication.
    for step in range(129):
        x, g = point(w)
        top = int(g.argmax())
        low = int(np.where(w > 0., g, np.inf).argmin())
        gap = float(g[top] - w @ g)
        need(np.isfinite(gap), "nonfinite_objective")
        if gap <= 1e-8 * max(1., float(g[top])):
            break
        direction = np.zeros_like(w)
        direction[top], direction[low] = 1., -1.
        lo, hi = 0., w[low]
        _, trial = point(w + hi * direction)
        if trial[top] < trial[low]:
            for _ in range(36):
                mid = (lo + hi) * .5
                _, trial = point(w + mid * direction)
                if trial[top] > trial[low]:
                    lo = mid
                else:
                    hi = mid
        w += hi * direction
    else:
        need(False, "no_numerical_certificate")
    spans = np.exp(origin + t.T @ x)
    need(np.isfinite(spans).all() and spans[0] >= spans[1] > 0. and spans[2] > 0.,
         "axis_flip")
    weights = np.zeros(len(items))
    weights[keep] = w
    need(weights.min() >= 0 and abs(weights.sum() - 1.) < 1e-10, "invalid_weights")
    return Fit(spans, weights, max(gap, 0.), step)


def propose(uid, graph, models, cam, method):
    pairs = triad.triangles(uid, graph)
    need(pairs, "no_direct_cycle")
    members = sorted({k for pair in pairs for k in pair})
    # An ambiguous fork between two groups is not permission to merge them.
    need(len(pairs) == len(members) * (len(members) - 1) // 2, "split_group")
    items = [leverage.Observation.read(models[k], cam) for k in [uid, *members]]
    fit = estimate(items, method)
    model, shift = gram.support(models[uid], fit.spans, cam)
    return model, shift, fit
