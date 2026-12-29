"""One rigid size for three stationary observations, without fixing a preferred visit.

Angles and distances may differ. Each eye sees the original fitted front
planes. Minimize the largest actual image displacement of a vertex in either
eye. A hidden vertex is a consistency constraint, not a measured feature.
No thresholds or ground truth enter the fit. Original validators still apply.
"""
from dataclasses import dataclass
import numpy as np

from ...joint import lines
from ...optics.projective import Pose
from ...panels import need
from ...quality import repeat_projection


def _rays(corners, cam):
    v = np.asarray(corners, float)
    pose = Pose.read(v, cam)
    ix = [1, 2, 0] if pose.side[1] >= pose.side[2] else [2, 1, 0]
    front = lines.facing(v, cam)
    fixed = np.where(front[0], 0., np.where(front[1], 1., .5))
    # World displacement per millimetre, in L, W, H order.
    m = (lines.COEFFICIENTS[:, None, ix] - fixed[ix]) * pose.axes[ix].T
    z = v[:, 2]
    q = np.stack((v[:, :2], v[:, :2] - [cam["baseline_mm"], 0.])) / z[None, :, None]
    num = m[None, :, :2] - q[..., None] * m[None, :, 2:3]
    num *= np.array([cam["fx"], cam["fy"]])[None, None, :, None] / z[None, :, None, None]
    den = np.broadcast_to(m[:, 2] / z[:, None], (2, 8, 3))
    return pose.side[ix], num.reshape(16, 2, 3), den.reshape(16, 3)


@dataclass(frozen=True)
class Envelope:
    sides: np.ndarray
    numerator: np.ndarray
    denominator: np.ndarray

    @classmethod
    def read(cls, views, cam):
        need(len(views) == 3, "three_views_required")
        terms = [_rays(v, cam) for v in views]
        return cls(*(np.stack(group) for group in zip(*terms)))

    def residual(self, size):
        delta = (size - self.sides)[:, None, :]
        # Exactly d(pixel) = A d(size) / (1 + c d(size)), not just the
        # first order projection. Both optical centres have their own rays.
        u = np.einsum("nijk,nik->nij", self.numerator, delta)
        z = 1. + np.sum(self.denominator * delta, axis=-1)
        need(np.isfinite(z).all() and np.all(z > 0.), "behind_camera")
        n = np.linalg.norm(u, axis=2)
        radius = n / z
        grad = np.einsum("nijk,nij->nik", self.numerator, u)
        grad /= np.maximum(n, 1.e-12)[..., None]
        grad = (grad - radius[..., None] * self.denominator) / z[..., None]
        return radius.ravel(), grad.reshape(-1, 3)


def solve(views, cam):
    """Return a numerical proposal only. Does not clear identity or Q6 checks."""
    from scipy.optimize import minimize
    env = Envelope.read(views, cam)
    s = env.sides
    need(np.all(s[:, 0] > 1.08*s[:, 1]), "ambiguous_axis")
    need(np.ptp(np.log(s), axis=0).max() < np.log(1.18), "inconsistent_rigid_spans")
    mid = np.median(s, axis=0)
    start = env.residual(mid)[0].max()
    if start < 1.e-8:
        return mid, float(start)

    # Three side lengths and a free image radius. No target tolerance is
    # supplied. Bound each length by the actual observed range.
    def margin(x):
        return x[3] - env.residual(mid+x[:3])[0]

    def jac(x):
        return np.column_stack((-env.residual(mid+x[:3])[1], np.ones(48)))

    bounds = [*zip(s.min(0)-mid, s.max(0)-mid), (0., None)]
    ans = minimize(lambda x: x[3], np.r_[np.zeros(3), start], method="SLSQP",
                   jac=lambda x: np.array([0., 0., 0., 1.]), bounds=bounds,
                   constraints=[dict(type="ineq", fun=margin, jac=jac)],
                   options=dict(maxiter=60, ftol=1.e-8))
    need(ans.success and np.isfinite(ans.x).all(), "no_convergence")
    size = mid + ans.x[:3]
    need(size[0] >= size[1] and np.all(size >= s.min(0)-1.e-8)
         and np.all(size <= s.max(0)+1.e-8), "outside_observations")
    # Independently rebuild the boxes and check both eyes in original units.
    actual = max(repeat_projection.movement(v, size, cam) for v in views)
    need(abs(actual-ans.x[3]) <= 1.e-6 and actual <= start+1.e-6, "bad_reprojection")
    return size, float(actual)
