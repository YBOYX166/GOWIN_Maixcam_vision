"""Recover absolute length from the registered Q6 interior in each pose."""
from dataclasses import dataclass

import numpy as np

from ...optics.projective import Pose
from ...panels import need
from ..registration.faces import Local


@dataclass(frozen=True, repr=False)
class Scale(Local):
    value: float       # log(height / 1 mm)
    gradient: np.ndarray
    variance: float    # conditional on the normalized angular chart


def ruler(chart, shape, face, samples):
    """Back-project a plane into height units and measure one log scale.

    Q6 = fB n.r/(H n.X), where X is a plane point in the normalized
    left-eye chart. Derivatives include the change in plane normal.
    """
    who = samples.ray[:, 3].astype(int) == face
    index = samples.index[face]
    rays, d = samples.ray[who, :3], samples.code[who]
    weight = samples.inverse_sigma[who]**2
    row = int(np.flatnonzero(chart.order == face)[0])
    n = chart.axes[row]
    x = chart.eye_points(shape)[0, index]
    origin = chart.centre[[0, 2, 3]]
    a, b = rays @ n, x @ n
    need(abs(b) > .001 and len(d) >= 3 and d.min() > 0. and min(a / b) > 0., "grazing")
    fb = chart.cam["fx"] * chart.cam["baseline_mm"]
    value = np.log(fb * (a / b) / d)
    scale = np.median(value)
    for _ in range(8):
        error = d * np.expm1(value - scale)
        w = weight * d**2 / np.hypot(1., error / .18)
        scale = np.average(value, weights=w)
    need(np.median(abs(d * np.expm1(value - scale))) < .30, "q6_shape_conflict")
    # Changes in the log of a/b. Rotating n and the relative surface
    # together leaves their dot product invariant. Only origin rotates
    # relative to n. The right-eye horizontal origin is not used here.
    deriv = np.zeros(9)
    deriv[[0, 2]] = -n[:2] * origin[2] / chart.cam["fx"] / b
    deriv[3] = -np.dot(n, origin) / b
    dn = np.cross(np.eye(3), n)
    deriv[4:7] = dn @ (np.average(rays / a[:, None], axis=0, weights=w) - origin / b)
    if row:
        deriv[6 + row] = -np.dot(n, x - origin) / b
    # Existing per-tile cap, plus a correlated disparity offset per face.
    var = 1. / w.sum() + (.07 / np.median(d))**2
    return Scale(float(scale), deriv, float(var))


def combine(values, cov):
    """Robust generalized least squares with shared angular uncertainty."""
    mu = float(np.median(values))
    one = np.ones(len(values))
    for _ in range(12):
        outlier = np.hypot(1., (values - mu) / (2. * np.sqrt(np.diag(cov))))
        sys = cov + np.diag(np.diag(cov) * (outlier - 1.))
        fraction = np.linalg.solve(sys, one)
        fraction /= fraction.sum()
        updated = float(fraction @ values)
        if abs(updated - mu) < 1.e-9:
            mu = updated
            break
        mu = updated
    need(np.isfinite(mu) and min(values)-1.e-8 <= mu <= max(values)+1.e-8, "unstable_metric")
    return mu, fraction


def calibrate(view, chart, shape):
    samples = view.packet.samples
    scales = [ruler(chart, shape, i, samples)
              for i, count in enumerate(samples.counts) if count]
    need(scales, "missing_q6")
    cov = np.diag([s.variance for s in scales])
    scale, mix = combine(np.array([s.value for s in scales]), cov)
    f = chart.cam["fx"]
    disparity = f * chart.cam["baseline_mm"] / np.exp(scale) / chart.centre[3]
    optical = f * (chart.centre[0]-chart.centre[1]) / chart.centre[3]
    need(abs(disparity-optical) <= 1.1, "optical_parallax_conflict")
    return Scale(scale, mix @ np.stack([s.gradient for s in scales]), float(mix @ cov @ mix))


def absolute(visits, charts, shape, angular_cov):
    rows = [calibrate(v, c, shape) for v, c in zip(visits, charts, strict=True)]
    mapping = np.zeros((len(rows), angular_cov.shape[0]))
    for i, row in enumerate(rows):
        mapping[i, 7*i:7*i+7] = row.gradient[:7]
        mapping[i, -2:] = row.gradient[-2:]
    scales = np.array([row.value for row in rows])
    cov = np.diag([row.variance for row in rows]) + mapping @ angular_cov @ mapping.T
    need(np.ptp(scales) < np.log(1.18), "incompatible_metric")
    metric, _ = combine(scales, cov)
    return scales, metric


def pose(chart, shape, scale):
    """Restore a single physical centre with the *known* stereo baseline."""
    h = np.exp(scale)
    x, xr, y, z = h * chart.centre
    center = np.array([(x + xr + chart.cam["baseline_mm"])*.5, y, z])
    side = h * np.r_[1., np.exp(shape)]
    return Pose(center, chart.axes[chart.order], side[chart.order], chart.cam)
