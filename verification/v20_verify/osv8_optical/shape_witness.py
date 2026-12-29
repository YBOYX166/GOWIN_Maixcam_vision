"""A dimensionless, veto-only shape witness from two rectified silhouettes.

The six vertices are panel_links._CUBE[:6, :3] in clockwise image order.
Axis 0 runs left on panel 0, axis 1 right on panel 1 and axis 2 up. This
ordered triad is left handed in camera coordinates. No inferred seventh
vertex, print coordinates, measured lengths or depth samples participate.
"""
import cv2 as cv
import numpy as np


_C = np.array([[1, 0, 1], [1, 1, 1], [0, 1, 1],
               [0, 1, 0], [0, 0, 0], [1, 0, 0]], float) - .5
_EYE = np.array([.5, -.5])
_FLAGS = dict(advisory_only=True, identity_verified=False,
              metric_authorized=False, accuracy_verified=False)
_SIGMA_MAX = .15  # Beyond this, even local 2-sigma spans ~35% in ratio.


def _need(ok, reason):
    if not ok:
        raise ValueError(reason)


def _rays(points, cal):
    p = np.array([cal["P1"], cal["P2"]], float)
    _need(p.shape == (2, 3, 4) and np.isfinite(p).all()
          and (p[:, 2, 2] > 0.).all(), "invalid_projection")
    p /= p[:, 2:3, 2:3].copy()
    k = p[:, :, :3]
    _need(np.allclose(p[:, 2], [0., 0., 1., 0.])
          and np.allclose(p[:, 1, [0, 3]], 0.)
          and (k[:, [0, 1], [0, 1]] > 0.).all()
          and p[0, 0, 3]/k[0, 0, 0] > p[1, 0, 3]/k[1, 0, 0],
          "not_rectified_left_right")
    rays = np.concatenate((points, np.ones((2, 6, 1))), axis=2) @ np.linalg.inv(k).transpose(0, 2, 1)
    _need(np.median(rays[0, :, 0]-rays[1, :, 0]) > 0., "eye_order")
    return k, rays


def _seed(rays):
    # Weak perspective in a tangent frame about the mean optical ray.
    # Opposite vertices cancel the leading perspective error in the slopes.
    center = rays.mean((0, 1))
    normal = center/np.linalg.norm(center)
    across = np.array([1., 0., -center[0]])
    across /= np.linalg.norm(across)
    basis = np.array([across, np.cross(normal, across), normal])
    q = rays @ basis.T
    slopes = np.linalg.lstsq(_C, (q[:, :, :2]/q[:, :, 2:]).mean(0), rcond=None)[0]
    # Orthogonality gives z_i*z_j = -dot(slope_i, slope_j). Use magnitudes
    # for initialization only. The subsequent fit is fully perspective.
    a, b, c = np.abs((slopes @ slopes.T)[[0, 0, 1], [1, 2, 2]])
    _need(min(a, b, c) > 1.e-12, "unresolved_directions")
    z = np.sqrt([a*b/c, a*c/b, b*c/a])*[1., 1., -1.]
    axes = np.column_stack((slopes, z)) @ basis
    scales = np.linalg.norm(axes, axis=1)
    u, _, vh = np.linalg.svd(axes.T/scales)
    u[:, -1] *= -np.linalg.det(u @ vh)
    shift = np.median(rays[0, :, 0]-rays[1, :, 0])
    state = np.r_[np.log(scales[:2]/scales[2]), np.log(scales[2]*np.linalg.norm(center)),
                  center[:2], shift]
    return state, u @ vh


def _project(state, rot, k, points):
    # Set the centroid denominator to one. Both eyes share a single height
    # scale and pose. Horizontal eye separation is a free nuisance variable.
    lengths = np.exp(state[2]+np.r_[state[:2], 0.])
    local = _C*lengths
    v = local @ rot.T
    centers = np.column_stack((state[3]+_EYE*state[5], np.full(2, state[4]), np.ones(2)))
    xyz = centers[:, None, :]+v
    if xyz[:, :, 2].min() <= 0.:
        return None
    h = xyz @ k.transpose(0, 2, 1)
    uv = h[:, :, :2]/h[:, :, 2:]
    err = uv-points
    # Analytic pixel Jacobian w.r.t. log ratios, log height scale, both
    # image translations, eye shift and an incremental SO(3) rotation.
    g = (k[:, None, :2]-uv[..., None]*k[:, None, 2:])/h[:, :, 2:, None]
    d = np.zeros((2, 6, 3, 9))
    d[..., :2] = local[:, None, :2]*rot[None, :, :2]
    d[..., 2] = v
    d[:, :, 0, 3] = d[:, :, 1, 4] = 1.
    d[:, :, 0, 5] = _EYE[:, None]
    d[..., 6:] = np.cross(np.eye(3), v[:, None, :]).transpose(0, 2, 1)
    # One soft-L1 weight per 2D corner. Keep all twelve in the final audit.
    cost = np.sqrt(1.+np.sum(err**2, axis=2)/4.)
    w = np.repeat(1./np.sqrt(cost.ravel()), 2)
    j = (g @ d).reshape(24, 9)*w[:, None]
    return cost.sum(), err, j, j.T @ (err.ravel()*w), centers, lengths


def _normal(j, err):
    """Exact soft-L1 curvature in pixel space, with a linearized projection.

    The weighted geometric Jacobian already includes (1+r^2/4)^(-1/4).
    Frozen weights overstate curvature along a corner's residual, causing
    slow convergence when a few oblique intersections move several pixels.
    The rank-one correction keeps the same objective and all 12 vertices.
    """
    g = j.reshape(-1, 2, j.shape[1])
    e = err.reshape(-1, 2)
    along = np.einsum("ni,nij->nj", e, g)
    along /= np.sqrt(4.+(e*e).sum(1))[:, None]
    return j.T @ j - along.T @ along


def _fit(k, rays, points):
    state, rot = _seed(rays)
    current = _project(state, rot, k, points)
    _need(current is not None, "invalid_seed")
    damping = 1.e-3
    for _ in range(36):
        cost, residual, j, grad, _, _ = current
        scale = np.maximum((j*j).sum(0), 1.e-18)
        h = _normal(j, residual)
        scaled = np.max(abs(grad)/np.sqrt(scale))
        if scaled < 1.e-7:
            return state, rot, current
        step = np.linalg.solve(h+damping*np.diag(scale), -grad)
        trial = None
        if max(abs(step[:3])) < 2.:
            r = cv.Rodrigues(step[6:])[0] @ rot
            trial = _project(state+step[:6], r, k, points)
        if trial is not None and trial[0] < cost:
            state, rot, current = state+step[:6], r, trial
            damping = max(1.e-9, damping*.25)
        elif scaled < 1.e-5 and trial is not None and abs(trial[0]-cost) <= 16.*np.spacing(cost):
            # With noisy data, loss roundoff can precede the stronger
            # convergence target. Stay within the original stationary bound.
            return state, rot, current
        else:
            damping *= 8.
    raise ValueError("unstable_fit")


def _measure(points, cal):
    _need(points.shape == (2, 6, 2) and np.isfinite(points).all(), "invalid_vertices")
    edges = np.roll(points, -1, axis=1)-points
    cross = edges[:, :, 0]*np.roll(edges[:, :, 1], -1, axis=1) - \
        edges[:, :, 1]*np.roll(edges[:, :, 0], -1, axis=1)
    _need((cross > 0.).all(), "nonconvex_outline")
    k, rays = _rays(points, cal)
    state, rot, (_, err, j, _, centers, lengths) = _fit(k, rays, points)
    toward = -centers @ rot
    _need(state[5] > 0. and (toward*[-1., -1., 1.] > .5*lengths).all(),
          "hidden_panel")
    rms = float(np.sqrt(np.sum(err**2)/12.))
    span = float(np.ptp(points, axis=1).max())
    _need(rms <= max(3., .03*span) and np.linalg.norm(err, axis=2).max() <= max(6., .06*span),
          "incompatible_outlines")
    # Count each eye and adjacent line intersections conservatively: a 1 px
    # noise floor and up to four correlated copies. This is a local shape
    # sensitivity, not a certified error distribution. Invert the FULL normal
    # matrix before selecting the two log ratios to marginalize all nuisances.
    sigma = max(1., np.sqrt(np.sum(err**2)/(24-9)))
    sides = points[:, [5, 3]]-points[:, [0, 2]]
    base = points[:, 4:5]-points[:, [0, 2]]
    width = abs(sides[..., 0]*base[..., 1]-sides[..., 1]*base[..., 0])/np.linalg.norm(sides, axis=2)
    _need(min(width.min(), np.linalg.norm(sides, axis=2).min()) > 6.*sigma,
          "unresolved_panel")
    _, s, vt = np.linalg.svd(j, full_matrices=False)
    _need(s[-1] > s[0]*1.e-9, "degenerate_fit")
    response = vt[:, :2]*(2.*sigma/s[:, None])
    cov = response.T @ response
    _need(np.linalg.eigvalsh(cov)[-1] <= _SIGMA_MAX**2, "weak_shape")
    return dict(**_FLAGS, status="observed", reason="resolved_shape",
                ratios=np.exp(state[:2]).tolist(), log_cov=cov.tolist(), rms_px=rms)


def estimate(left, right, cal):
    """Use only the six measured points per eye and P1/P2. Return no range."""
    why = "invalid_geometry"
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            return _measure(np.array([left, right], float), cal)
    except ValueError as exc:
        if len(exc.args) == 1 and isinstance(exc.args[0], str) and exc.args[0].isidentifier():
            why = exc.args[0]
    except (TypeError, KeyError, IndexError, OverflowError, FloatingPointError, np.linalg.LinAlgError, cv.error):
        pass
    return dict(**_FLAGS, status="insufficient", reason=why, ratios=None, log_cov=None, rms_px=None)


def _ordered(item, face):
    _need(type(face) in (int, np.int32, np.int64) and face in (0, 1), "invalid_face")
    _need(item["status"] == "observed", "missing_observation")
    ratios, cov = np.asarray(item["ratios"], float), np.asarray(item["log_cov"], float)
    _need(ratios.shape == (2,) and cov.shape == (2, 2) and np.isfinite(ratios).all()
          and np.isfinite(cov).all() and (ratios > 0.).all() and np.allclose(cov, cov.T),
          "invalid_observation")
    lo, hi = np.linalg.eigvalsh(cov)
    _need(0. < lo <= hi <= _SIGMA_MAX**2, "weak_shape")
    order = [face, 1-face]
    return np.log(ratios[order]), cov[np.ix_(order, order)]


def compare(first, second, faces):
    """Order both ratios by the printed panel. Never choose the easier swap."""
    out = dict(**_FLAGS, status="inconclusive", reason="missing_or_weak_shape",
               veto=False, mahalanobis2=None)
    try:
        a, b = faces
        x, cx = _ordered(first, a)
        y, cy = _ordered(second, b)
        delta = x-y
        d2 = float(delta @ np.linalg.solve(cx+cy, delta))
        _need(np.isfinite(d2) and d2 >= 0., "invalid_separation")
    except (ValueError, KeyError, TypeError, OverflowError, FloatingPointError, np.linalg.LinAlgError):
        return out
    # Two-coordinate separation bands; no claim of a calibrated probability.
    out.update(mahalanobis2=d2, reason="borderline_difference")
    if d2 > 13.82:
        out.update(status="conflict", reason="different_proportions", veto=True)
    elif d2 <= 5.99:
        out.update(status="no_conflict", reason="compatible_proportions")
    return out
