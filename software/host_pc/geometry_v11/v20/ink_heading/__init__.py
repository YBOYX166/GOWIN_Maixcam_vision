"""Two upright walls, unknown translations, ranges and printed patch size.

Estimate rotation about each measured up vector from native matched pixels.
The output is an optical diagnostic only. It neither changes a cuboid nor
establishes that two identical prints belong to the same physical object.
"""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, repr=False)
class View:
    """Corresponding Nx2 pixels, per-eye fx/fy/cx/cy, measured up, seed normal.

    Both directions are in this view's camera coordinates. Up must use a
    common physical convention. Either sign of the initial wall normal is
    accepted. Input order specifies the correspondence, not an ink axis.
    """
    xy: np.ndarray
    cam: dict
    up: np.ndarray
    normal: np.ndarray


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _unit(x):
    x = np.asarray(x, dtype=float)
    _require(x.shape == (3,) and np.isfinite(x).all(), "invalid_direction")
    length = np.linalg.norm(x)
    _require(np.isfinite(length) and length > 1.e-10, "zero_direction")
    return x/length


@dataclass(frozen=True, repr=False)
class _Rays:
    xy: np.ndarray
    focal: np.ndarray
    center: np.ndarray
    rays: np.ndarray
    up: np.ndarray
    normal: np.ndarray
    tangent: np.ndarray

    def subset(self, mask):
        return _Rays(self.xy[mask], self.focal, self.center, self.rays[mask],
                     self.up, self.normal, self.tangent)


def _read(view):
    xy = np.asarray(view.xy, dtype=float)
    _require(xy.ndim == 2 and xy.shape[1] == 2 and len(xy) >= 4
             and np.isfinite(xy).all(), "invalid_correspondences")
    try:
        camera = np.array([view.cam[k] for k in ("fx", "fy", "cx", "cy")], dtype=float)
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        raise ValueError("invalid_intrinsics") from exc
    _require(camera.shape == (4,) and np.isfinite(camera).all()
             and (camera[:2] > 0.).all(), "invalid_intrinsics")
    focal, center = camera[:2], camera[2:]
    rays = np.column_stack(((xy-center)/focal, np.ones(len(xy))))
    up, seed = _unit(view.up), _unit(view.normal)
    normal = _unit(seed-up*(seed @ up))
    # Canonical signs use a positive distance from this optical centre.
    if np.mean(rays @ normal) < 0.:
        normal = -normal
    return _Rays(xy, focal, center, rays, up, normal, np.cross(up, normal))


def _pair(first, second):
    a, b = _read(first), _read(second)
    _require(a.xy.shape == b.xy.shape, "unpaired_points")
    return a, b


def _coordinates(view, angle):
    c, s = np.cos(angle), np.sin(angle)
    n = c*view.normal+s*view.tangent
    u = -s*view.normal+c*view.tangent
    z = view.rays @ n
    _require(z.min() > 1.e-6, "grazing_or_behind_wall")
    axes = np.stack((u, view.up))
    xy = (view.rays @ axes.T)/z[:, None]
    # n'=u, u'=-n. The constant -1 disappears upon centring.
    derivative = -xy[:, :1]*xy
    derivative[:, 0] -= 1.
    return xy, derivative, axes, n, z


@dataclass(frozen=True, repr=False)
class _Patch:
    center: np.ndarray
    length: float
    unit: np.ndarray
    change: np.ndarray


def _normalize(view, angle):
    xy, dy, *_ = _coordinates(view, angle)
    center = xy.mean(axis=0)
    y = (xy-center).ravel()
    length = np.linalg.norm(y)
    _require(length > 1.e-10, "collapsed_print")
    unit = y/length
    delta = (dy-dy.mean(axis=0)).ravel()
    return _Patch(center, length, unit, (delta-unit*(unit @ delta))/length)


def _linearize(a, b, angles):
    x, y = _normalize(a, angles[0]), _normalize(b, angles[1])
    rho = x.unit @ y.unit
    _require(rho > 0., "nonpositive_scale_or_reversed_up")
    # Eliminate both translations by centring, then analytically minimize
    # each directional relative squared error over its positive scale.
    # lambda_ab = rho*length_b/length_a. Both profiled costs equal 1-rho^2.
    # This residual has that exact cost and changes sign on exchanging views.
    alpha = np.sqrt(.5*(1.+rho))
    diff = x.unit-y.unit
    drho = np.array([x.change @ y.unit, x.unit @ y.change])
    jac = alpha*np.column_stack((x.change, -y.change)) + np.outer(diff, drho/(4.*alpha))
    return alpha*diff, jac, (x, y), rho


def linearize(first, second, angles_rad=(0., 0.)):
    """Profiled dimensionless residual and its two analytic per-radian columns."""
    angles = np.asarray(angles_rad, dtype=float)
    _require(angles.shape == (2,) and np.isfinite(angles).all(), "invalid_angles")
    return _linearize(*_pair(first, second), angles)[:2]


def _solve(a, b):
    # No regularizer toward the seed. Reject singular stationary solutions,
    # including an exactly repeated exposure with zero registration error.
    angles = np.zeros(2)
    state = _linearize(a, b, angles)
    for _ in range(32):
        r, jac = state[:2]
        step = np.linalg.lstsq(jac, -r, rcond=None)[0]
        if np.linalg.norm(step) < 1.e-10:
            break
        step /= max(1., np.max(abs(step))/.25)
        for _ in range(18):
            try:
                trial = _linearize(a, b, angles+step)
            except ValueError:
                trial = None
            if trial is not None and trial[0] @ trial[0] < r @ r:
                angles += step
                state = trial
                break
            step *= .5
        else:
            _require(np.max(abs(jac.T @ r)) < 1.e-9, "heading_did_not_converge")
            break
    else:
        raise ValueError("heading_did_not_converge")
    s = np.linalg.svd(state[1], compute_uv=False)
    _require(s[1] > 1.e-9*max(1., s[0]), "rank_deficient_heading")
    return angles, state, float(s[0]/s[1])


def _pixel_jac(view, xy, axes, n, z):
    return (axes[:, :2]-xy[:, :, None]*n[:2])/z[:, None, None]/view.focal


def _covariance(views, angles, state, sigma):
    """Propagate four independent coordinate errors per link, without a 2N² array.

    Apply the transpose of each centring/normalization Jacobian to the
    two rows of the least-squares sensitivity. Angles are in radians.
    """
    _, jac, patches, rho = state
    alpha = np.sqrt(.5*(1.+rho))
    influence = np.linalg.pinv(jac)
    scale = influence @ (patches[0].unit-patches[1].unit)/(4.*alpha)
    cov = np.zeros((2, 2))
    for k, view in enumerate(views):
        patch = patches[k]
        d = (1.-2.*k)*alpha*influence + np.outer(scale, patches[1-k].unit)
        d = (d-np.outer(d @ patch.unit, patch.unit))/patch.length
        d = d.reshape(2, -1, 2)
        d = d-d.mean(axis=1, keepdims=True)
        xy, _, axes, n, z = _coordinates(view, angles[k])
        rows = np.einsum("nik,ani->ank", _pixel_jac(view, xy, axes, n, z), d)
        rows = rows.reshape(2, -1)
        cov += rows @ rows.T
    return cov*sigma**2


def _predict(src, dst, angles, a, b, rho, sigma):
    """Transfer withheld sites with training-only centres and scale."""
    xy, _, axes, n, z = _coordinates(src, angles[0])
    jac = _pixel_jac(src, xy, axes, n, z)
    _, _, target_axes, normal, _ = _coordinates(dst, angles[1])
    scale = rho*b.length/a.length
    world = (b.center+scale*(xy-a.center)) @ target_axes + normal
    _require(world[:, 2].min() > 1.e-6, "invalid_held_projection")
    uv = world[:, :2]/world[:, 2:]
    err = uv*dst.focal+dst.center-dst.xy
    project = (target_axes[:, :2].T-uv[:, :, None]*target_axes[:, 2])
    transfer = (project*dst.focal[:, None]/world[:, 2, None, None]) @ (scale*jac)
    # Both source and target localizations have pixel noise. A narrow wall
    # can greatly amplify one direction even with correct correspondences.
    cov = np.eye(2) + transfer @ transfer.transpose(0, 2, 1)
    white = np.linalg.solve(np.linalg.cholesky(cov), err[:, :, None])[:, :, 0]/sigma
    return np.linalg.norm(err, axis=1), np.linalg.norm(white, axis=1)


def _quadrants(view, sigma):
    xy = view.xy
    _require(len(np.unique(xy, axis=0)) == len(xy), "repeated_pixel")
    spread = np.linalg.svd(xy-xy.mean(axis=0), compute_uv=False)
    _require(spread[1] > 3.*sigma*np.sqrt(len(xy)), "collinear_or_small_print")
    side = xy >= np.median(xy, axis=0)
    blocks = side[:, 0].astype(int) + 2*side[:, 1]
    _require(np.bincount(blocks, minlength=4).min() >= 3, "insufficient_spatial_blocks")
    return blocks


def _held(views, partitions, sigma):
    """Four omitted regions in each image. Each fit restarts from the input."""
    worst, px90, peak = 0., 0., 0.
    jackknife = np.zeros(2)
    for blocks in partitions:
        samples = []
        for i in range(4):
            train = tuple(v.subset(blocks != i) for v in views)
            test = tuple(v.subset(blocks == i) for v in views)
            angles, (_, _, patches, rho), _ = _solve(*train)
            samples.append(angles)
            for direction in (1, -1):
                px, z = _predict(*test[::direction], angles[::direction],
                                 *patches[::direction], rho, sigma)
                worst = max(worst, float(np.percentile(z, 90)))
                peak = max(peak, float(z.max()))
                px90 = max(px90, float(np.percentile(px, 90)))
                _require(worst <= 4. and peak <= 6., "held_print_mismatch")
        values = np.array(samples)
        variance = .75*np.sum((values-values.mean(axis=0))**2, axis=0)
        jackknife = np.maximum(jackknife, np.sqrt(variance))
    return jackknife, px90, worst, peak


def estimate(first, second, *, sigma_px=.25, max_sigma_deg=5.):
    """Return a JSON-safe, non-metric diagnostic or raise ValueError.

    sigma_px is the assumed one-coordinate localization SD in each native
    image. The linearized uncertainty conditions on both up vectors and
    intrinsics. The larger of it and two four-region jackknife estimates is
    reported per stop. Five degrees is a gross observability guard only.
    Positive corrections are right-handed about the supplied up direction.
    """
    _require(np.isfinite([sigma_px, max_sigma_deg]).all() and sigma_px > 0.
             and 0. < max_sigma_deg < 90., "invalid_uncertainty")
    views = _pair(first, second)
    _require(len(views[0].xy) >= 16, "too_few_matches")
    partitions = tuple(_quadrants(v, sigma_px) for v in views)
    angles, state, cond = _solve(*views)
    cov = _covariance(views, angles, state, sigma_px)
    propagated = np.sqrt(np.diag(cov))
    _require(np.max(np.degrees(propagated)) <= max_sigma_deg, "weak_heading_precision")
    blocks, px90, z90, peak = _held(views, partitions, sigma_px)
    spread = np.maximum(propagated, blocks)
    _require(np.max(np.degrees(spread)) <= max_sigma_deg, "unstable_spatial_heading")
    normals, sensitivity = [], []
    for view, angle, sd in zip(views, angles, spread, strict=True):
        _, _, axes, normal, _ = _coordinates(view, angle)
        ray = view.rays.mean(axis=0)
        normals.append(normal.tolist())
        # First-order relative span sensitivity to uncertain foreshortening.
        sensitivity.append(float(100.*abs((ray @ axes[0])/(ray @ normal))*sd))
    return dict(matches=len(views[0].xy), normal_xyz=normals, delta_deg=np.degrees(angles).tolist(),
                sigma_px=float(sigma_px), propagated_deg=np.degrees(propagated).tolist(),
                jackknife_deg=np.degrees(blocks).tolist(), sigma_deg=np.degrees(spread).tolist(),
                foreshortening_pct=sensitivity, condition=cond, held_fits=8,
                worst_held_p90_px=px90, worst_held_p90_sigma=z90, worst_held_sigma=peak,
                advisory_only=True, identity_verified=False, metric_authorized=False,
                accuracy_verified=False)
