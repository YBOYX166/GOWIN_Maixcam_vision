"""Constrained direct photometric alternative to the free nine-DOF fit.

Only a single scale multiplying *all* left camera coordinates is observable
here. It leaves the left projection, ratios, tilt and yaw exactly fixed.
In particular a textured front cannot change the extent of an unobserved
back wall independently. One common residual epipolar y shift is profiled
out, never converted to metric scale.

No depth or size is learned. The existing certified source synchronises
all eight exposures and verifies that their optical grids match.
"""
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np

from geometry_v11 import measure
from geometry_v11.joint import bundle, current, lines
from geometry_v11.optics import projective as pg
from geometry_v11.panels import need
from geometry_v11.quality import visibility, solid_evidence
from geometry_v11.v19 import acquire

# The development harness hashes duel_cs*.py, pin the shared address-grid
# sampler separately. Its unconstrained solution is never called.
import duel_c as grid
_PIN = "5996b0d7a25676a93fb3714787cd60055b677e9f7922462449944cb8b2de583a"
need(sha256(Path(grid.__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest() == _PIN,
     "address sampler changed")


def _basis(t):
    # Catmull-Rom interpolant. The derivative is of the same interpolant,
    # including fractional phase. Do not mix a Sobel table with cubic samples.
    t2 = t*t
    t3 = t2*t
    w = np.stack([-.5*t+t2-.5*t3, 1.-2.5*t2+1.5*t3,
                  .5*t+2.*t2-1.5*t3, -.5*t2+.5*t3], axis=-1)
    g = np.stack([-.5+2.*t-1.5*t2, -5.*t+4.5*t2,
                  .5+4.*t-4.5*t2, -t+1.5*t2], axis=-1)
    return w, g


def _interp(image, xy):
    need(np.isfinite(xy).all() and (xy >= 1.).all() and
         (xy < np.array(image.shape[::-1])-2.).all(), "raw_footprint")
    x, y = np.moveaxis(xy, -1, 0)
    i, j = x.astype(np.int32), y.astype(np.int32)
    wx, gx = _basis(x-i)
    wy, gy = _basis(y-j)
    offsets = np.arange(-1, 3, dtype=np.int32)
    patch = image[j[..., None, None]+offsets[:, None], i[..., None, None]+offsets]
    row = np.einsum("...ij,...j->...i", patch, wx)
    drow = np.einsum("...ij,...j->...i", patch, gx)
    dot = lambda a, b: np.einsum("...i,...i->...", a, b)
    return dot(row, wy), dot(drow, wy), dot(row, gy)


@dataclass
class _Direction:
    origin: np.ndarray
    basis: np.ndarray
    left: np.ndarray
    right: np.ndarray
    weight: np.ndarray
    centers: np.ndarray

    @classmethod
    def build(cls, frames, patches, pose):
        row, _, m, m2, gx, gy = patches
        _, _, _, d, du, dv = row.T
        cam = pose.cam
        # d' - d = (d - dcx) * (1/scale - 1) for every ray.
        alpha = (d[:, None]-cam["d_cx"]+du[:, None]*grid._DX+dv[:, None]*grid._DY)
        alpha *= pose.center[2]/(cam["fx"]*cam["baseline_mm"])
        alpha = alpha[..., None]
        transform = np.stack([-gx*alpha, gy], axis=-1)
        lhs = grid._sample_luma(frames, "raw_left")
        rhs = grid._sample_luma(frames, "raw_right")
        left, cl = grid._normalize(_interp(lhs, m.astype(float))[0])
        right, cr = grid._normalize(_interp(rhs, m2.astype(float))[0])
        corr = np.mean(left*right, axis=1)
        texture = np.minimum(cl, cr)
        select = (corr > .5) & (texture > 2.)
        weight = (corr*texture/np.hypot(texture, 5.))**2
        need(select.sum() >= 12, "few_bright_patches")
        return cls(m2[select].astype(float), transform[select], left[select],
                   rhs, weight[select], row[select, :2])

    def rows(self, val):
        # Suppress local gain and black level by variable projection.
        xy = self.origin + np.einsum("...ij,j->...i", self.basis, val)
        y, gx, gy = _interp(self.right, xy)
        right, sd = grid._normalize(y)
        deriv = gx[..., None]*self.basis[:, :, 0]+gy[..., None]*self.basis[:, :, 1]
        deriv -= np.mean(deriv, axis=1, keepdims=True)
        deriv -= right[..., None]*np.mean(deriv*right[..., None], axis=1, keepdims=True)
        deriv /= np.maximum(.05, sd[:, None, None])
        err = right-self.left
        smooth = np.sqrt(1.+(err/.35)**2)
        loss = .35**2*np.mean(smooth-1., axis=1)
        # One robust vote per 7x7 cell, not 49 independent correspondences.
        norm = np.hypot(1., loss/.06)
        w = (self.weight/norm)[:, None]/(smooth*err.shape[1])
        jtw = np.swapaxes(deriv*w[..., None], 1, 2)
        return jtw @ deriv, np.einsum("ijk,ik->ij", jtw, err), self.weight*(norm-1.)

    def solve(self):
        state = np.zeros(2)
        for _ in range(6):
            h, b, _ = self.rows(state)
            step = -np.linalg.solve(h.sum(0)+1.e-7*np.eye(2), b.sum(0))
            state += step
            need(np.isfinite(state).all() and np.max(abs(state)) < .7, "warp_outside")
            if np.linalg.norm(step) < .0001:
                break
        h, b, _ = self.rows(state)
        # Profile out common image-height residual. Require scale information
        # spread over different regions, not a single vertical print stroke.
        total = h.sum(0)
        v = np.array([1., -total[0, 1]/max(1.e-9, total[1, 1])])
        weights = np.maximum(0., (h@v)@v)
        info = weights.sum()
        need(info > .1, "no_scale_information")
        distribution = weights/info
        neff = 1./np.sum(distribution**2)
        center = distribution @ self.centers
        spread = (self.centers-center)*np.sqrt(distribution)[:, None]
        extent = np.sqrt(np.maximum(0., np.linalg.eigvalsh(spread.T@spread)))
        need(neff >= 8 and extent.min() > 5., "concentrated_texture")
        # Sandwich covariance with independent support units. The absolute
        # floor accounts for interpolation/camera phase shared by all cells.
        sigma = float(np.hypot(.018, np.linalg.norm(b@v)/info))
        return state, sigma, neff


def _infer(frames, cam, maps, initial, baseline, info):
    need(initial is not None and baseline is not None, "no_metric_anchor")
    need(len(frames) == 8 and initial.evidence is baseline.evidence and
         initial.chart is baseline.chart and initial.chart.cam == cam and
         initial.trace.get("floor_observed", False), "anchor_mismatch")
    seed = pg.Pose.read(baseline.proposal["corners"], cam)
    points = seed.points()
    patches = grid._map_patches(seed, maps)
    halves = [_Direction.build(part, patches, seed) for part in (frames[:4], frames[4:])]
    values = [part.solve() for part in halves]
    states = np.array([s for s, _, _ in values])
    sigma = np.array([s for _, s, _ in values])
    info.update(dd=states[:, 0].tolist(), dv=states[:, 1].tolist(),
                sigma=sigma.tolist(), effective=[x[2] for x in values])
    need(np.all(np.abs(states[0]-states[1]) <= [np.hypot(*sigma)*2., .16]),
         "time_disagreement")
    need(states[0, 0]*states[1, 0] > 0. and
         np.all(abs(states[:, 0]) > 1.96*sigma), "weak_scale")
    # Conditional holdout: another half supplies scale. Estimate no new
    # nuisance variable when comparing zero change against that scale.
    gains = []
    for half, other in zip(halves, states[::-1], strict=True):
        before = half.rows(np.array([0., other[1]]))[2].sum()
        after = half.rows(other)[2].sum()
        gains.append(float(before-after))
    info["photo_gains"] = gains
    need(min(gains) > 0., "no_held_gain")
    dd = float(states[:, 0].mean())
    factor = 1./(1.+dd*seed.center[2]/(cam["fx"]*cam["baseline_mm"]))
    info["scale"] = factor
    need(abs(np.log(factor)) < .05, "excessive_scale")
    candidate = points*factor
    ev = initial.evidence
    # Native Q6 must support this alternative in each time half. Signed
    # cross-eye improvement alone does not unlock a change of scale.
    costs = []
    for t in (1, 2):
        q = bundle.quantized_observations(cam, points, ev.med[t], ev.pairs[t])
        need(np.count_nonzero(q.counts) >= 2, "no_paired_depth")
        old = np.median(abs(q.error(points, cam)))
        new = np.median(abs(q.error(candidate, cam)))
        costs.append([float(old), float(new)])
    info["native"] = costs
    need(all(y < min(.28, x+.025) for x, y in costs), "native_conflict")
    plane = initial.chart
    err = abs(candidate[::2].mean(0) @ plane.n + plane.h)
    old = abs(points[::2].mean(0) @ plane.n + plane.h)
    info["gap_mm"] = [float(old), float(err)]
    need(err <= max(old, 2.*np.hypot(2., .004*seed.center[2])), "floor_conflict")
    need(np.array_equal(lines.facing(points, cam), lines.facing(candidate, cam)), "visibility_changed")
    box = measure.geometry(seed.side[[1, 2, 0]]*factor, candidate, cam, seed.center*factor)
    proposed = dict(box, method=baseline.proposal["method"])
    if baseline.zones is not None:
        baseline.zones.disjoint(proposed)
    engine = current.Refit(initial.chart, ev.eyes, *ev.observed, proposed)
    visibility.check(frames, cam, proposed)
    solid_evidence.check(proposed, cam, ev.eyes, ev.observed, refit=engine)
    acquire.half_check({}, ev, engine, review=True)
    return box


def solve(frames, cam, maps, initial, baseline):
    info = {}
    try:
        return _infer(frames, cam, maps, initial, baseline, info), info
    except measure.NUMERIC as exc:
        return {"reason": str(exc)[:88] or "fit_failure"}, info
