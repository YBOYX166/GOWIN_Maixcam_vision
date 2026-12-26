"""Pose from two independently observed adjacent-wall graphs.

Six measured vertices, two visible faces, one shared crease. Three line
pencils establish attitude before solving any length. The local support
plane and FPGA Q6 are the only metric observations besides the baseline.
"""
from dataclasses import dataclass

import cv2
import numpy as np
from scipy.optimize import least_squares

from geometry_v11 import measure
from geometry_v11.joint import lines
from geometry_v11.optics import projective as pg
from geometry_v11.panels import need
from ridgefit_graph import PAIRS, FAMILY

COORD = np.array([[0.,0.,0.], [1.,0.,0.], [0.,1.,0.], [1.,1.,0.], [0.,0.,1.], [1.,0.,1.]])
WALL = {1:[0,1,5,4], 2:[0,1,3,2]}


def optical(cam, eye):
    f = np.array([cam["fx"], cam["fy"]])
    shift = np.array([cam["cx"]-eye*cam["d_cx"], cam["cy"]])
    origin = np.array([eye*cam["baseline_mm"], 0., 0.])
    return f, shift, origin


def orient(v, w, h, angle):
    c, s = np.cos(angle), np.sin(angle)
    basis = np.empty((3, 3))
    basis[h] = np.cross(v, w)
    basis[np.arange(3) != h] = np.array([v*c+w*s, w*c-v*s])
    return basis


def pencils(stereo, cam, up):
    """Estimate three directions from K-transformed observed planes.

    Test all three possible labels of gravity. Projected orientation
    residuals are scored in endpoint pixels, never in degrees alone.
    """
    v = np.array([1., 0., 0.])
    v -= up*(v@up)
    v /= np.linalg.norm(v)
    w = np.cross(up, v)
    normals, centers, spreads, group = [], [], [], []
    for i, ladder in enumerate(stereo):
        f, c, _ = optical(cam, i)
        for stroke, k in zip(ladder.lines, FAMILY, strict=True):
            if stroke is None:
                continue
            a, b, constant = stroke.line
            n = [f[0]*a, f[1]*b, np.array([a, b])@c+constant]
            normals.append(n)
            centers.append((stroke.ends.mean(0)-c)/f)
            spreads.append(np.sqrt(stroke.covariance[1, 1])/stroke.length)
            group.append(k)
    eq, mid, sigma, key = map(np.asarray, (normals, centers, spreads, group))
    need(np.bincount(key, minlength=3).min() >= 2, "missing_pencil")
    choices = []
    for h in range(3):
        first = orient(v, w, h, 0.)
        second = orient(v, w, h, np.pi/2.)
        terms = np.stack([np.sum(eq*basis[key], 1) for basis in (first, second)], 1)
        terms[key == h] = 0.
        weights = 1./(sigma*f.mean())
        for _ in range(5):
            matrix = weights[:, None]*terms
            _, singular, vt = np.linalg.svd(matrix, full_matrices=False)
            angle = np.arctan2(*vt[-1, ::-1])
            axes = orient(v, w, h, angle)
            projected = (axes[key, :2]-mid*axes[key, 2:])*f
            spread = np.linalg.norm(projected, axis=1)*sigma
            residual = np.sum(eq*axes[key], 1)/np.maximum(1.e-8, spread)
            weights = 1./np.maximum(1.e-8, spread)/np.sqrt(np.hypot(1., residual))
        score = np.mean(np.hypot(1., residual)-1.)
        choices.append((float(score), h, angle, float(singular[0])))
    choices.sort()
    score, h, angle, precision = choices[0]
    need(choices[1][0] > score and precision > 0., "unobserved_yaw")
    axes = orient(v, w, h, angle)
    need(np.allclose(axes[h], up), "bad_vertical")
    return v, w, h, angle, dict(direction_loss=score, next_direction_loss=choices[1][0],
                               yaw_sensitivity_rad=1./precision, families=np.bincount(key))


def surface(ev, stereo, cam, indices, axis):
    layers = []
    for obs in stereo:
        silhouette = np.zeros((480, 640), np.uint8)
        outline = np.rint(32.*obs.points[indices]).astype("i")
        need(cv2.isContourConvex(outline), "inverted_face")
        cv2.fillConvexPoly(silhouette, outline, 1, shift=5)
        layers.append(cv2.erode(silhouette, np.ones((11, 11), "u1"), borderValue=0).astype(bool))
    q, mask = ev.observed
    y, x = np.nonzero(layers[0] & mask & ev.pairs[1] & ev.pairs[2])
    code = ev.med[:, y, x].astype(float)/64.
    lo = np.floor(x-code).astype(int)
    hi = np.ceil(x-code).astype(int)
    selected = ((lo >= 0) & (hi < 640) & layers[1][y, lo.clip(0, 639)] &
                layers[1][y, hi.clip(0, 639)]).all(0)
    x, y, code = x[selected], y[selected], code[:, selected]-cam["d_cx"]
    need(len(x) >= 3 and code.min() > 0., "missing_face_returns")
    f, c, _ = optical(cam, 0)
    ray = np.column_stack([(x-c[0])/f[0], (y-c[1])/f[1], np.ones(len(x))])
    tile = x//11+640*(y//11)
    fb = f[0]*cam["baseline_mm"]
    wall = fb*(ray@axis)/code[0]
    order = np.lexsort((wall, tile))
    _, offsets, counts = np.unique(tile[order], return_index=True, return_counts=True)
    pick = order[offsets+counts//2][counts >= 3]
    need(len(pick) >= 3, "few_independent_cells")
    if len(pick) > 64:
        pick = pick[np.linspace(0, len(pick)-1, 64).astype(int)]
    return ray[pick], code[:, pick]


def rotation_start(stereo, cam, axes):
    """Initialize unconstrained common corner and three signed lengths by DLT."""
    lhs, rhs = [], []
    for i, obs in enumerate(stereo):
        f, c, origin = optical(cam, i)
        # Six rays from each eye. There is no nominal corner or scale prior.
        eq = np.zeros((6, 2, 3))
        eq[:, 0, 0], eq[:, 1, 1] = f
        eq[:, :, 2] = c-obs.points
        transform = np.concatenate([np.tile(np.eye(3), (6,1,1)), axes.T*COORD[:, None]], -1)
        whitening = np.linalg.inv(np.linalg.cholesky(obs.cov))
        lhs.append((whitening@eq@transform).reshape(-1, 6))
        rhs.append((whitening@eq@origin).ravel())
    fit, _, rank, _ = np.linalg.lstsq(np.vstack(lhs), np.hstack(rhs), rcond=None)
    need(rank == 6 and fit[2] > 0., "unobs_translation")
    return fit


def mad(a):
    return 1.4826*np.median(abs(a-np.median(a)))


@dataclass
class Bundle:
    v: np.ndarray
    w: np.ndarray
    height: int
    cam: dict
    elevation: float
    observations: list
    native: list
    foot: int
    unit: float

    def shape(self, x):
        p, side = x[:3], x[3:6]
        axes = orient(self.v, self.w, self.height, x[6])
        points = p+(COORD*side)@axes
        return p, side, axes, points

    def error(self, x, part=0):
        p, _, axes, pts = self.shape(x)
        uv = lines.projection(pts, self.cam)
        terms = []
        for i, (target, weight) in enumerate(self.observations):
            terms.append((weight@(uv[i]-target)[..., None]).ravel())
        fb = self.cam["fx"]*self.cam["baseline_mm"]
        for k, ray, code, sigma in self.native:
            d = fb*(ray@axes[k])/(axes[k]@p)
            terms.append((d-code[part])/sigma)
        # The measured ground concerns one contact plane. Do not count
        # each bottom vertex as an independent observation of that floor.
        gap = pts[self.foot]@axes[self.height]+self.elevation
        terms.append(np.array([gap/self.unit]))
        return np.hstack(terms)

    def check(self, x, proof):
        p, side, axes, pts = self.shape(x)
        h = self.height
        need(pts[:, 2].min() > 0. and (side[h] < 0.) == bool(self.foot), "wrong_foot")
        for k, _, _, _ in self.native:
            toward = -np.sign(side[k])*axes[k]
            eyes = np.array([[0., 0., 0.], [self.cam["baseline_mm"], 0., 0.]])
            need(((eyes-p)@toward > 0.).all(), "back_facing_wall")
        order = np.r_[h, np.flatnonzero(np.arange(3) != h)]
        pose = pg.Pose(p+.5*side@axes, axes[order], abs(side[order]), self.cam)
        fb = self.cam["fx"]*self.cam["baseline_mm"]
        proof["native_halves"] = []
        for k, ray, code, _ in self.native:
            y = fb*(ray@axes[k])/(axes[k]@p)
            proof["native_halves"].append(np.median(abs(code-y), axis=1))
        proof["end_shift_px"] = max(float(np.linalg.norm(a-q[0], axis=1).max())
                                    for a, q in zip(lines.projection(pts, self.cam),
                                                    self.observations, strict=True))
        return pose


def fit(stereo, chart, ev):
    cam = chart.cam
    v, w, h, angle, proof = pencils(stereo, cam, chart.n)
    axes = orient(v, w, h, angle)
    fit0 = rotation_start(stereo, cam, axes)
    x0 = np.r_[fit0, angle]
    native = []
    for k, ids in WALL.items():
        ray, code = surface(ev, stereo, cam, ids, axes[k])
        # Normalize by a native Q6 code and the measured temporal contrast.
        # Cap a plane's total weight to preserve correlated matching errors.
        temporal = mad(.5*(code[1]-code[2]))
        sigma = max(1./64., temporal)*np.sqrt(len(ray))
        native.append((k, ray, code, sigma))
    observations = [(eye.points, np.linalg.inv(np.linalg.cholesky(eye.cov))) for eye in stereo]
    foot = [1,2,4][h] if x0[3+h] < 0. else 0
    bundle = Bundle(v, w, h, cam, chart.h, observations, native, foot,
                    max(1., x0[2]/cam["fx"]))
    solution = least_squares(bundle.error, x0, method="trf", x_scale="jac", loss="soft_l1",
                             max_nfev=30)
    need(solution.success and np.isfinite(solution.x).all(), "no_convergence")
    jac = solution.jac
    units = np.linalg.norm(jac, axis=0)
    need(units.min() > 0. and np.linalg.matrix_rank(jac/units) == 7, "insufficient_rank")
    cov = np.linalg.inv(jac.T@jac)
    proof["fit_yaw_rad"] = float(np.sqrt(cov[-1, -1]))
    proof["span_log_sensitivity"] = np.sqrt(np.diag(cov)[3:6])/abs(solution.x[3:6])
    proof["end_cost"] = float(solution.cost)
    proof["cells"] = [len(a[1]) for a in native]
    pose = bundle.check(solution.x, proof)
    return pose, proof
