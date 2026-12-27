"""Additional evidence from observed borders. No shared extents or texture fit."""
from dataclasses import dataclass

import cv2
import numpy as np


BITS = ((np.arange(8)[:, None] & np.array([1, 2, 4])) > 0).astype(float)-.5
# The final three tests cancel a common scale change.
RATIOS = np.vstack([np.eye(3), [1., -1., 0.], [1., 0., -1.], [0., 1., -1.]])
TESTS = ("L", "W", "H", "L/W", "L/H", "W/H")


class Unobservable(ValueError):
    pass


def need(ok, reason):
    if not ok:
        raise Unobservable(reason)


def projection(xyz, cam):
    a = np.stack((xyz, xyz-[cam["baseline_mm"], 0., 0.]))
    need(np.isfinite(a).all() and a[:, :, 2].min() > 0., "invalid_points")
    center = [[cam["cx"], cam["cy"]], [cam["cx"]-cam["d_cx"], cam["cy"]]]
    return (a[:, :, :2]/a[:, :, 2:])*[cam["fx"], cam["fy"]] + np.array(center)[:, None]


@dataclass(frozen=True)
class Pose:
    center: np.ndarray
    axes: np.ndarray
    lengths: np.ndarray

    @classmethod
    def read(cls, box, cam):
        p = np.asarray(box["corners"], float)
        need(p.shape == (8, 3) and np.isfinite(p).all(), "invalid_seed")
        a = p[[2, 4, 1]]-p[0]
        sizes = np.linalg.norm(a, axis=1)
        need(min(sizes) > 0., "invalid_size")
        c = p.mean(0)
        expect = ((np.arange(8)[:, None] & [2, 4, 1]) > 0).astype(float)-.5
        need(np.max(abs(c+expect@a-p)) < .02, "non_box")
        u = a/sizes[:, None]
        need(np.max(abs(u@u.T-np.eye(3))) < 1.e-4, "non_orthogonal")
        idx = [1, 0, 2] if sizes[0] < sizes[1] else [0, 1, 2]
        # Horizontal axes point toward near faces. No first-view convention.
        u = u[idx]
        mid = np.array([cam["baseline_mm"]*.5, 0., 0.])
        u[:2] *= np.where(u[:2]@(mid-c) > 0., 1., -1.)[:, None]
        return cls(c, u, sizes[idx])

    def xyz(self):
        return self.center+(BITS*self.lengths)@self.axes

    def modify(self, delta):
        turn = cv2.Rodrigues(delta[3:6])[0]
        return Pose(self.center+self.lengths[2]*delta[:3],
                    self.axes@turn.T, self.lengths*np.exp(delta[6:]))

    def visible(self, cam):
        eyes = np.array([[0., 0., 0.], [cam["baseline_mm"], 0., 0.]])
        d = (eyes-self.center)@self.axes.T - .5*self.lengths
        need(np.min(d[:, :2]) > 0., "hidden_wall")
        return bool(np.min(d[:, 2]) > 0.)

    def panel(self, axis):
        b, t = 1 << axis, 1 << (1-axis)
        if self.axes[1-axis]@np.cross(self.axes[2], self.axes[axis]) > 0.:
            return [b+4, b+4+t, b+t, b]
        return [b+4+t, b+4, b, b+t]


def trace(img, segment):
    """Fit one signed step to a long portion of one independent edge."""
    a, b = segment
    vec = b-a
    width = np.linalg.norm(vec)
    if width < 12.:
        return None
    n = vec[[1, 0]]*[-1., 1.]/width
    t = np.linspace(-.4, .4, 29)
    d = np.arange(-6., 6.1, .5)
    uv = (a+b)/2. + t[:, None, None]*vec + d[:, None]*n
    values = cv2.remap(img, uv.astype(np.float32), None, cv2.INTER_LINEAR,
                       borderMode=cv2.BORDER_REPLICATE).astype(float)
    signal = values[:, 4:]-values[:, :-4]
    x = d[2:-2]
    center, slope = np.meshgrid(np.arange(-3., 3.1, .5), np.arange(-4., 4.1, 1.))
    q = center.ravel()[:, None]+slope.ravel()[:, None]*t
    k = np.rint((q-x[0])*2.).astype(int).clip(0, len(x)-1)
    vote = np.clip(signal[np.arange(len(t)), k]/25., -1., 1.).mean(1)
    best = abs(vote).argmax()
    if abs(vote[best]) < .40:
        return None
    alternative = abs(center.ravel()-center.ravel()[best]) >= 2.5
    if np.max(abs(vote[alternative])) > .91*abs(vote[best]):
        return None
    step = np.maximum(0., np.sign(vote[best])*np.diff(values, axis=1))
    at = .5*(d[:-1]+d[1:])
    step *= abs(at-q[best, :, None]) < 2.
    shift = (step@at)/np.maximum(1., step.sum(1))
    valid = step.sum(1) >= 10.
    if valid.sum() < 15:
        return None
    design = np.column_stack((np.ones_like(t), t))
    weight = valid.astype(float)
    for _ in range(4):
        beta = np.linalg.solve((design.T*weight)@design, (design.T*weight)@shift)
        error = abs(design@beta-shift)
        weight = valid/np.maximum(1., error/.25)
    hit = valid & (error < .60)
    noise = float(np.median(error[valid]))
    if hit.sum() < 15 or np.ptp(t[hit]) < .5 or noise > .40:
        return None
    ends = segment+(beta[0]+beta[1]*np.array([-.5, .5]))[:, None]*n
    line = np.cross(np.r_[ends[0], 1.], np.r_[ends[1], 1.])
    return line/np.linalg.norm(line[:2]), max(.45, 3.*noise)


def lines_at(pose, cam, eyes):
    cap = pose.visible(cam)
    uv = projection(pose.xyz(), cam)
    limit = np.array([cam["width"], cam["height"]])
    need((uv >= 5.).all() and (uv < limit-5.).all(), "incomplete_seed")
    # Two side faces, with one shared vertical and an optional roof.
    edges = [(1, 5), (2, 6), (3, 7), (1, 3), (2, 3), (5, 7), (6, 7)]
    if cap:
        edges += [(4, 5), (4, 6)]
    records = []
    for i, j in edges:
        pair = [trace(img, uv[e, [i, j]]) for e, img in enumerate(eyes)]
        if any(v is None for v in pair):
            continue
        for e, (line, sigma) in enumerate(pair):
            records.extend((e, point, *line, sigma) for point in (i, j))
    need(len(records) >= 20, "weak_edge_support")
    eye, k, a, b, c, sigma = np.asarray(records).T
    return eye.astype(int), k.astype(int), np.column_stack([a, b]), c, sigma


def system(pose, cam, obs):
    eye, k, m, b, eps = obs
    xyz = pose.xyz()
    x = xyz[k] - np.column_stack([cam["baseline_mm"]*eye, np.zeros((len(k), 2))])
    need(x[:, 2].min() > 0., "behind_camera")
    uv = projection(xyz, cam)[eye, k]
    r = np.sum(m*uv, axis=1)+b
    # Endpoint-to-line derivative w.r.t. centre/H, rotation, log lengths.
    g = m*[cam["fx"], cam["fy"]]/x[:, 2, None]
    depth = -np.sum(g*x[:, :2], axis=1)/x[:, 2]
    g = np.column_stack([g, depth])
    jac = np.column_stack([g*pose.lengths[2], np.cross(xyz[k]-pose.center, g),
                           (g@pose.axes.T)*BITS[k]*pose.lengths])
    return r, jac, eps


@dataclass(frozen=True)
class Ruler:
    pose: Pose
    value: np.ndarray
    guard: np.ndarray
    supported: int
    residual: float
    observations: tuple


def estimate(box, cam, eyes):
    """Independent stereo fit. No shared centre, yaw, Q6 interpolation or extents."""
    start = pose = Pose.read(box, cam)
    obs = lines_at(pose, cam, eyes)
    for _ in range(9):
        r, jac, eps = system(pose, cam, obs)
        w = 1./eps/np.sqrt(np.maximum(1., abs(r)/eps))
        delta, _, rank, _ = np.linalg.lstsq(jac*w[:, None], -r*w, rcond=1.e-8)
        need(rank == 9, "unobservable_scale")
        if np.max(abs(delta)) < 1.e-7:
            break
        need(np.max(abs(delta[3:])) < .25, "edge_basin_lost")
        pose = pose.modify(delta)
    pose.visible(cam)
    displacement = projection(start.xyz(), cam)-projection(pose.xyz(), cam)
    need(np.linalg.norm(displacement, axis=2).max() <= 6., "edge_basin_lost")
    r, jac, eps = system(pose, cam, obs)
    need(np.median(abs(r)/eps) <= 1. and np.max(abs(r)/eps) < 3., "edge_fit_conflict")
    jac = jac/eps[:, None]
    norm = np.linalg.norm(jac, axis=0)
    need(norm.min() > 0. and np.linalg.cond(jac/norm) < 2.e3, "unobservable_scale")
    # For bounded normal perturbations e and fitted residual r, the linear
    # witness for a is |a J+| @ (e+|r|). Correlated edge errors do not earn
    # any sqrt(N) discount. This is a sensitivity test, not a confidence CI.
    witness = RATIOS@np.linalg.pinv(jac)[6:]
    bound = 1.25*abs(witness)@(1.+abs(r)/eps)
    need(np.isfinite(bound).all(), "invalid_sensitivity")
    return Ruler(pose, RATIOS@np.log(pose.lengths), bound,
                 len(r)//4, float(np.median(abs(r))), obs)
