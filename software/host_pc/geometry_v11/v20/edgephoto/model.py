"""Rigid upright correction in the plane of the observed ground."""
from dataclasses import dataclass
import numpy as np

from ...joint import lines
from ...optics import projective
from ...panels import need
from .. import upright, wire
from ..registration.faces import Local
from . import optical, strips


class Ground(Local):
    """Translation in the ground tangent, yaw, three material extents."""
    def __init__(self, seed, cam):
        xyz = np.asarray(seed["corners"])
        self.corner = xyz[0]
        self.axes, self.side = lines.basis(xyz)
        self.cam = cam
        n = self.axes[0]
        offset = -self.corner @ n
        need(offset > 0. and n[1] < -.7, "no_support_direction")
        z = self.corner + n*offset
        z /= np.linalg.norm(z)
        self.pitch = self.corner[2]/cam["fx"]
        self.yaw = self.pitch / self.side[1:].max()
        self.translation = self.pitch * np.stack((np.cross(n, z), z*self.corner[2]/offset))

    def pose(self, x):
        a, b = np.cos(x[2]*self.yaw), np.sin(x[2]*self.yaw)
        n, u, v = self.axes
        axes = np.stack((n, a*u+b*v, a*v-b*u))
        side = self.side + self.pitch*x[3:]
        need((side > 1.).all(), "negative_extent")
        origin = self.corner + x[:2] @ self.translation
        pose = projective.Pose(origin + .5*side @ axes, axes, side, self.cam)
        points = pose.points()
        need((points[:, 2] > 0.).all(), "behind_sensor")
        jac = np.empty((8, 3, 6))
        jac[:, :, :2] = self.translation.T
        turn = self.yaw*np.stack((np.zeros(3), axes[2], -axes[1]))
        jac[:, :, 2] = (lines.COEFFICIENTS*side) @ turn
        jac[:, :, 3:] = axes.T * lines.COEFFICIENTS[:, None, :] * self.pitch
        return pose, points, jac, turn


@dataclass(frozen=True, repr=False)
class Wall(Local):
    axis: int
    ray: np.ndarray
    measured: np.ndarray
    weight: np.ndarray

    def evaluate(self, cam, pose, points, jac, turn):
        n = pose.axes[self.axis]
        dn = turn[self.axis]
        # The initial upright solution numbers the common near corner 0.
        distance = points[0] @ n
        need(abs(distance) > 1., "grazing_face")
        fb = cam["fx"]*cam["baseline_mm"]
        q = fb * (self.ray @ n) / distance
        g = n @ jac[0]
        g[2] += points[0] @ dn
        j = -q[:, None]*g
        j[:, 2] += fb * (self.ray @ dn)
        return q - self.measured, j / distance, self.weight, np.full(len(q), .10)


def interior(frames, seed, cam):
    probe, _ = upright.window.support(seed, cam)
    normals = lines.facing(np.asarray(seed["corners"]), cam)
    need(normals[0, 1:].all(), "unexpected_near_corner")
    out = []
    for face in probe.faces:
        if not face.axis:
            continue
        y, x = face.y, face.x
        q, c = (np.stack([f[k][y, x] for f in frames]) for k in ("disp_q", "conf"))
        ok = wire.reliable(q, c)
        mid = np.take_along_axis(np.sort(np.where(ok, q, 65535), axis=0),
                                 ok.sum(0)[None]//2, 0)[0]
        agree = ok & (abs(q.astype(int)-mid) <= 24)
        stable = ((agree.sum(0) >= 5) & (agree[:4].sum(0) >= 2) &
                  (agree[4:].sum(0) >= 2) & (mid < 96*64) & (mid > 0))
        support = stable & (abs(mid/64.-face.expected) <= .75)
        ids = face.cells[support]
        occupancy = np.bincount(ids, minlength=16)
        need(support.sum() >= 12 and np.count_nonzero(occupancy) >= 4, "weak_native_wall")
        obs = mid[support]/64. - cam["d_cx"]
        err = mid[support]/64.-face.expected[support]
        sigma = max(.10, 1.4826*np.median(abs(err-np.median(err))))
        # At most one independent seat per occupied 4x4 surface cell.
        w = 1. / (sigma*np.sqrt(occupancy[ids]))
        rays = np.column_stack(((x[support]-cam["cx"])/cam["fx"],
                                (y[support]-cam["cy"])/cam["fy"], np.ones(len(obs))))
        out.append(Wall(face.axis, rays, obs, w))
    need(len(out) == 2, "need_native_pair")
    return tuple(out)


def displacement(item, edge, uv, j):
    start = uv[:, edge.a]
    vector = uv[:, edge.b] - start
    length = np.linalg.norm(vector, axis=1)
    need(min(length) > 3., "collapsed_projection")
    normal = vector[:, ::-1]*[-1., 1.] / length[:, None]
    # A neighbouring line must use the same positive side as the reference.
    normal *= np.sign((normal*item.edge.normal).sum(1))[:, None]
    delta = item.target-start[:, None]
    t = np.einsum("eij,ej->ei", delta, vector) / length[:, None]**2
    offset = np.einsum("eij,ej->ei", delta, normal)
    ga = np.einsum("eij,ei->ej", j[:, edge.a], normal)
    gb = np.einsum("eij,ei->ej", j[:, edge.b], normal)
    return offset, -(ga[:, None] + t[..., None]*(gb-ga)[:, None])


def block(item, uv, jac):
    edge = item.edge
    e, j = displacement(item, edge, uv, jac)
    if item.blend.any():
        other, dj = displacement(item, edge.other, uv, jac)
        inside = item.blend & (e*other < 0.)
        closer = item.blend & (abs(other) < abs(e))
        e = np.where(closer, other, e)
        j = np.where(closer[..., None], dj, j)
        e[inside] = 0.
        j[inside] = 0.
    # Independent agreement over the complete length, capped per physical edge.
    sigma = .20 if edge.outer else .33
    if not ((edge.a | edge.b) & 1):
        sigma = .40  # The contact edge may include a cast shadow.
        if edge.outer and item.positive:
            # A dark-to-light lower edge also fits an unknown cast shadow
            # extending outwards across the support. In calibrated pinhole
            # geometry its projection is a line through the same vanishing
            # point. Marginalize one nonnegative displacement per eye.
            # At fixed target pixels a line rotates about its vanishing
            # point, hence normal offsets are proportional to 1/Z(t).
            t = item.fraction
            ramp = edge.depth.mean()/((1.-t)*edge.depth[0]+t*edge.depth[1])
            g = ramp*item.quality
            shift = (e @ g)/(ramp @ g)
            use = shift > 0.
            e[use] -= shift[use, None]*ramp
            derivative = np.einsum("eij,i->ej", j, g)/(ramp @ g)
            j[use] -= derivative[use, None]*ramp[:, None]
    weight = np.sqrt(item.quality * min(1., 4./len(item.quality)))/sigma
    return e.ravel(), j.reshape(-1, 6), np.tile(weight, 2), np.full(e.size, .40)


def objective(geom, walls, observations, x):
    pose, pts, grad, turn = geom.pose(x)
    uv, duv = projective.optical(pose.cam, pts, grad)
    terms = [block(obs, uv, duv) for obs in observations]
    terms.extend(w.evaluate(pose.cam, pose, pts, grad, turn) for w in walls)
    err, jac, weight, scale = (np.concatenate(a) for a in zip(*terms, strict=True))
    c = np.hypot(1., err/scale)
    cost = np.sum((scale*weight)**2 * (c-1.))
    J = jac.T * (weight**2 / c)
    return float(cost), J @ jac, J @ err


def fit(geom, walls, observations, detail):
    x = np.zeros(6)
    value = objective(geom, walls, observations, x)
    detail["before"] = value[0]
    for _ in range(14):
        old, h, g = value
        scale = np.sqrt(np.diag(h))
        need(scale.min() > 1.e-5 and np.linalg.cond(h / scale[:, None] / scale) < 1.e6,
             "underdetermined_edges")
        direction = np.linalg.solve(h, -g)
        if max(abs(direction)) < 1.e-4:
            break
        direction /= max(1., max(abs(direction))/2.)
        for alpha in (1., .5, .25, .125):
            trial = x + alpha * direction
            new = objective(geom, walls, observations, trial)
            if new[0] < old:
                x, value = trial, new
                break
        else:
            break
    detail["after"] = value[0]
    need(value[0] < detail["before"], "no_improvement")
    detail["conditional_sigma_px"] = np.sqrt(np.diag(np.linalg.inv(value[1])))[3:].tolist()
    return geom.pose(x)[0]
