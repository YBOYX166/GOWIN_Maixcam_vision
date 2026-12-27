"""VGA contact geometry in the calibrated left-camera frame.

Only H and both print-ordered base spans can be shared. Each visit
retains an independent floor chart, camera height, translation and yaw.
"""
from dataclasses import dataclass

import numpy as np

from ...optics import projective as geo
from ...panels import need
from ... import measure
from ..metric_views import angular, metre
from ..registration import photometry
from ..registration.faces import Local


def unit(vector):
    size = np.linalg.norm(vector)
    need(size > 1.e-6, "unresolved_axis")
    return vector / size


def regional_precision(pose, obs):
    """Bin rays in the original material coordinates of each visible face.

    The VGA reader has already sampled one Q6 code per 7x7 tile. Do not
    change any code or discard any residual in this second balancing step.
    """
    axis = obs.ray[:, 3].astype(int)
    rays = obs.ray[:, :3]
    normals = pose.axes[axis]
    anchor = pose.points()[obs.index[axis]]
    incidence = np.einsum("ij,ij->i", rays, normals)
    need(len(incidence) and np.min(abs(incidence)) > 1.e-6, "no_native_depth")
    depth = np.einsum("ij,ij->i", anchor, normals) / incidence
    need(np.all(depth > 0.), "face_behind_camera")
    local = ((rays * depth[:, None] - pose.center) @ pose.axes.T) / pose.side + .5
    cells = np.floor(4. * local).astype(int).clip(0, 3)
    row = np.arange(len(rays))
    code = axis * 16 + 4 * cells[row, (axis + 1) % 3] + cells[row, (axis + 2) % 3]
    counts = np.bincount(code)
    # Suppress a plane as a ruler if its original Q6 cannot measure
    # a coherent scale. The final eight-exposure test still sees it.
    ok = np.zeros(3, bool)
    chart, shape = angular.Chart.build(pose), angular.normalized(pose)
    for k in np.unique(axis):
        try:
            metre.ruler(chart, shape, k, obs)
            ok[k] = True
        except measure.NUMERIC:
            continue
    need(ok.any(), "no_measurable_plane")
    return ok[axis] * obs.inverse_sigma**2 / counts[code]


def profile(error, jac, group, precision, radius, sigma):
    """Eliminate a displacement common to one segment or depth plane.

    Return [twice profiled cost, gradient; gradient, GN curvature].
    No nuisance intercept enters the independent Q6 checks.
    """
    n = int(group.max()) + 1
    prior = sigma ** -2
    z = np.zeros(n)
    for _ in range(12):
        w = precision / np.hypot(1., (error - z[group]) / radius)
        new = np.bincount(group, w * error) / (prior + np.bincount(group, w))
        if max(abs(new - z)) < 1.e-10:
            z = new
            break
        z = new
    delta = error - z[group]
    r = np.hypot(1., delta / radius)
    w = precision / r
    blocks = np.zeros((n, jac.shape[1]))
    np.add.at(blocks, group, w[:, None] * jac)
    denom = prior + np.bincount(group, w)
    ans = np.zeros((1 + jac.shape[1],) * 2)
    ans[0, 0] = 2. * radius**2 * (precision @ (r - 1.)) + prior * (z @ z)
    ans[0, 1:] = ans[1:, 0] = (w * delta) @ jac
    ans[1:, 1:] = (jac.T * w) @ jac - (blocks.T / denom) @ blocks
    return ans


def edge_normal(stroke, uv, g):
    """Retain inward evidence at ground contact, discount outward shadow."""
    pair, dp = stroke.project(uv, g)
    error, jac = geo.strokes(stroke, pair, dp)
    a, b = stroke.edges.T
    # A merged top and bottom rim cannot establish a contact constraint.
    base = ~np.any((stroke.partner[a] | stroke.partner[b]) & 1, axis=1)
    direction = pair[:, b] - pair[:, a]
    inside = uv.mean(axis=1)[:, None] - pair[:, a]
    sign = direction[..., 0] * inside[..., 1] - direction[..., 1] * inside[..., 0]
    active = ~base | (sign * error > 0.)
    weights = (active / stroke.spread**2).ravel()
    return profile(error.ravel(), jac.reshape(error.size, -1), np.tile(a // 2, 2),
                   weights, .65, .5)


@dataclass(frozen=True, repr=False)
class Contact(Local):
    visit: object
    order: np.ndarray
    up: np.ndarray
    tangent: np.ndarray
    first: np.ndarray
    sign: float
    precision: np.ndarray
    floor_sigma: float

    @classmethod
    def build(cls, visit, order):
        p, packet = visit.pose, visit.packet
        n = unit(np.array(packet.chart.n, float))
        need(n @ p.axes[0] > np.cos(np.radians(3.)) and packet.chart.h > 0.,
             "support_disagrees")
        need(tuple(order) in ((0, 1, 2), (0, 2, 1)), "changed_axes")
        a = unit(p.axes[1] - n * (p.axes[1] @ n))
        b = np.cross(n, a)
        orientation = np.sign(b @ p.axes[2])
        x = unit(np.array([1., 0., 0.]) - n * n[0])
        tangent = np.stack([x, np.cross(n, x)])
        sigma = np.hypot(2., .004 * p.center[2])
        return cls(visit, np.array(order), n, tangent, a, orientation,
                   regional_precision(p, packet.samples), sigma)

    def seed(self, p):
        return np.r_[self.tangent @ p.center, 0., p.side[0] * .5 - self.up @ p.center]

    def pose(self, state, size):
        tx, ty, yaw, elevation = state
        need(abs(yaw) < .15 and elevation > 0. and np.min(size) > 1., "outside_local_contact")
        axis = self.first * np.cos(yaw) + np.cross(self.up, self.first) * np.sin(yaw)
        rotation = np.stack([self.up, axis, self.sign * np.cross(self.up, axis)])
        center = np.array([tx, ty]) @ self.tangent + (.5 * size[0] - elevation) * self.up
        p = geo.Pose(center, rotation, size[np.argsort(self.order)], self.visit.pose.cam)
        need(np.min(p.points()[:, 2]) > 60., "object_behind_camera")
        return p

    def basis(self, p):
        """d local projective increment / d (tx, ty, yaw, elevation, H, A, B)."""
        d = np.zeros((3, 7))
        d[:, :2] = self.tangent.T
        d[:, 3], d[:, 4] = -self.up, .5 * self.up
        lift = np.zeros((9, 7))
        scale = p.displacement()
        dz = d[2] / p.center[2]
        lift[:2] = (d[:2] - p.center[:2, None] * dz) / scale
        lift[2] = -p.cam["baseline_mm"] * dz / scale
        lift[3:6, 2], lift[6:, 4:] = self.up, np.eye(3)
        return photometry.lifting(p, self.order) @ lift

    def normal(self, p, state):
        packet = self.visit.packet
        q = packet.samples
        points, jac, dn = p.differential()
        lift = self.basis(p)
        uv, g = geo.optical(p.cam, points, jac @ lift)
        eq = edge_normal(packet.stroke, uv, g)
        residual, derivative = geo.native(p, q, points, jac, dn)
        eq += profile(residual, derivative @ lift, q.ray[:, 3].astype(int),
                      self.precision, .18, .07)
        floor = np.zeros(8)
        floor[0] = state[3] - packet.chart.h
        floor[4] = 1.
        return eq + np.outer(floor, floor) / self.floor_sigma**2
