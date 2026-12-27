"""Shape bundle in units of the unobserved height.

One shape (L/H, W/H), independent left and right centres in the horizontal
image direction. No assumed parallax or millimetre scale in this fit.
"""
from dataclasses import dataclass

import cv2
import numpy as np

from ...joint import lines
from ...optics import projective
from ...panels import need
from ..registration.faces import Local


@dataclass(frozen=True, repr=False)
class Chart(Local):
    # centre = (X_L, X_R, Y, Z)/height, axes in H,L,W order
    centre: np.ndarray
    axes: np.ndarray
    order: np.ndarray
    cam: dict

    @classmethod
    def build(cls, pose):
        x, y, z = pose.center
        order = np.array([0, 1, 2] if pose.side[1] >= pose.side[2] else [0, 2, 1])
        center = np.array([x, x - pose.cam["baseline_mm"], y, z]) / pose.side[0]
        return cls(center, pose.axes[order], order, pose.cam)

    def step(self, delta):
        dz = np.exp(delta[3])
        centre = (self.centre + np.r_[delta[:3], 0.] * self.centre[3] / self.cam["fx"]) * dz
        turn = cv2.Rodrigues(delta[4:7])[0]
        need(centre[0] > centre[1] and np.linalg.norm(delta[4:7]) < .15, "unphysical_motion")
        return Chart(centre, self.axes @ turn.T, self.order, self.cam)

    def offsets(self, shape):
        return (projective.BITS[:, self.order] * np.r_[1., np.exp(shape)]) @ self.axes

    def eye_points(self, shape):
        return self.offsets(shape)[None] + self.centre[[[0, 2, 3], [1, 2, 3]]][:, None]

    def image(self, shape):
        """Pixels and exact differential wrt seven pose and two shape variables."""
        cam = self.cam
        offsets = self.offsets(shape)
        xyz = self.eye_points(shape)
        need(xyz[..., 2].min() > 0., "behind_camera")
        g = np.zeros((2, 8, 3, 9))
        pitch = self.centre[3] / cam["fx"]
        g[0, :, 0, 0] = g[1, :, 0, 1] = g[:, :, 1, 2] = pitch
        g[:, :, :, 3] = xyz - offsets
        g[..., 4:7] = np.cross(np.eye(3)[None], offsets[:, None]).transpose(0, 2, 1)
        g[..., 7:] = self.axes[1:].T * (offsets @ self.axes[1:].T)[:, None, :]
        lens = np.array([cam["fx"], cam["fy"]])
        origin = np.array([[cam["cx"], cam["cy"]], [cam["cx"]-cam["d_cx"], cam["cy"]]])
        delta = xyz[..., :2] * lens / xyz[..., 2:]
        jac = (lens[:, None] * g[:, :, :2] - delta[..., None] * g[:, :, 2:]) / xyz[:, :, 2:, None]
        return delta + origin[:, None], jac


def normalized(pose):
    return np.log(np.sort(pose.side[1:])[::-1] / pose.side[0])


def line_cost(stroke, uv, grad):
    """Marginalize coherent displacement of a whole edge in both eyes.

    A physical crease with a shifted optical centre should not cast one
    independent vote for each pixel. A paired observation still constrains
    the relative displacement of the two eyes.
    """
    e, j = projective.strokes(stroke, *stroke.project(uv, grad))
    a = np.concatenate((e[..., None], j), axis=-1).reshape(-1, 10)
    index = np.tile(stroke.edges[:, 0]//2, 2)
    # The local quadratic majorizer also handles isolated bad profiles.
    robust = np.hypot(1., e.ravel() / .65)
    precision = np.tile(stroke.spread**-2, 2)
    w = precision / robust
    profile = np.zeros((index.max()+1, 10))
    np.add.at(profile, index, a*w[:, None])
    denom = np.bincount(index, w) + 1./.5**2
    reduced = (a.T*w) @ a - (profile.T/denom) @ profile
    # Add the constant of the robust tangent for line-search comparisons.
    reduced[0, 0] += np.sum(precision * .65**2 * (robust-1.)**2 / robust)
    return reduced


def linearize(view, chart, shape, use_edges):
    image, grad = chart.image(shape)
    reference = view.pose.points()
    keep = np.unique([v[:2] for v in lines.visible(reference, chart.cam)])
    need(len(keep) >= 6, "unresolved_face")
    # These projections are anchors from one frozen pose, not extra samples.
    # One location per visible corner, never invented hidden-face points.
    delta = (image - lines.projection(reference, chart.cam))[:, keep]
    prior = np.concatenate((delta[..., None], grad[:, keep]), axis=-1).reshape(-1, 10)
    gram = prior.T @ prior
    if use_edges:
        # Soft support near the local inverse-linearization radius (4 px).
        gram = gram / 4. + line_cost(view.packet.stroke, image, grad)
        # Only the measured gravity direction, no fixed ground elevation.
        tilt = np.zeros((3, 10))
        tilt[:, 0] = chart.axes[0] - view.packet.chart.n
        tilt[:, 5:8] = np.cross(np.eye(3), chart.axes[0]).T
        gram += tilt.T @ tilt / np.deg2rad(.5)**2
    return gram


def equations(visits, charts, shape, use_edges):
    count = len(visits)
    gram = np.zeros((7*count + 3, 7*count + 3))
    for i, (v, p) in enumerate(zip(visits, charts, strict=True)):
        ix = np.r_[0, 1+7*i:8+7*i, 1+7*count:3+7*count]
        gram[np.ix_(ix, ix)] += linearize(v, p, shape, use_edges)
    return gram


def adjust(visits, use_edges):
    need(len(visits) >= 3, "no_direct_cycle")
    charts = tuple(Chart.build(v.pose) for v in visits)
    shape = np.median([normalized(v.pose) for v in visits], axis=0)
    pack = equations(visits, charts, shape, use_edges)
    for _ in range(16):
        hess, rhs = pack[1:, 1:], pack[1:, 0]
        scale = np.sqrt(np.diag(hess))
        need(np.isfinite(pack).all() and scale.min() > 1.e-7, "unsupported_shape")
        fixed = hess / scale[:, None] / scale
        need(np.linalg.cond(fixed) < 1.e8, "ambiguous_aspect")
        step = np.linalg.solve(fixed, -rhs / scale) / scale
        if max(abs(step)) < 1.e-6:
            break
        for alpha in (1., .5, .25, .125):
            change = (alpha*step[:-2]).reshape(-1, 7)
            try:
                current = tuple(p.step(dx) for p, dx in zip(charts, change, strict=True))
                sizes = shape + alpha*step[-2:]
                trial = equations(visits, current, sizes, use_edges)
            except ValueError:
                continue
            if trial[0, 0] < pack[0, 0]:
                charts, shape, pack = current, sizes, trial
                break
        else:
            break
    need(shape[0] > shape[1] and np.isfinite(pack).all(), "changed_axis")
    return charts, shape, np.linalg.inv(pack[1:, 1:])
