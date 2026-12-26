"""Moving foot, shape, and attitude of one calibrated opaque cuboid.

Local coordinates are the foot centre in rectified image x, y, disparity,
the three rotation-vector increments in radians and the apparent H,U,V spans.
No vertex is fixed. All geometric derivatives share one left-eye chart.
"""
from dataclasses import dataclass

import cv2
import numpy as np

from geometry_v11.joint import lines
from geometry_v11.optics import projective as pg
from geometry_v11.panels import need

I = np.eye(3)
FOOT = lines.COEFFICIENTS-np.array([0., .5, .5])


def base(pose):
    return pose.center-.5*pose.side[0]*pose.axes[0]


def move(pose, dx):
    cam = pose.cam
    c = base(pose)
    s = c[2]/cam["fx"]
    axes = pose.axes@cv2.Rodrigues(np.array(dx[3:6], dtype=float))[0].T
    alpha = 1.+dx[2]*s/cam["baseline_mm"]
    side = pose.side+s*dx[6:]
    need(alpha > 0. and side.min() > 0., "invalid_pose_step")
    offsets = np.array([dx[0], dx[1]*cam["fx"]/cam["fy"], 0.])
    center = (c+s*offsets+.5*side[0]*axes[0])/alpha
    result = pg.Pose(center, axes, side/alpha, cam)
    need(result.points()[:, 2].min() > 0., "behind_camera")
    return result


def differential(pose):
    cam = pose.cam
    p = pose.points()
    s = base(pose)[2]/cam["fx"]
    jac = np.zeros((8, 3, 9))
    jac[:, 0, 0] = s
    jac[:, 1, 1] = s*cam["fx"]/cam["fy"]
    jac[:, :, 2] = -p*(s/cam["baseline_mm"])
    jac[:, :, 3:6] = np.cross(I, (p-base(pose))[:, None]).transpose(0, 2, 1)
    jac[:, :, 6:] = s*pose.axes.T*FOOT[:, None]
    dn = np.zeros((3, 3, 9))
    dn[:, :, 3:6] = np.cross(I, pose.axes[:, None]).transpose(0, 2, 1)
    return p, jac, dn


def visible(pose):
    """The two visible face sets must agree. A grazing eye gives no paired evidence."""
    points, cam = pose.points(), pose.cam
    origin = np.array([[0., 0., 0.], [cam["baseline_mm"], 0., 0.]])
    a = (origin-points[0])@pose.axes.T
    flags = np.where(a < 0., -1, np.where(a > pose.side, 1, 0))
    need(np.array_equal(*flags), "asymmetric_visibility")
    need(flags[0, 0] >= 0 and np.count_nonzero(flags[0]) >= 2, "too_few_planes")
    faces = {}
    for k, flag in enumerate(flags[0]):
        if not flag:
            continue
        bit = lines.BITS[k]
        start = bit if flag > 0 else 0
        a, b = lines.BITS[lines.BITS != bit]
        faces[k] = start+np.array([0, a, a+b, b])
    return faces


def consistency(pose, ids):
    faces = visible(pose)
    need(set(faces) == set(ids) and all(np.array_equal(faces[k], ids[k]) for k in ids),
         "visibility_flipped")


@dataclass
class State:
    pose: pg.Pose
    pts: np.ndarray
    dx: np.ndarray
    dn: np.ndarray
    uv: np.ndarray
    du: np.ndarray

    @classmethod
    def at(cls, pose):
        p, dx, dn = differential(pose)
        uv, du = pg.optical(pose.cam, p, dx)
        return cls(pose, p, dx, dn, uv, du)

    def planes(self, faces, rays, labels):
        """Native disparities on visible faces plus support through the foot."""
        axes = np.r_[self.pose.axes, self.pose.axes[0:1]]
        dn = np.r_[self.dn, self.dn[0:1]]
        picks = np.zeros(4, dtype=int)
        for k, face in faces.items():
            picks[k] = face[0]
        offset = np.sum(self.pts[picks]*axes, 1)
        deriv = np.einsum("pi,pij->pj", axes, self.dx[picks])
        deriv += np.einsum("pi,pij->pj", self.pts[picks], dn)
        distance = offset[labels]
        need(abs(distance).min() > 1.e-6, "grazing_face")
        fb = self.pose.cam["fx"]*self.pose.cam["baseline_mm"]
        q = fb*np.sum(rays*axes[labels], 1)/distance
        grad = fb*np.einsum("pi,pij->pj", rays, dn[labels])-q[:, None]*deriv[labels]
        return q, grad/distance[:, None]


@dataclass
class Terms:
    """Small independent blocks of a profiled robust normal equation."""
    cost: np.ndarray
    h: np.ndarray
    g: np.ndarray
    group: np.ndarray

    def sum(self, keep=None):
        k = slice(None) if keep is None else keep
        return float(self.cost[k].sum()), self.h[k].sum(0), self.g[k].sum(0)
