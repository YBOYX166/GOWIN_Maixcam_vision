"""Research-only single-visit estimators, with holdout LIVE kept outside.

Recompute support after observing the outer verticals. A second, separate
experiment solves a six-parameter box under its measured floor and gravity.
There is no access to the next angle, future frames, identity, or size labels.
"""
from dataclasses import replace

import numpy as np
from scipy.optimize import least_squares

from ... import measure
from ...joint import lines
from ...panels import need
from .. import ray_band, still_fast, hd_probe as hd, faceprint
from ..still_fast import freeze


def ends_from_lines(pair, cam, vertices, basis):
    """Left and right horizontal coordinates in the same upright frame."""
    for side, start in enumerate((2, 4)):
        match = np.all(np.sort(pair.edges, axis=1) == (start, start+1), axis=1)
        if np.any(match):
            sample = ray_band.on_wall(pair.target[:, match], cam, vertices, side, basis)
            yield side, np.median(sample, axis=1)


class Supported(ray_band.Height):
    def _pose(self, ends):
        t, k, d, self.rib_mad, _ = self.rib(ends)
        height = self.roof(ends, t, k, d)
        need(height > 0., "reversed_height")
        return self.pose(ends, t, k, d, height)

    def _positions(self, vertices):
        pair = lines.extract(self.s.eyes, vertices, self.s.cam, radius=4.)
        return dict(ends_from_lines(pair, self.s.cam, vertices, self.basis))

    def start(self):
        ends = self.ends()
        original = self._pose(ends)
        try:
            evidence = self._positions(original.points())
        except ValueError:
            return original
        moved = ends.copy()
        for side, eye in evidence.items():
            target = eye.mean()
            if (abs(eye[0]-eye[1]) < 1.25 and abs(target-ends[side]) <= 4.
                    and (target-self.bounds[side])*(1-2*side) <= 0):
                moved[side] = target
        changed = np.flatnonzero(moved != ends)
        if not changed.size:
            return original
        # Recompute every bin, both wall normals, the hinge and the roof.
        # A failed remeasurement must not reuse the earlier column evidence.
        trial = self._pose(moved)
        check = self._positions(trial.points())
        for side in changed:
            need(side in check and np.ptp(check[side]) < 1.25 and
                 np.max(abs(check[side]-moved[side])) < 1.25, "unconfirmed_vertical")
        return trial


def refit(first, cam):
    return still_fast._prepare(first, cam, Supported)


class Corner:
    """One pose with an immovable ground plane. Axes are H, near-left, near-right."""
    def __init__(self, vertices):
        self.origin = vertices[0]
        self.axes, dims = lines.basis(vertices)
        self.start = np.r_[dims, 0., 0., 0.]

    def vertices(self, p):
        need(np.isfinite(p).all() and p[:3].min() > 0., "nonphysical_shape")
        n, u, v = self.axes
        a, b = np.cos(p[5]), np.sin(p[5])
        axes = np.stack((n, a*u+b*v, a*v-b*u))
        foot = self.origin + p[3]*u + p[4]*v
        vertices = foot + (lines.COEFFICIENTS*p[:3]) @ axes
        need(vertices[:,2].min() > 0., "behind_sensor")
        return vertices


def local(visit):
    """Fit once, keep correspondences and the measured plane fixed.

    No turn angle priors or dimensions enter the cost. No held-out image is
    added to this fit. Do not promote non-ordinary or unsupported estimates.
    """
    required = visit.ordinary and visit.constraints and visit.contour is not None
    if not required:
        return visit
    cam = visit.cam
    start = np.asarray(visit.initial["corners"])
    scene = Corner(start)
    fb = cam["fx"]*cam["baseline_mm"]
    try:
        out = least_squares(lambda p: visit.discrepancy(scene.vertices(p), fb),
                            scene.start, x_scale="jac", max_nfev=32, ftol=1.e-7)
        need(out.success and np.isfinite(out.x).all(), "local_convergence")
        norm = np.linalg.norm(out.jac, axis=0)
        need(norm.min() > 1.e-9 and np.linalg.cond(out.jac/norm) < 1.e4, "local_singular")
        end = scene.vertices(out.x)
        need(np.array_equal(lines.facing(start, cam), lines.facing(end, cam)), "changed_face")
        shift = np.linalg.norm(lines.projection(start, cam)-lines.projection(end, cam), axis=-1)
        need(shift.max() <= faceprint.LIMIT and
             abs(out.x[5]) < np.deg2rad(faceprint.multiview.MIN_SEPARATION/2), "unstable_corner")
        model = dict(hd.geometry(dict(corners=end), cam), method="walls")
        return replace(visit, initial=model)
    except measure.NUMERIC as ex:
        return replace(visit, ordinary=False, reason=str(ex)[:96] or "unstable_corner")


def prepare(first, cam):
    return local(refit(first, cam))
