"""Perspective-consistent search coordinates for upright cartons.

This is a separate acquisition candidate. Its inputs stop at exposure 8.
No filtered or inferred disparity can become a final LIVE witness.
"""
from copy import copy
import numpy as np

from ...panels import need
from ...joint import lines
from .. import extent, still_fast
from ..still_fast import freeze


def height_anchor(y, q, d0):
    """Use the same vertical coordinate as the virtual-image row search.

    A point with vertical coordinate Y has image ordinate v=fY/Z and
    virtual disparity q=fB/Z. Thus v*d0/q is the row at reference
    disparity d0, including both signs when the top is above the camera.
    """
    need(len(y) > 0 and np.shape(y) == np.shape(q) and
         np.isfinite(d0) and d0 > 0 and np.isfinite(q).all() and
         (q > 0).all() and np.isfinite(y).all(), "invalid_height_support")
    return float(np.percentile(y*d0/q, 1.0))


class Height(extent.Occupancy):
    def roof(self, x, t, k, d):
        # Work on a separate header. Wall fits must keep their original
        # image-space bounds and all prior fitting thresholds.
        candidate = copy(self)
        _, y, q = self.data
        candidate.t = height_anchor(y, q, self.d0)
        return super(Height, candidate).roof(x, t, k, d)


def on_wall(uv, cam, corners, side, basis):
    """Return the upright u-coordinate of an outer vertical edge per eye.

    Intersect measured image rays with the already fitted incident wall.
    This does not estimate a new disparity from the two projections.
    """
    need(side in (0, 1) and uv.ndim == 3 and uv.shape[0] == 2 and uv.shape[2] == 2
         and uv.shape[1] and np.isfinite(uv).all(), "invalid_edge")
    axes, _ = lines.basis(corners)
    n = axes[2-side]
    origins = np.array([[0., 0., 0.], [cam["baseline_mm"], 0., 0.]])
    ray = np.ones(uv.shape[:-1]+(3,))
    ray[..., 0] = (uv[..., 0] - cam["cx"] + np.array([0., cam["d_cx"]])[:,None])/cam["fx"]
    ray[..., 1] = (uv[..., 1] - cam["cy"])/cam["fy"]
    den = ray @ n
    need(np.min(np.abs(den)) > .01, "end_on")
    z = ((corners[0] - origins) @ n)[:,None]/den
    local = (origins[:,None,:] + z[...,None]*ray) @ basis.T
    need(np.min(z) > 0. and local[..., 2].min() > 0., "behind_projection")
    return cam["fx"]*local[..., 0]/local[..., 2]


class Edge(Height):
    def start(self):
        ends = self.ends()
        t, k, d, self.rib_mad, _ = self.rib(ends)
        height = self.roof(ends, t, k, d)
        need(height > 0., "reversed_height")
        initial = self.pose(ends, t, k, d, height)
        vertices = initial.points()
        try:
            pairs = lines.extract(self.s.eyes, vertices, self.s.cam, radius=4.)
        except ValueError:
            return initial
        moved = ends.copy()
        for side, start in enumerate((2, 4)):
            match = np.all(np.sort(pairs.edges, axis=1) == (start, start+1), axis=1)
            if not np.any(match):
                continue
            uv = pairs.target[:, match]
            u = np.median(on_wall(uv, self.s.cam, vertices, side, self.basis), axis=1)
            dest = u.mean()
            # Keep both the optical line agreement limit and the silhouette
            # occupancy bound. A single camera cannot move an endpoint.
            if (abs(u[1]-u[0]) < 1.25 and abs(ends[side]-dest) <= 4.
                    and (dest-self.bounds[side])*(1-2*side) <= 0):
                moved[side] = dest
        need(moved[0] < k < moved[1], "collapsed_wall")
        if np.array_equal(moved, ends):
            return initial
        height = self.roof(moved, t, k, d)
        need(height > 0., "reversed_height")
        return self.pose(moved, t, k, d, height)


def prepare(first, cam):
    return still_fast._prepare(first, cam, Edge)


def height_only(first, cam):
    return still_fast._prepare(first, cam, Height)
