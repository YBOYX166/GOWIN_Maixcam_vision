"""Offline VGA/720p diagnostic: six optical corners for shape, Q6 only for scale.

There is no depth prediction or nominal size here. The existing candidate
chooses which edges are visible and their search bands. Unobservable
surfaces or unstable remeasurements must not produce a new solution.
"""
from dataclasses import dataclass
from pathlib import Path
import sys

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
if __package__:
    from ..osv8_optical import shape_witness as unscaled
    from .trace_sides import trace
else:
    sys.path.insert(0, str(HERE.parent / "osv8_optical"))
    import shape_witness as unscaled
    from trace_sides import trace


def need(condition, why):
    if not condition:
        raise ValueError(why)


SENSORS = ((480, 640), (720, 1280))
BITS = np.array([1, 2, 4])
CORNERS = ((np.arange(8)[:, None] & BITS) > 0).astype(float)-.5
INSET = np.ones((11, 11), np.uint8)
# The calibrated right projection may move by at most 1.5 px from the
# silhouette-only fit. Reserve two pixels and verify every hit again.
GUARD = np.ones((5, 5), np.uint8)
MAX_DRIFT = 1.5


def sensor(cam):
    dims = (cam.get("height", 480), cam.get("width", 640))
    need(("height" in cam) == ("width" in cam) and dims in SENSORS, "invalid_sensor")
    return dims


def projection(cam):
    f, g, x, y, dc, b = (float(cam[k]) for k in ("fx", "fy", "cx", "cy", "d_cx", "baseline_mm"))
    need(min(f, g, b) > 0. and np.isfinite([f, g, x, y, dc, b]).all(), "invalid_camera")
    return {"P"+str(1+i):[[f, 0., x-i*dc, -i*f*b], [0., g, y, 0.], [0., 0., 1., 0.]]
            for i in range(2)}


def project(v, cam):
    out = []
    for p in projection(cam).values():
        m = np.asarray(p)
        points = v @ m[:, :3].T + m[:, 3]
        need(np.all(points[:, 2] > 0.), "behind_camera")
        out.append(points[:, :2]/points[:, 2:])
    return np.array(out)


def silhouette(v, cam):
    """Find the visible hexagon and retain the incoming eight-corner order."""
    v = np.asarray(v, dtype=float)
    need(v.shape == (8, 3) and np.isfinite(v).all(), "invalid_vertices")
    edges = v[BITS]-v[0]
    sizes = np.linalg.norm(edges, axis=1)
    need(min(sizes) > 0., "collapsed_box")
    axes = edges/sizes[:, None]
    need(np.allclose(axes @ axes.T, np.eye(3), atol=1.e-5) and
         np.allclose((CORNERS+.5) @ edges+v[0], v, atol=.01), "nonrigid_seed")
    eyes = np.array([[0., 0., 0.], [cam["baseline_mm"], 0., 0.]])
    side = (eyes-v[0]) @ axes.T
    positive, negative = side.min(0) > sizes, side.max(0) < 0.
    need(positive[0] and np.all(positive | negative), "need_top_and_two_walls")
    foot = int(BITS @ positive)-1
    uv = project(v, cam)
    dx = uv[:, foot ^ BITS[1:], 0]-uv[:, foot:foot+1, 0]
    order = np.argsort(dx.mean(0))
    left, right = BITS[1:][order]
    need((dx[:, order[0]] < 0.).all() and (dx[:, order[1]] > 0.).all(), "inconsistent_walls")
    ids = foot ^ np.array([left+1, 7, right+1, right, 0, left])
    # Express all eight input vertices as coefficients of the two receding
    # bottom edges and the upward edge. No measured edge length is reused.
    mapping = (np.arange(8) ^ foot)[:, None] & np.array([left, right, 1])
    return uv[:, ids], (mapping > 0).astype(float)-.5


def stationary(frames, prediction):
    """Fit the first half only. The last four image pairs can only veto."""
    need(len(frames) == 8, "eight_frames_required")
    shape = frames[0]["left"].shape
    need(shape in SENSORS, "invalid_image")
    measurements = []
    for half in (frames[:4], frames[4:]):
        pair = []
        for eye, name in enumerate(("left", "right")):
            total = np.zeros(shape, np.uint16)
            for frame in half:
                image = frame[name]
                need(image.shape == shape and image.dtype == np.uint8, "invalid_image")
                total += image
            pair.append(trace(((total + 2)//4).astype("u1"), prediction[eye]))
        measurements.append(np.array(pair))
    early, late = measurements
    need(early.shape == late.shape == (2, 6, 2) and
         np.max(np.linalg.norm(early-late, axis=2)) <= 1.5, "rim_not_repeatable")
    return early


@dataclass(frozen=True, repr=False)
class Optical:
    centers: np.ndarray
    lengths: np.ndarray
    axes: np.ndarray
    mapping: np.ndarray
    seen: np.ndarray

    def normalized(self, eye):
        return self.centers[eye] + (self.mapping*self.lengths) @ self.axes.T

    def side_only(self, volume_mm3):
        # The shape-only ablation retains the current volume. Do not
        # substitute this for the metric estimate if range support is absent.
        need(np.isfinite(volume_mm3) and volume_mm3 > 0., "invalid_anchor")
        s = self.lengths*np.cbrt(volume_mm3/np.prod(self.lengths))
        return [float(max(s[:2])), float(min(s[:2])), float(s[2])]

    def in_seed_order(self, volume_mm3):
        """Lengths along vertex bits 1/2/4 (up, floor axis B, floor axis C)."""
        need(np.isfinite(volume_mm3) and volume_mm3 > 0., "invalid_anchor")
        scale = np.cbrt(volume_mm3/np.prod(self.lengths))
        return abs(self.mapping[BITS]-self.mapping[0]) @ (self.lengths*scale)

    def at_volume(self, vertices, volume_mm3, cam):
        """Rescale along physical seed axes about the visible top junction."""
        v = np.asarray(vertices, dtype=float)
        _, order = silhouette(v, cam)
        need(np.array_equal(order, self.mapping), "different_visible_corner")
        junction, = np.flatnonzero((self.mapping == [-.5, -.5, .5]).all(axis=1))
        edges = v[BITS]-v[0]
        lengths = np.linalg.norm(edges, axis=1)
        target = self.in_seed_order(volume_mm3)
        out = v + ((CORNERS-CORNERS[junction])*(target/lengths-1.)) @ edges
        shift = np.linalg.norm(project(out, cam)-project(v, cam), axis=-1).max()
        return self.side_only(volume_mm3), out, float(shift)

    def _face(self, cam, axis, eye, depth=None):
        # The two receding axes start at the visible front foot. Their
        # negative walls and the positive roof face the optical centres.
        sign = 1. if axis == 2 else -1.
        if depth is None:
            coords = self.normalized(eye)
        else:
            coords = self.normalized(0)*depth - np.array([eye*cam["baseline_mm"], 0., 0.])
        v = coords[self.mapping[:, axis] == .5*sign]
        k = np.asarray(projection(cam)["P"+str(1+eye)])[:, :3]
        h = v @ k.T
        uv = np.ascontiguousarray(h[:, :2]/h[:, 2:], np.float32)
        polygon = cv2.convexHull(uv)
        mask = cv2.fillConvexPoly(np.zeros(sensor(cam), np.uint8),
                                  np.rint(polygon*16.).astype(np.int32), 1, shift=4)
        return cv2.erode(mask, INSET, borderType=cv2.BORDER_CONSTANT, borderValue=0)

    def _disparity(self, q6, usable, cam, axis):
        """One median per optical footprint, then one per face."""
        left, right = (self._face(cam, axis, i) for i in (0, 1))
        right = cv2.erode(right, GUARD, borderType=cv2.BORDER_CONSTANT, borderValue=0)
        y, x = np.nonzero((left != 0) & usable)
        d = q6[y, x].astype(float)/64.
        xr = np.rint(x-d).astype(int)
        ok = (xr >= 0) & (xr < q6.shape[1]) & (d > cam["d_cx"]) & (d < 96.)
        ok &= right[y, np.clip(xr, 0, q6.shape[1]-1)] != 0
        x, y, d = x[ok], y[ok], d[ok]
        if not len(x):
            return None
        # For a ray r, relative axial distance z = n.P/(n.r).
        # Each native sample yields the same estimated disparity at the
        # box centre: (d - d_cx) * z. No observed contour shift is a range.
        n = self.axes[:, axis]
        offset = n @ self.centers[0]+(.5 if axis == 2 else -.5)*self.lengths[axis]
        slope = n[2] + n[0]*(x-cam["cx"])/cam["fx"] + n[1]*(y-cam["cy"])/cam["fy"]
        need(np.all(abs(slope) > 1.e-8), "grazing_ray")
        z = offset/slope
        need(np.isfinite(z).all() and np.all(z > 0.), "invalid_rays")
        values = (d-cam["d_cx"])*z
        tile = (y//11)*((q6.shape[1]+10)//11)+x//11
        order = np.argsort(tile)
        borders = np.flatnonzero(np.diff(tile[order]))+1
        medians = np.array([np.median(values[t]) for t in np.split(order, borders)
                            if len(t) >= 3])
        if len(medians) < 4:
            return None
        median = np.median(medians)
        # The same 24 Q6 units as the existing per-pixel eight-frame gate.
        need(np.median(abs(medians-median)) <= 24./64., "nonrigid_face_depth")
        return float(median), len(medians), y, xr[ok]

    def lift(self, observed, cam, *, audit=None):
        q6, usable = observed
        need(q6.shape == usable.shape == sensor(cam) and q6.dtype == np.uint16 and
             usable.dtype == np.bool_, "invalid_q6")
        support = [self._disparity(q6, usable, cam, axis) for axis in range(3)]
        values = [r[0] for r in support if r is not None]
        counts = [int(x[1]) if x else 0 for x in support]
        if audit is not None:
            audit.update(blocks=counts, two_faces=len(values) >= 2)
        need(len(values) >= 2, "missing_second_face")
        need(max(values)-min(values) <= 24./64., "incoherent_scale")
        d = float(np.median(values))
        need(np.isfinite(d) and d > 0., "invalid_center_disparity")
        depth = cam["fx"]*cam["baseline_mm"]/d
        vertices = self.normalized(0)*depth
        # Use the real baseline here, never the free optical displacement.
        # The physical right mask can only veto; it cannot change the fitted
        # depth or introduce new samples. A missed support pixel vetoes all.
        physical, order = silhouette(vertices, cam)
        need(np.array_equal(order, self.mapping), "changed_visible_faces")
        fitted_d = cam["fx"]*(self.centers[0, 0]-self.centers[1, 0])
        drift = float(abs(fitted_d-d)/self.normalized(0)[:, 2].min())
        error = float(np.linalg.norm(physical-self.seen, axis=2).max())
        if audit is not None:
            audit.update(coherent_scale=True, right_drift_px=drift, max_residual_px=error)
        need(drift <= MAX_DRIFT, "right_view_moved")
        need(error <= MAX_DRIFT, "physical_reprojection")
        for axis, hit in enumerate(support):
            if hit is not None:
                _, _, y, xr = hit
                right = self._face(cam, axis, 1, depth)
                need(np.all(right[y, xr] != 0), "lost_right_support")
        lengths = self.lengths*depth
        dimensions = [max(lengths[:2]), min(lengths[:2]), lengths[2]]
        return dimensions, vertices, counts


def reconstruct(footprint, mapping, cam):
    cal = projection(cam)
    result = unscaled.estimate(*footprint, cal)
    need(result["status"] == "observed", result["reason"])
    k, rays = unscaled._rays(footprint, cal)
    _, axes, (_, _, _, _, centers, sides) = unscaled._fit(k, rays, footprint)
    need(np.allclose(sides[:2]/sides[2], result["ratios"]), "changed_fit")
    return Optical(centers, sides, axes, mapping, footprint)
