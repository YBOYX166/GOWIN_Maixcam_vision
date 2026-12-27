"""Project a rigid left-camera cuboid into a new, independent D96/Q6 frame.

This checks compatibility with an existing model. It cannot measure a new
dimension, prove identity, or certify the freshness of its caller's packets.
"""
from dataclasses import dataclass
from collections.abc import Mapping

import cv2
import numpy as np

from .. import measure, panels
from ..joint import lines
from ..panels import need

HD = (720, 1280)
VGA = (480, 640)
Q_MAX = 96 * 64


def camera(cam, *, require_hd=False):
    """Require explicit rectified intrinsics; never derive a lens from size."""
    need(isinstance(cam, Mapping) and all(k in cam for k in (*measure.PARAMS, "width", "height")),
         "missing_calibration")
    shape = cam["height"], cam["width"]
    need(all(isinstance(n, (int, np.integer)) for n in shape) and
         (shape == HD or not require_hd and shape == VGA), "calibration_shape")
    need(all(isinstance(cam[k], (int, float, np.integer, np.floating))
             and not isinstance(cam[k], bool) and np.isfinite(cam[k]) for k in measure.PARAMS),
         "invalid_calibration")
    out = {k: float(cam[k]) for k in measure.PARAMS}
    h, w = shape
    need(min(out["fx"], out["fy"], out["baseline_mm"]) > 0. and
         0. <= out["cx"] < w and 0. <= out["cx"] - out["d_cx"] < w and
         0. <= out["cy"] < h, "invalid_calibration")
    return dict(out, width=int(w), height=int(h))


def geometry(box, cam):
    """Certify binocular aperture and physical D96 range before sampling."""
    need(isinstance(box, Mapping) and "corners" in box, "missing_corners")
    points = np.asarray(box["corners"], float)
    need(points.shape == (8, 3) and np.isfinite(points).all(), "invalid_cuboid")
    _, sides = lines.basis(points)
    result = measure.geometry(box.get("dims", sides[[1, 2, 0]]), points, cam, box.get("xyz"))
    d = cam["fx"] * cam["baseline_mm"] / points[:, 2] + cam["d_cx"]
    # Q6 codes in [1,6143] are representable. The corner tests also bound
    # inverse depth everywhere on the convex solid.
    need(np.min(d) >= 1. / 64. and np.max(d) <= (Q_MAX - 1) / 64., "outside_d96")
    uv = np.asarray([result["left"], result["right"]])
    size = np.array([cam["width"], cam["height"]])
    need((uv >= 5.).all() and (uv <= size - 6.).all(), "incomplete_stereo_support")
    return result


@dataclass(frozen=True)
class _Face:
    axis: int
    y: np.ndarray
    x: np.ndarray
    expected: np.ndarray
    cells: np.ndarray

    def inspect(self, q, trusted, delta):
        measured = q[self.y, self.x]
        good = (trusted[self.y, self.x] & (measured > 0) & (measured < Q_MAX)
                & (measured > 64. * delta) & (self.x - measured / 64. >= 5.))
        diff = np.abs(measured[good] / 64. - self.expected[good])
        count = int(diff.size)
        inlier = diff <= .75
        spans = np.bincount(self.cells[good][inlier], minlength=16).reshape(4, 4)
        occupied = int(np.count_nonzero(spans))
        median = float(np.median(diff)) if count else None
        # A seam cannot certify a plane. Require spread in both face axes.
        hit = int(np.count_nonzero(inlier))
        enough = (hit >= max(12, .08 * len(self.x)) and occupied >= 4 and
                  spans.any(0).sum() >= 2 and spans.any(1).sum() >= 2)
        agrees = bool(enough and median < .5 and hit > .5 * count)
        conflict = bool(count >= max(24, .25 * len(self.x)) and median >= .75)
        return dict(face=self.axis, samples=len(self.x), valid=count, inliers=hit,
                    cells=occupied, median_px=median, ok=agrees, conflict=conflict)


@dataclass(frozen=True)
class Probe:
    """Precomputed sparse projected planes. Only pixel values change per call."""
    shape: tuple
    delta: float
    faces: tuple
    method: str

    def __call__(self, q, trusted):
        if (not isinstance(q, np.ndarray) or q.shape != self.shape or q.dtype != np.uint16 or
                not isinstance(trusted, np.ndarray) or trusted.shape != self.shape or
                trusted.dtype != np.bool_):
            return dict(ok=False, reason="q6_shape_or_mask", faces=[])
        stats = [p.inspect(q, trusted, self.delta) for p in self.faces]
        present = {face["face"] for face in stats if face["ok"]}
        status = "ok"
        if any(face["conflict"] for face in stats):
            status = "q6_plane_conflict"
        elif (len(present) < 2 or self.method == "top" and 0 not in present or
              self.method in ("walls", "facets") and not {1, 2}.issubset(present)):
            status = "insufficient_q6_planes"
        return dict(ok=status == "ok", reason=status, faces=stats, supported=sorted(present))


def prepare_q6(cam, box):
    """Build once per model/calibration. Invalid geometry raises ValueError."""
    cam = camera(cam)
    solid = geometry(box, cam)
    points = np.asarray(solid["corners"])
    uv = np.asarray(solid["left"])
    normals, lengths = lines.basis(points)
    facing = lines.facing(points, cam)
    fb = cam["fx"] * cam["baseline_mm"]
    faces = []
    for k, bit in enumerate(lines.BITS):
        if not np.any(facing[:, k]):
            continue
        start = bit if facing[1, k] else 0
        a, b = lines.BITS[lines.BITS != bit]
        quad = uv[start + np.array([0, a, a + b, b])]
        left, top = np.floor(quad.min(0)).astype(int) - 1
        w, h = np.ceil(quad.max(0)).astype(int) - [left, top] + 2
        patch = np.zeros((h, w), np.uint8)
        cv2.fillConvexPoly(patch, np.rint((quad - [left, top]) * 32).astype("i"), 1, shift=5)
        margin = cv2.distanceTransform(patch, cv2.DIST_L2, 3)
        if margin.max() < 3.:
            continue
        y, x = np.nonzero(margin >= min(7., max(2., .45 * margin.max())))
        if len(x) < 12:
            continue
        ids = np.rint(np.linspace(0., len(x) - 1, min(768, len(x)))).astype(int)
        x, y = x[ids] + left, y[ids] + top
        plane = normals[k] @ points[start]
        need(abs(plane) > .25, "unobservable_surface")
        rays = panels.rays(np.c_[x, y], cam)
        depth_inverse = (rays @ normals[k]) / plane
        need((depth_inverse > 0).all(), "behind_camera")
        expected = fb * depth_inverse + cam["d_cx"]
        local = ((rays / depth_inverse[:, None] - points[start]) @ normals.T) / lengths
        cells = np.clip((local[:, np.arange(3) != k] * 4.).astype(int), 0, 3)
        faces.append(_Face(k, y, x, expected, cells[:, 0] * 4 + cells[:, 1]))
    return Probe((cam["height"], cam["width"]), cam["d_cx"], tuple(faces), box.get("method", ""))


def check_q6(q, trusted, cam, box):
    """One-shot consistency test. No trusted Q6 means no confirmation."""
    try:
        return prepare_q6(cam, box)(q, trusted)
    except (*measure.NUMERIC, TypeError) as exc:
        return dict(ok=False, reason=str(exc)[:72] or "invalid_model", faces=[])
