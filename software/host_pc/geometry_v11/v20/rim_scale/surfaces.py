"""Metric rulers from patches of actually trusted FPGA Q6 samples only."""
from dataclasses import dataclass

import cv2
import numpy as np
from udp_contest_v9 import DTYPE, reliable

from ... import panels
from ...panels import need


@dataclass(frozen=True)
class Plane:
    vector: np.ndarray       # d-d_cx = ray @ vector
    folds: np.ndarray        # independent spatial tiles for extrapolation checks
    scatter: float
    patches: int
    fraction: float

    def points(self, uv, cam):
        """Lift corresponding observations in EACH camera onto this plane.

        No xL-xR triangulation. Both rays receive their depth only from
        the FPGA-derived plane; opposite-image projection is a veto.
        """
        fb = cam["fx"]*cam["baseline_mm"]
        points = []
        for eye in (0, 1):
            origin = np.array([cam["baseline_mm"]*eye, 0., 0.])
            pixels = uv[eye].reshape(-1, 2) + [eye*cam["d_cx"], 0.]
            rays = panels.rays(pixels, cam)
            d = rays @ self.vector
            need(np.all((d > 2.) & (d+cam["d_cx"] < 96.)), "outside_search")
            need(np.max(abs(rays @ (self.folds[0]-self.folds[1]))) <= .35, "extrapolation")
            xyz = origin + rays * ((fb-origin@self.vector)/d[:, None])
            points.append(xyz.reshape(*uv[eye].shape[:-1], 3))
        both = np.asarray(points)
        for eye in (0, 1):
            err = panels.project(both[1-eye], cam, eye)-uv[eye]
            need(abs(err[..., 0]).max() <= 1.25 and np.median(abs(err[..., 0])) <= .75,
                 "corner_plane_mismatch")
        return both


def eyes(frames, cam):
    size = cam.get("height", 480), cam.get("width", 640)
    need(size in ((480, 640), (720, 1280)) and len(frames) == 8 and
         all(f.shape == size and f.dtype == DTYPE and not f.flags.writeable for f in frames),
         "immutable_native_burst")
    # Two independent optical averages and untouched Q6 addresses.
    return tuple(tuple(sum((f[key].astype("f") for f in group))*.25
                       for key in ("left", "right")) for group in (frames[:4], frames[4:]))


def _positions(uv, shape, floor):
    h, w = shape
    lo = np.floor(uv.min(0)).astype(int)
    hi = np.ceil(uv.max(0)).astype(int)
    if floor:
        pad = max(15, int(.25*(hi[0]-lo[0])))
        x0, x1 = max(1, lo[0]-pad), min(w-1, hi[0]+pad)
        y0, y1 = hi[1]+9, min(h-2, hi[1]+int(np.clip(hi[1]-lo[1], 62, 150)))
        need(y1-y0 >= 28, "missing_floor_strip")
        y, x = np.mgrid[y0:y1, x0:x1]
        return np.column_stack([x.ravel(), y.ravel()])
    x0, y0 = np.maximum(lo-2, 0)
    x1, y1 = np.minimum(hi+3, [w, h])
    mask = np.zeros((y1-y0, x1-x0), np.uint8)
    cv2.fillConvexPoly(mask, np.rint((uv-[x0, y0])*32).astype("i"), 1, shift=5)
    # Protect the 11x11 matching footprint and the seed's contour uncertainty.
    y, x = np.nonzero(cv2.distanceTransform(mask, cv2.DIST_L2, 5) >= 8.)
    return np.column_stack([x+x0, y+y0])


def _median(q, valid):
    ordered = np.sort(np.where(valid, q, 65535), axis=0)
    index = (valid.sum(0)-1)//2
    return ordered[np.maximum(index, 0), np.arange(q.shape[1])].astype(float)


def _sample(frames, uv, cam):
    need(len(uv) >= 128, "thin_patch")
    uv = uv[::max(1, (len(uv)+4095)//4096)]
    x, y = uv.T
    q, flags = (np.stack([f[key][y, x] for f in frames]) for key in ("disp_q", "conf"))
    observed = reliable(q, flags)
    good = (observed.sum(0) >= 5) & (observed[:4].sum(0) >= 2) & (observed[4:].sum(0) >= 2)
    temporal_delta = _median(q[:4], observed[:4]) - _median(q[4:], observed[4:])
    good &= abs(temporal_delta) <= 16.
    measurements = _median(q, observed)/64.-cam["d_cx"]
    good &= measurements > 2.
    fraction = float(good.mean())
    need(fraction >= .25 and good.sum() >= 72, "untrusted_interior")
    return uv[good], measurements[good], fraction


def _fit(rays, d, weights):
    need(len(d) >= 30, "sparse_plane")
    w = weights
    for _ in range(6):
        p = np.linalg.solve((rays.T*w)@rays, (rays.T*w)@d)
        w = weights / np.maximum(1., abs(rays@p-d)/.15)
    return p


def witness(frames, cam, vertices, expected_axis, *, floor):
    """A free affine fit, without using the candidate dimensions or range."""
    uv = panels.project(vertices, cam)
    region = _positions(uv, frames[0].shape, floor)
    pixels, disparity, fraction = _sample(frames, region, cam)
    rays = panels.rays(pixels, cam)
    keys = pixels//8
    _, inv, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    weights = 1./counts[inv.ravel()]
    need(len(counts) >= 10, "few_spatial_tiles")
    p = _fit(rays, disparity, weights)
    error = abs(rays@p-disparity)
    scatter = float(np.median(error))
    need(scatter <= .18 and (error < .40).mean() >= .72, "nonplanar_q6")
    good = error < .40
    # A gradient from a single row of pixels must not constrain a plane.
    need(np.ptp(pixels[good], axis=0).min() >= 12., "one_dimensional_patch")
    normal = p/np.linalg.norm(p)
    need(abs(normal@expected_axis) > np.cos(np.deg2rad(10.)), "orientation_conflict")
    fold = keys.sum(1) % 2
    halves = []
    for k in (0, 1):
        part = fold == k
        halves.append(_fit(rays[part], disparity[part], weights[part]))
    return Plane(p, np.array(halves), scatter, len(counts), fraction)
