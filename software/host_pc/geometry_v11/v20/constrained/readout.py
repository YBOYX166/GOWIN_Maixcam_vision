"""Compact geometry factors extracted from ONE eight-exposure visit.

The provisional envelope defines correspondences, never a target dimension.
A missing face contributes zero equations. There are no LIVE reads here.
"""
from dataclasses import dataclass
from zlib import crc32

import numpy as np

from ... import measure, panels
from ...joint import lines
from .. import extent, faceprint, hd_probe as hd, hd_evidence, matchcheck
from ..upright import window


@dataclass(frozen=True, repr=False)
class Plane:
    axis: int
    start: int
    rays: np.ndarray
    observed: np.ndarray
    mass: np.ndarray
    cells: int

    def discrepancy(self, vertices, fb):
        # Affine inverse depth plane intersected at the *same* physical rays.
        # Never match the measured points to a different projected face.
        normal = vertices[lines.BITS[self.axis]] - vertices[0]
        denominator = normal @ vertices[self.start]
        panels.need(abs(denominator) > .01, "grazing_plane")
        e = fb * (self.rays @ normal) / denominator - self.observed
        # Bounded influence for a whole slab of coherent but incompatible Q6.
        # This is used only while fitting. The independent veto remains exact.
        return self.mass * e / np.hypot(.12, e*.4)


def planes(first, cam, seed):
    """Geometrically visible windows. No cut on depth error to the seed."""
    patch, _ = window.support(seed, cam)
    visible = lines.facing(np.asarray(seed["corners"]), cam)
    output = []
    dy, dx = np.mgrid[-5:6:5, -5:6:5].reshape(2, 9)
    for face in patch.faces:
        row = face.y[:, None] + dy
        col = face.x[:, None] + dx
        panels.need((row >= 0).all() and (row < hd.HD[0]).all() and
                    (col >= 0).all() and (col < hd.HD[1]).all(), "clipped_cells")
        # The frozen estimator's observed upper median and sparse ±5px
        # halo, evaluated only where a complete support could be visible.
        q = matchcheck._anchor([f[row, col] for f in first])
        mid = q[:, 4].astype(np.int32)
        near = abs(q - mid[:, None]) <= 64
        support = ((mid > 0) & (((q > 0) & near).sum(1) >= 5) &
                   (((q > 0) & ~near).sum(1) < 2))
        counts = np.bincount(face.cells[support], minlength=16)
        occupied = int(np.count_nonzero(counts))
        if support.sum() < 12 or occupied < 2:
            continue
        rays = panels.rays(np.c_[face.x[support], face.y[support]], cam)
        # One effective observation per non-empty physical region.
        weight = np.sqrt(1./counts[face.cells[support]])
        start = int(lines.BITS[face.axis]) if visible[1, face.axis] else 0
        output.append(Plane(face.axis, start, rays, mid[support]/64.-cam["d_cx"],
                            weight, occupied))
    return tuple(output)


@dataclass(frozen=True, repr=False)
class Visit:
    cam: dict
    signatures: tuple
    initial: dict
    ordinary: bool
    reason: str
    constraints: tuple
    contour: object
    train: object
    check: object

    def describe(self):
        return dict(proposal=self.initial, original_available=self.ordinary, reason=self.reason,
                    planes=[(p.axis, len(p.observed), p.cells) for p in self.constraints],
                    edges=len(np.unique(self.contour.edges, axis=0))
                    if self.contour is not None else 0)

    def discrepancy(self, corners, fb):
        residual = [p.discrepancy(corners, fb) for p in self.constraints]
        if self.contour is not None:
            edge = self.contour
            uv = lines.projection(corners, self.cam)
            err = edge.distance(uv)
            # A shadow on the ground may lie outside the true contact.
            # The outside silhouette thus gives only an upper bound there.
            contact = ((edge.edges[:, 0] | edge.edges[:, 1]) & 1) == 0
            if contact.any():
                a, b = edge.edges[contact].T
                origin = uv[:, a]
                step = uv[:, b] - origin
                inside = uv.mean(1)[:, None] - origin
                sign = step[..., 0]*inside[..., 1] - step[..., 1]*inside[..., 0]
                err[:, contact] = np.where(err[:, contact]*sign > 0., err[:, contact], 0.)
            robust = np.sqrt(2./(np.hypot(1., err/.75) + 1.))
            # Cap the mass of a correlated run. 14 samples on one edge do
            # not measure 14 different edge locations independently.
            residual.append((err * robust / (edge.spread * np.sqrt(7.))).ravel())
        panels.need(residual, "unobserved_visit")
        return np.concatenate(residual)


def _partial(p, cam):
    """Fallback for an unlocalized rim. For initialization only.

    Height can be estimated coarsely from the occupied vertical interval,
    while the observed wall hinge still supplies both horizontal directions.
    This proposal never masquerades as a passing original observation.
    """
    ends = p.ends()
    angle, crease, code, _, _ = p.rib(ends)
    approx = p.s.ground.h - p.t * p.b / p.d0
    panels.need(approx > 0., "missing_height")
    return dict(hd.geometry(dict(corners=p.pose(ends, angle, crease, code, approx).points()), cam),
                method="walls")


def prepare(first, cam):
    """Read only native STILL exposures. Never retain references to their buffers."""
    cam = hd.camera(cam, require_hd=True)
    hd_evidence.validate(first)
    signatures = tuple(crc32(f[key].tobytes()) for f in first
                       for key in ("raw_left", "raw_right"))
    panels.need(len(set(signatures)) == 16, "aliased_exposures")
    reason = "ok"
    try:
        p = extent.Occupancy(extent.Scene(first, cam))
        try:
            vertices = p.start().points()
            seed = dict(hd.geometry(dict(corners=vertices), cam), method="walls")
        except measure.NUMERIC as ex:
            reason = str(ex)[:96]
            seed = _partial(p, cam)
    except measure.NUMERIC as ex:
        return Visit(cam, signatures, None, False, str(ex)[:96], (), None, None, None)
    train = faceprint.average([first[:4]])[0]
    check = faceprint.average([first[4:]])[0]
    try:
        contour = lines.extract(train, np.asarray(seed["corners"]), cam, radius=3.)
    except measure.NUMERIC:
        contour = None
    factors = planes(first, cam, seed)
    return Visit(cam, signatures, seed, reason == "ok", reason, factors, contour, train, check)
