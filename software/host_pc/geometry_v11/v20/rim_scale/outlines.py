"""Localize actual rectified contours, explicitly suppressing collapsed edges.

No pixel correspondence search. A matched outline is two observed image
lines, not a new source of depth. The seed only defines local search strips.
"""
from dataclasses import dataclass

import numpy as np

from ...joint import lines
from ...optics import edgels
from ...panels import need


@dataclass(frozen=True)
class Rim:
    fixed: int
    side: int
    axis: int
    # Slots are 0/1 along the observed span. Coordinates are
    # [eye, observed slot, bottom/top, x/y]; a missing side is not imputed.
    slots: tuple
    uv: np.ndarray
    corners: np.ndarray


def _line(derivative, offsets, t, keep, u, normal, scan):
    """Fit each eye independently, require common polarity and spatial support."""
    response = np.clip(derivative/20., -1., 1.)*keep[None, :, None]
    levels = np.arange(-scan, scan+.01, .5)
    slopes = np.arange(-3., 3.01, 1.5)
    shifts = levels[None, :, None] + slopes[:, None, None]*(t-.5)
    ix = np.rint((shifts-offsets[0])*2.).astype(int)
    data = response[:, np.arange(len(t)), np.clip(ix, 0, offsets.size-1)]
    votes = np.stack([np.maximum(0., data), np.maximum(0., -data)], axis=1).mean(-1)
    votes *= np.exp(-.5*(levels/(scan*1.1))**2)
    best = votes.max(axis=(2, 3))
    sign = int(np.argmax(best.min(0)))
    if best[:, sign].min() < .32:
        return None

    shifts_by_eye = []
    active = []
    for eye in range(2):
        vi = votes[eye, sign]
        ai, k = np.unravel_index(vi.argmax(), vi.shape)
        # Two similarly strong separated step responses (e.g. a stripe
        # next to an outline) cannot provide a unique corner.
        competitor = votes[eye, :, :, abs(levels-levels[k]) >= 2.5]
        if competitor.size and competitor.max() >= .95*vi[ai, k]:
            return None
        profile = derivative[eye] * (1.-2.*sign)
        weight = np.maximum(profile, 0.)**2
        weight *= abs(offsets-shifts[ai, k, :, None]) <= 2.
        centre = (weight @ offsets)/np.maximum(1e-9, weight.sum(1))
        good = (weight.max(1) >= 6.**2) & keep
        shifts_by_eye.append(centre)
        active.append(good)
    x = np.column_stack([np.ones(len(t)), t-.5])
    support = np.logical_and(*active)
    if support.sum() < len(t)*.4:
        return None
    equations = []
    for eye, shift in enumerate(shifts_by_eye):
        weight = support.astype(float)
        for _ in range(4):
            beta = np.linalg.solve((x.T*weight)@x, (x.T*weight)@shift)
            residual = abs(x@beta-shift)
            weight = support / np.maximum(1., residual/.35)
        ok = support & (residual <= .75)
        if (ok.sum() < len(t)*.4 or np.ptp(t[ok]) < .52 or
                np.max(abs(beta[0]+beta[1]*np.array([-.5, .5]))) > scan+.5):
            return None
        ends = u[eye]+(beta[0]+beta[1]*np.array([-.5, .5]))[:, None]*normal[eye]
        d = ends[1]-ends[0]
        n = d[[1, 0]]*[-1., 1.]/np.linalg.norm(d)
        equations.append(np.r_[n, -n@ends[0]])
    return np.asarray(equations)


def _intersect(a, b):
    xyw = np.cross(a, b)
    need(abs(xyw[:, 2]).min() > .26, "acute_corner")
    p = xyw[:, :2]/xyw[:, 2:]
    need(abs(p[0, 1]-p[1, 1]) <= .80, "vertical_corner_conflict")
    return p


def detect(vertices, cam, eyes):
    uv = lines.projection(vertices, cam)
    # A closely paired ridge and silhouette are one unresolved landmark.
    _, partner, _, _, mixed = edgels.outline(vertices, cam)
    pairs = partner.reshape(-1, 2, 2)[mixed == 0, :, 0]
    need(len(pairs) >= 3, "unresolved_outline")
    unique = uv[:, pairs]
    radius = float(np.clip(round(4*np.sqrt(cam["fx"]/600.)), 4., 7.))
    _, normals, t, valid, deriv, offsets, length = edgels.profiles(
        eyes, unique.reshape(2, -1, 2), radius+1.5, count=31)
    observed = {}
    for i, pair in enumerate(pairs):
        if length[i] < 12.:
            continue
        result = _line(deriv[:, i], offsets, t, valid[i], unique[:, i], normals[:, i], radius)
        if result is not None:
            observed[tuple(sorted(pair))] = result

    faces = []
    for side, fixed in zip(*np.nonzero(lines.facing(vertices, cam)), strict=True):
        if not fixed:
            continue
        axis = 3-int(fixed)
        lo = int(side)*int(lines.BITS[fixed])
        hi = lo+int(lines.BITS[axis])
        if (lo, hi) not in observed or (lo+1, hi+1) not in observed:
            continue
        slots, values = [], []
        for slot, k in enumerate((lo, hi)):
            if (k, k+1) not in observed:
                continue
            vertical = observed[k, k+1]
            try:
                p = np.stack([_intersect(vertical, observed[lo+j, hi+j]) for j in (0, 1)], axis=1)
                need(np.linalg.norm(p-uv[:, [k, k+1]], axis=2).max() <= radius*1.5,
                     "corner_extrapolation")
            except ValueError:
                continue
            slots.append(slot)
            values.append(p)
        if slots:
            faces.append(Rim(int(fixed), int(side), axis, tuple(slots), np.stack(values, axis=1),
                             vertices[[lo, lo+1, hi+1, hi]]))
    return faces, len(observed)


def confirmed(vertices, cam, halves):
    """Only retain verticals independently resolved in both halves."""
    first, n = detect(vertices, cam, halves[0])
    last, m = detect(vertices, cam, halves[1])
    second = {(r.fixed, r.side):r for r in last}
    stable = []
    for a in first:
        b = second.get((a.fixed, a.side))
        if b is None:
            continue
        slots, uv = [], []
        for j, slot in enumerate(a.slots):
            if slot not in b.slots:
                continue
            left, right = a.uv[:, j], b.uv[:, b.slots.index(slot)]
            if np.linalg.norm(left-right, axis=2).max() <= 1.:
                slots.append(slot)
                uv.append(.5*(left+right))
        if slots:
            stable.append(Rim(a.fixed, a.side, a.axis, tuple(slots), np.stack(uv, axis=1), a.corners))
    return stable, min(n, m)
