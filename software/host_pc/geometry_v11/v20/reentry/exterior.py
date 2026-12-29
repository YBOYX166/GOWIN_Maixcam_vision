"""Test two competing physical explanations for each *vertical* silhouette.

A printed stripe on a planar wall can be a very strong matched image edge.
Outside a true contour, a background ray should be farther than both the
silhouette and the extrapolated wall at the same pixel. Abstain when a half
of the burst has no returns. Do not count missing data as free space.
"""
import numpy as np

from ...joint import lines
from ...panels import need


def _coordinates(corners, cam, edge, shape):
    h, w = shape
    first, last = edge
    uv = lines.projection(corners, cam)[0]
    start, finish = uv[first], uv[last]
    delta = finish - start
    length = np.linalg.norm(delta)
    need(length > 6., "unresolved_outer_edge")
    normal = delta[[1, 0]] * [1., -1.] / length
    if normal @ (start - uv.mean(0)) < 0:
        normal = -normal
    # Match the existing 11..26 pixel exterior, including the ZNCC halo.
    # Sample distinct integer pixels; no interpolation of native evidence.
    t = np.linspace(.25, .75, max(8, int(length * .5)), endpoint=False)
    p = start + t[:, None] * delta
    xy = np.rint(p[:, None] + np.arange(11, 27)[:, None] * normal).astype(int)
    x, y = xy.transpose(2, 0, 1)
    inside = (x >= 3) & (x < w - 3) & (y >= 3) & (y < h - 3)
    idx = np.flatnonzero(inside)
    x, y = x[inside], y[inside]
    _, unique = np.unique(y * w + x, return_index=True)
    x, y = x[unique], y[unique]
    at = idx[unique] // 16
    band = (at * 8) // len(t)
    fb = cam["fx"] * cam["baseline_mm"]
    front = fb*((1.-t[at])/corners[first, 2] + t[at]/corners[last, 2])
    # The adjacent visible wall has the same bit (2 or 4) as vertex 0.
    face = (first & 6) ^ 6
    need(face in (2, 4), "unresolved_silhouette")
    axis = corners[face] - corners[0]
    offset = float(axis @ corners[0])
    need(abs(offset) > 1.e-6, "edge_on_plane")
    plane = (axis[0]*(x-cam["cx"])/cam["fx"] +
             axis[1]*(y-cam["cy"])/cam["fy"] + axis[2]) * (fb/offset)
    return x, y, band, np.minimum(front, plane) + cam["d_cx"]


def _vote(q, valid, samples):
    x, y, segment, bound = samples
    obs = q[y, x].astype(float)/64.
    usable = valid[y, x] & (obs > 0.) & (obs < 96.) & (x-obs >= 3.)
    # The original exterior veto allows 0.5 px of disparity error.
    farther = usable & (obs < bound - .5)
    votes = np.bincount(segment[usable], minlength=8)
    away = np.bincount(segment[farther], minlength=8)
    covered = votes >= 4
    separated = covered & (2 * away > votes)
    return dict(covered=int(covered.sum()), separated=int(separated.sum()),
                valid=int(usable.sum()), behind=int(farther.sum()))


def observe(model, cam, evidence):
    corners = np.asarray(model["corners"], dtype=float)
    need(corners.shape == (8, 3) and np.isfinite(corners).all()
         and (corners[:, 2] > 0.).all(), "invalid_cuboid")
    need(lines.facing(corners, cam)[0, 1:].all(), "two_walls_required")
    rows = []
    for a, b, outer in lines.visible(corners, cam):
        if outer and a ^ b == 1:
            grid = _coordinates(corners, cam, (a, b), evidence.med.shape[1:])
            halves = [_vote(evidence.med[i], evidence.pairs[i], grid) for i in (1, 2)]
            rows.append(dict(edge=[a, b], halves=halves))
    need(len(rows) == 2, "unresolved_silhouette")
    return rows


def verify(rows):
    need(len(rows) == 2 and all(len(r["halves"]) == 2 for r in rows),
         "unresolved_silhouette")
    for row in rows:
        for half in row["halves"]:
            need(half["covered"] >= 4, "unobserved_background")
            need(half["separated"] >= 4 and 2 * half["separated"] > half["covered"],
                 "unverified_contour")
