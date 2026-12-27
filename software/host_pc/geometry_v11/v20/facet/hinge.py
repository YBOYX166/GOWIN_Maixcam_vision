"""Joint facet nomination for a folded, finite foreground.

The measured code on a convex corner is the lower envelope of the affine
predictions of two visible planes. A narrow side may have no planar tile
large enough to seed independently.
"""
import cv2
import numpy as np

from ... import measure
from ...panels import need
from . import surface


def isolated(view, extended):
    # Mark only rays locally contained in a broad measured support.
    # No up direction, room depth or separate empty-room reference.
    if not extended:
        return
    other = np.zeros(len(view.uv), bool)
    for p in extended:
        layer = np.zeros(len(view.uv), np.uint8)
        layer[p.idx] = 1
        grid = np.zeros(view.shape, np.uint8)
        grid[view.keep] = layer
        near = cv2.dilate(grid, np.ones((7, 7), np.uint8))[view.keep]
        pred = view.fb*(view.rays@p.normal)/p.offset
        other |= (near != 0) & (abs(pred-view.code) < max(.4, 5.*p.noise))
    active = np.zeros(view.shape, np.uint8)
    active[view.keep] = ~other
    core = cv2.boxFilter(active, -1, (5, 5), normalize=False) >= 14
    _, lab, stats, _ = cv2.connectedComponentsWithStats(core.astype("u1"), connectivity=8)
    for index in np.argsort(-stats[1:, 4])[:8]+1:
        x, y, w, h, area = stats[index]
        if area < 65 or min(w, h) < 7 or area < .24*w*h:
            continue
        if x <= 1 or y <= 1 or x+w >= view.shape[1]-1 or y+h >= view.shape[0]-1:
            continue
        mask = cv2.dilate((lab == index).astype("u1"), surface.KERNEL)
        ids = np.flatnonzero((mask[view.keep] != 0) & ~other)
        if len(ids) >= 65:
            yield ids


def piece(view, ids, p):
    size = np.linalg.norm(p)
    need(size > 1.e-8 and len(ids) >= 22, "short_unresolved")
    uv = view.uv[ids]
    limits = np.array([uv.min(0), uv.max(0)])
    need(min(limits[1]-limits[0]) >= 10, "short_unresolved")
    return surface.Plane(ids, p/size, view.fb/size,
                         float(np.median(abs(view.rays[ids]@p-view.code[ids]))), limits)


def hinge(view, ids):
    small = ids[::max(1, len(ids)//1400)]
    r, d = view.rays[small], view.code[small]
    # Sweep crease locations only to lift a pair into 3D. Subsequent joint
    # fitting imposes no vertical-image-line or known-bearing constraint.
    loc = np.percentile(r[:, 0], np.linspace(6., 94., 25))
    trials = []
    for m in loc:
        X = np.column_stack([r, -abs(r[:, 0]-m)])
        w = np.ones(len(d))
        for _ in range(4):
            A = (X.T*w)@X
            if np.linalg.cond(A) > 1.e8:
                break
            coeff = np.linalg.solve(A, (X.T*w)@d)
            residual = abs(X@coeff-d)
            w = 1./np.hypot(1., residual/.12)
        else:
            if coeff[3] <= 0.:
                continue
            h = np.array([1., 0., -m])*coeff[3]
            a, b = coeff[:3]+h, coeff[:3]-h
            cosine = abs(a@b)/(np.linalg.norm(a)*np.linalg.norm(b)+1.e-12)
            if cosine > .60:
                continue
            cost = [np.median(residual[mask]) for mask in (r[:, 0] < m, r[:, 0] >= m)
                    if np.count_nonzero(mask) >= 12]
            if len(cost) == 2:
                trials.append((sum(cost)+.10*cosine, a, b))
    if not trials:
        return
    _, a, b = min(trials, key=lambda row: row[0])
    u, v = view.rays[ids]@a, view.rays[ids]@b
    keep = abs(np.minimum(u, v)-view.code[ids]) < .39
    yield piece(view, ids[keep & (u < v)], a), piece(view, ids[keep & (u >= v)], b)


def candidates(view, large):
    for ids in isolated(view, large):
        try:
            yield from hinge(view, ids)
        except measure.NUMERIC:
            continue
