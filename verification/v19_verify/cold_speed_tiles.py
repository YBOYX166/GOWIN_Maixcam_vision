"""One canonical native ray per seven-pixel tile, offline experiment only."""
import cv2
import numpy as np

from geometry_v11 import panels
from geometry_v11.joint import bundle, lines
from geometry_v11.panels import need


def reference(key, residual, good):
    order = np.lexsort((residual, key))
    order = order[good[order]]
    _, start, length = np.unique(key[order], return_index=True, return_counts=True)
    return order[start[length >= 3]+length[length >= 3]//2]


def select(key, residual, good, x, y):
    """Exact upper median in ascending (tile, residual, raster) order.

    x,y are unique raster-ordered positions from nonzero. Restriction to a
    tile preserves their raster order as (y % 7, x % 7). Good residuals have
    abs < 1, so the +inf padding can never tie with a real sample.
    """
    if len(key) < 512:
        return reference(key, residual, good)
    ids = np.flatnonzero(good)
    cells = key[ids]
    counts = np.bincount(cells)
    tiles = np.flatnonzero(counts >= 3)
    if not len(tiles):
        return np.empty(0, np.intp)
    row = np.zeros(len(counts), np.intp)
    row[tiles] = 1+np.arange(len(tiles))
    at = (y[ids] % 7)*7+x[ids] % 7
    index = np.full((len(tiles)+1, 49), len(key), np.intp)
    index[row[cells], at] = ids
    indices = index[1:]
    order = np.argsort(np.append(residual, np.inf)[indices], axis=1, kind="stable")
    rows = np.arange(len(tiles))
    return indices[rows, order[rows, counts[tiles]//2]]


def quantized_observations(cam, vertices, q, valid):
    """joint.bundle counterpart. Only per-tile selection is replaced."""
    fb = cam["fx"]*cam["baseline_mm"]
    normals, _ = lines.basis(vertices)
    front = lines.facing(vertices, cam)
    indices = np.where(front[1], lines.BITS, 0)
    xy = panels.project(vertices, cam)
    samples = []
    counts = np.zeros(3, int)
    for k, b in enumerate(lines.BITS):
        if not front[:, k].any():
            continue
        p = indices[k]
        s, t = lines.BITS[lines.BITS != b]
        quad = xy[p+np.array([0, s, s+t, t])]
        x0, y0 = np.maximum(0, np.floor(quad.min(0)).astype(int)-2)
        x1, y1 = np.minimum(q.shape[::-1], np.ceil(quad.max(0)).astype(int)+3)
        if min(x1-x0, y1-y0) < 12:
            continue
        window = np.zeros((y1-y0,x1-x0), "u1")
        cv2.fillConvexPoly(window, np.rint((quad-[x0,y0])*32).astype("i"), 1, shift=5)
        margin = cv2.distanceTransform(window, cv2.DIST_L2, 5)
        if margin.max() <= 5.5:
            continue
        y, x = np.nonzero((margin >= min(9., max(5., .56*margin.max()))) & valid[y0:y1, x0:x1])
        x, y = x+x0, y+y0
        if len(x) < 16:
            continue
        orient = normals[k]
        dist = orient@vertices[p]
        if abs(dist) < 1.:
            continue
        ray = panels.rays(np.c_[x,y], cam)
        measured = q[y,x].astype(np.float64)/64.-cam["d_cx"]
        plane = fb*orient/dist
        residual = measured-ray@plane
        good = (abs(residual) < 1.) & (measured > 0.)
        if good.sum() < max(16, .42*len(x)):
            continue
        sigma = np.clip(1.4826*np.median(abs(residual[good]-np.median(residual[good]))), .08, .45)
        key = (y//7)*((q.shape[1]+6)//7)+x//7
        subset = select(key, residual, good, x, y)
        if len(subset) < 3:
            continue
        counts[k] = len(subset)
        incidence = np.median(abs(ray[subset]@orient))
        weight = np.sqrt(min(1., 42./len(subset))*min(1., incidence/.45))
        weight /= np.hypot(.07, sigma*.65)
        samples.append(np.c_[ray[subset], np.full(len(subset), k),
                             measured[subset], np.full(len(subset), weight)])
    need(samples, "unsupported_volume")
    points = np.vstack(samples)
    return bundle.Interior(indices, points[:, :4], points[:, 4], points[:, 5], tuple(map(int, counts)))
