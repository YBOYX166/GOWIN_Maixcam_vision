"""Spatial representatives for an independent open-wall re-entry experiment.

Only whole-window native Q6 samples can nominate a ray. Neither temporal
half is inspected when selecting the sample. The held-out tests, partition,
surface count, optical witnesses and new-frame challenge remain unchanged.
No result from this file may publish dimensions.
"""
from geometry_v11 import panels
from geometry_v11.panels import need
from geometry_v11.v19 import wall_fast
import numpy as np


def representatives(q, usable, policy, *, principal_offset=None):
    """One native ray per occupied cell, in raster order, without interpolation.

    center keeps the upper sample median bit-for-bit. In the presence of
    ties it chooses the ray nearest to the cell center. medoid searches for
    an actual observation nearest the spatial centroid among BOTH middle
    order statistics. Equal distances prefer the upper median, then the
    raster index. No fallback to a weaker non-median sample is allowed.
    """
    need(policy in ("center", "medoid"), "wall selector")
    need(q.shape == usable.shape == (480, 640) and q.dtype == np.uint16
         and usable.dtype == np.bool_, "VGA evidence")
    flat = np.flatnonzero(usable & (q < 6144) & (q > 0))
    need(flat.size >= 256, "no_native_pair")
    cell = wall_fast._cells()[flat]
    code = q.ravel()[flat].astype("i4")
    count = np.bincount(cell, minlength=4800)
    keep = np.flatnonzero(count >= 4)
    order = np.argsort(cell * 8192 + code)
    start = np.cumsum(count) - count
    upper = np.full(4800, -1, dtype="i4")
    original = order[start[keep] + count[keep]//2]
    upper[keep] = code[original]
    lower = upper.copy()
    if policy == "medoid":
        lower[keep] = code[order[start[keep] + (count[keep]-1)//2]]
    eligible = (code == upper[cell]) | (code == lower[cell])
    sites, bins = flat[eligible], cell[eligible]
    v, u = np.divmod(sites, 640)
    if policy == "center":
        dx = 2*(u % 8)-7
        dy = 2*(v % 8)-7
    else:
        # Within one cell all candidates have the same divisor. Compare
        # integer numerators so exact ties are architecture-independent.
        y, x = np.divmod(flat, 640)
        sx = np.bincount(cell, x % 8, minlength=4800).astype("i8")
        sy = np.bincount(cell, y % 8, minlength=4800).astype("i8")
        dx = (u % 8)*count[bins] - sx[bins]
        dy = (v % 8)*count[bins] - sy[bins]
    penalty = (dx*dx + dy*dy)*2 + (code[eligible] != upper[bins])
    # The final six bits contain the local raster index.
    key = penalty*64 + 8*(v % 8) + u % 8
    first = np.full(4800, np.iinfo(np.int64).max, "i8")
    np.minimum.at(first, bins, key)
    offset = first[keep] % 64
    out = (keep//80*8 + offset//8)*640 + keep%80*8 + offset%8
    need(len(out) == len(sites[key == first[bins]]) and np.all(usable.ravel()[out]),
         "incorrect selected cells")
    if principal_offset is not None:
        # A tied change of ray in a cell that straddles the left epipolar
        # border can change the set of admissible cells. Preserve the
        # original ray if either admissibility decision would change.
        d = q.ravel()[out]/64. - principal_offset
        prior = flat[original]
        prev_d = code[original]/64. - principal_offset
        allowed = (d > 3.) & (out % 640 > d+3.)
        was_allowed = (prev_d > 3.) & (prior % 640 > prev_d+3.)
        out = np.where(allowed == was_allowed, out, prior)
    return out


def tiles(ev, cam, policy):
    q, usable = ev.observed
    flat = representatives(q, usable, policy, principal_offset=cam["d_cx"])
    y, x = np.divmod(flat, 640)
    d = q.ravel()[flat]/64. - cam["d_cx"]
    valid = (d > 3.) & (x > d+3.)
    need(valid.sum() >= 26, "too_few_planar_cells")
    uv = np.column_stack([x, y])[valid]
    return uv, panels.rays(uv, cam), d[valid]
