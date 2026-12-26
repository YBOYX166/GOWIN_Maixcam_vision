"""Exact VGA support-plane numerics, without retaining burst evidence.

The original solver owns the seed, all gates, and both temporal half checks.
The only persistent tables are pixel-to-cell addresses and two camera limits.
"""
from functools import lru_cache

import numpy as np

from .. import field_support as fs
from ..optics import support
from ..panels import need


@lru_cache(maxsize=1)
def _cells():
    # Both the first and last column of the final partial cell must vote.
    cell = np.arange(480, dtype=np.intp)[:, None] // 12 * 54 + np.arange(640, dtype=np.intp) // 12
    return np.frombuffer(cell.tobytes(), dtype=np.intp)


@lru_cache(maxsize=1, typed=True)
def _limits(fb, offset):
    # Exactly reproduce float32 comparison at strict boundaries. Taking the
    # floor of a camera-derived real threshold can include one extra Q6 code.
    d = np.arange(65536, dtype="f") / 64. - offset
    eligible = np.flatnonzero(fs.measurable(d, fb))
    if not len(eligible):
        return np.uint16(1), np.uint16(0)
    return np.uint16(eligible[0]), np.uint16(eligible[-1])


def sample(evidence, slot, cam):
    """One native winner per occupied cell, in canonical order."""
    code = evidence.items[slot]["disp_q"]
    votes = evidence.pool[slot]
    if (type(code) is not np.ndarray or type(votes) is not np.ndarray
            or code.dtype != np.uint16 or votes.dtype != np.uint8
            or code.shape != (480, 640) or votes.shape != code.shape
            or evidence.med.shape[1:] != code.shape):
        return support._sample(evidence, slot, cam)
    fb = cam["fx"] * cam["baseline_mm"]
    offset = cam["d_cx"]
    low, high = _limits(fb, offset)
    positions = np.flatnonzero((votes > 0) & (code >= low) & (code <= high))
    cells = _cells()[positions]
    rng = np.random.default_rng(44013)
    # Draw exactly once per eligible pixel, in raster order. Subsequent
    # random triples depend on this draw count as well as the winner order.
    priority = rng.random(len(positions))
    priority += votes.ravel()[positions]
    best = np.zeros(54 * 40)
    np.maximum.at(best, cells, priority)
    tops = np.flatnonzero(priority == best[cells])
    need(len(tops) >= 75, "sparse_confirmed_floor")
    keep = tops[np.unique(cells[tops], return_index=True)[1]]
    y, x = np.divmod(positions[keep], 640)
    d = (code[y, x].astype("f") / 64. - offset).astype(float)
    return x, y, d, rng


def score(r, pv, cols, errs, wt):
    """Preserve 192-wide GEMM and reduction order, reuse the residual tile."""
    tile = r @ pv.T.astype("f")
    tile -= cols
    tile /= errs
    tile *= tile
    np.subtract(1., tile, out=tile)
    np.maximum(0., tile, out=tile)
    return tile.T @ wt
