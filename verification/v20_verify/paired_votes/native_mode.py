"""Conservative, single-frame D96 outlier diagnostic using enclosed modes.

Every output is either the untouched centre or a valid Q6 word in its own
15x15 window. Pixels in the same call never supply corrected observations
to one another. No fill of invalid centres or extrapolation at image edges.
"""
import numpy as np


_ONE = 64
_MAX = 96*_ONE
_BAND = _ONE//2
_GAP = 2*_ONE
_R = 7
_SIDE = 2*_R+1
_BATCH = 512
_RING = [i for i in range(25) if i//5 in (0, 4) or i % 5 in (0, 4)]
_DY, _DX = np.ogrid[-_R:_R+1, -_R:_R+1]


def _middle(values, use):
    """Upper order statistic. An empty population returns the D96 sentinel."""
    ordered = np.where(use, values, _MAX)
    ordered.sort(axis=-1)
    ranks = use.sum(axis=-1, keepdims=True)//2
    return np.take_along_axis(ordered, ranks, axis=-1)[..., 0]


def _ring(a):
    tiles = a.reshape(-1, 5, 3, 5, 3).transpose(0, 1, 3, 2, 4)
    return tiles.reshape(-1, 25, 9)[:, _RING]


def _mode(patch, valid):
    # Leave out the central 9x9, where a single erroneous matching cost
    # can affect a whole group. Each remaining 3x3 block gets one vote.
    values, use = _ring(patch), _ring(valid)
    med = _middle(values, use)
    stable = (use & (abs(values-med[..., None]) <= _BAND)).sum(2) >= 5
    first = _middle(med, stable)
    nearby = stable & (abs(med-first[:, None]) <= _BAND)
    mode = _middle(med, nearby)
    # Require three quarters both by block and by valid sample. A dense
    # minority in a few blocks cannot outweigh a spatially supported mode.
    votes = stable & (abs(med-mode[:, None]) <= _BAND)
    same = use & (abs(values-mode[:, None, None]) <= _BAND)
    ok = (votes.sum(1) >= 12) & (4*same.sum((1, 2)) >= 3*use.sum((1, 2)))
    return mode, ok


def _island(open_pixels):
    """Eight-connected reachability. An invalid corridor is a possible exit."""
    seen = np.zeros_like(open_pixels)
    seen[:, _R, _R] = True
    for _ in range(_SIDE):
        vertical = seen.copy()
        vertical[:, 1:] |= seen[:, :-1]
        vertical[:, :-1] |= seen[:, 1:]
        more = vertical.copy()
        more[:, :, 1:] |= vertical[:, :, :-1]
        more[:, :, :-1] |= vertical[:, :, 1:]
        more &= open_pixels
        stopped = (more == seen).all((1, 2))
        seen = more
        if stopped.all():
            break
    border = seen[:, 0] | seen[:, -1] | seen[:, :, 0] | seen[:, :, -1]
    # A winding path that did not converge is never declared closed.
    return seen, stopped & ~border.any(1)


def _batch(q6, valid, x, y):
    yi, xi = y[:, None, None]+_DY, x[:, None, None]+_DX
    # Signed differences, even when a damaged word is 0xffff.
    patch = q6[yi, xi].astype(np.int32)
    good = valid[yi, xi] & (patch > 0) & (patch < _MAX)
    center = patch[:, _R, _R]
    mode, stable = _mode(patch, good)
    ids = np.flatnonzero(stable & (abs(center-mode) >= _GAP))
    if not len(ids):
        return ids, mode[ids]
    diff = patch[ids]-mode[ids, None, None]
    good = good[ids]
    island, closed = _island(~good | (abs(diff) > _BAND))
    actual = island & good
    count = actual.sum((1, 2))
    # Real foreground is costly to erase. Preserve any nearer island with
    # even one additional member, including unobserved space. On the far side, allow a whole
    # erroneous block only when all measured members are strongly far.
    # A genuine sealed aperture and the latter error can be indistinguishable.
    nearer = center[ids] > mode[ids]
    far_block = ~(actual & (diff > -_GAP)).any((1, 2))
    size = island.sum((1, 2))
    ok = (closed & (2*count >= size) & (size <= 11*11)
          & np.where(nearer, size == 1, far_block))
    selected = ids[ok]
    return selected, mode[selected]


def restore(q6, valid, x, y):
    """Read signed 1-D (x,y) addresses and return an independent uint16 vector.

    A 512-address batch has 115,200 sites. All patch-sized work arrays are
    signed int32 or bool. Only the output and address lists scale with N.
    """
    if (not isinstance(q6, np.ndarray) or q6.dtype != np.uint16 or q6.ndim != 2
            or not isinstance(valid, np.ndarray) or valid.dtype != np.bool_
            or valid.shape != q6.shape):
        raise ValueError("q6_and_boolean_mask_required")
    h, w = q6.shape
    if (not all(isinstance(a, np.ndarray) and a.ndim == 1 and a.dtype.kind == "i"
                for a in (x, y)) or x.shape != y.shape):
        raise ValueError("paired_signed_addresses_required")
    if np.any((x < 0) | (x >= w) | (y < 0) | (y >= h)):
        raise ValueError("address_out_of_bounds")
    x, y = x.astype(np.intp, copy=False), y.astype(np.intp, copy=False)
    out = q6[y, x]
    ids = np.flatnonzero(valid[y, x] & (out > 0) & (out < _MAX)
                         & (x >= _R) & (y >= _R) & (x < w-_R) & (y < h-_R))
    for start in range(0, len(ids), _BATCH):
        batch = ids[start:start+_BATCH]
        local, codes = _batch(q6, valid, x[batch], y[batch])
        out[batch[local]] = codes
    return out
