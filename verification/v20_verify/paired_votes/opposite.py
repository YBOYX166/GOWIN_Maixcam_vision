"""Current-frame Q6 medoids on symmetric pairs of rays, never a depth model.

The caller supplies sampling addresses for efficiency. A query's result is
invariant to the requested set and its order. The filter has no RGB, shape,
history, sharing, labels or control branch. All outputs are actual raw codes.
"""
import numpy as np

# Use four axial/diagonal directions and four oblique ones. Cells are sampled
# in opposite pairs; for a plane, disparity at the midpoint is the mean of
# the two endpoint disparities. Midpoints VOTE but are never written.
DIRECTIONS = np.array([(2, 0), (2, 1), (2, 2), (1, 2),
                       (0, 2), (-1, 2), (-2, 2), (-2, 1)], dtype=np.int32)
RINGS = (2, 4, 8, 12)
OFFSETS = (DIRECTIONS[None] * np.array(RINGS, np.int32)[:, None, None])//2
Q_MAX = 96*64
FAMILY = 24  # 3/8 px; same-frame endpoint agreement
GAP = 2*FAMILY
STRIPE = 1024


def checked(q, valid, x, y):
    if not (isinstance(q, np.ndarray) and q.ndim == 2 and q.dtype == np.uint16
            and isinstance(valid, np.ndarray) and valid.shape == q.shape
            and valid.dtype == np.bool_):
        raise ValueError("native_map")
    x, y = np.asarray(x), np.asarray(y)
    if not (x.ndim == 1 and x.shape == y.shape and x.dtype.kind in "iu" and y.dtype.kind in "iu"
            and np.all((x >= 0) & (x < q.shape[1])) and np.all((y >= 0) & (y < q.shape[0]))):
        raise ValueError("coordinates")
    return x.astype(np.int32, copy=False), y.astype(np.int32, copy=False)


def _sample(q, valid, x, y, sign):
    px = x[:, None, None]+sign*OFFSETS[..., 0]
    py = y[:, None, None]+sign*OFFSETS[..., 1]
    inside = (px >= 0) & (px < q.shape[1]) & (py >= 0) & (py < q.shape[0])
    px[~inside] = py[~inside] = 0
    code = q[py, px]
    keep = inside & valid[py, px] & (code > 0) & (code < Q_MAX)
    return np.where(keep, code, 0).astype(np.int16)


def _consensus(a, b, center):
    # Signed arithmetic is essential for low disparities and D96 wraparound.
    pair = (a > 0) & (b > 0) & (abs(a-b) <= GAP)
    flat = pair.reshape(len(a), -1)
    # Statistics on doubled midpoints keep half a Q6 quantum exactly.
    mids = (a+b).reshape(len(a), -1)
    sorted_mids = np.sort(np.where(flat, mids, 2*Q_MAX), axis=1)
    rows = np.arange(len(a))
    middle = sorted_mids[rows, flat.sum(1)//2]
    vote = flat & (abs(mids-middle[:, None]) <= 2*FAMILY)
    along = vote.reshape(a.shape)
    agree = vote.sum(1)
    # Require multiple directions, independent distances and 2/3 consensus.
    ok = ((agree >= 4) & (3*agree >= 2*flat.sum(1))
          & (along.any(1).sum(1) >= 3) & (along.sum(2) >= 1).all(1)
          & (abs(2*center-middle) > 2*GAP))
    # Among accepted endpoints select the observed code closest to the
    # median midpoint. Ties resolve toward the centre, then lower code.
    code = np.concatenate((a.reshape(len(a), -1), b.reshape(len(b), -1)), axis=1)
    error = abs(2*code-middle[:, None])
    best = np.where(np.concatenate((vote, vote), axis=1), error, 2*Q_MAX).min(1)
    near = (error == best[:, None]) & np.concatenate((vote, vote), axis=1)
    drift = abs(code-center[:, None])
    selected = near & (drift == np.where(near, drift, Q_MAX).min(1)[:, None])
    chosen = np.where(selected, code, Q_MAX).min(1)
    return chosen, ok & (best <= 2*FAMILY)


def restore(q6, valid, x, y):
    """Return the independent near, wide and cross-scale witness arms.

    Nominate a correction only when the centre lacks a near, coherent axis
    at *both* 2 and 4 pixels. A long thin wire can have only one such axis.
    Isolated structures smaller than the support remain ambiguous.
    """
    x, y = checked(q6, valid, x, y)
    results = [q6[y, x].copy() for _ in range(3)]
    for start in range(0, len(x), STRIPE):
        stop = slice(start, start+STRIPE)
        u, v = x[stop], y[stop]
        native = q6[v, u]
        can = valid[v, u] & (native > 0) & (native < Q_MAX)
        if not can.any():
            continue
        center = np.where(can, native, 0).astype(np.int16)
        a = _sample(q6, valid, u, v, 1)
        b = _sample(q6, valid, u, v, -1)
        support = ((a[:, :2] > 0) & (b[:, :2] > 0)
                   & (abs(a[:, :2]-center[:, None, None]) <= FAMILY)
                   & (abs(b[:, :2]-center[:, None, None]) <= FAMILY))
        can &= ~support.all(1).any(1)
        if not can.any():
            continue
        close, inside = _consensus(a[:, :2], b[:, :2], center)
        outer, outside = _consensus(a[:, 2:], b[:, 2:], center)
        both = inside & outside & (abs(close-outer) <= FAMILY)
        for target, best, accept in zip(results, [close, outer, close],
                                         [inside, outside, both], strict=True):
            take = can & accept
            target[stop][take] = best[take]
    return tuple(results)
