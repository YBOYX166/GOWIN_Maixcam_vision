"""Measured-floor search experiment. No file IO, live state or production hooks.

The grouped columns are the same stable evidence. Every accepted group is
materialized in the historical argsort order, which matters for ties in x.
"""
from itertools import combinations

import numpy as np

from geometry_v11 import field_corner
from geometry_v11.joint import uprights


_MODES = uprights.Columns.modes
_TRIPLES = uprights.triples


def _standard(c):
    if type(c) is not uprights.Columns or type(c.x) is not np.ndarray or c.x.ndim != 1:
        return False
    return all(type(p) is np.ndarray and p.shape == c.x.shape and p.dtype == np.float64
               for p in (c.x, c.disparity, c.height)) and (
        type(c.votes) is np.ndarray and c.votes.shape == c.x.shape and
        c.votes.dtype in (np.float64, np.float32))


def _mass(matrix, scale):
    np.divide(matrix, scale, out=matrix)
    np.square(matrix, out=matrix)
    np.subtract(1., matrix, out=matrix)
    np.maximum(0., matrix, out=matrix)


def modes(c, limit=4):
    """Same all-pairs vote. Batch only the membership and overlap tests."""
    if (not _standard(c) or not 8 <= len(c.x) <= 1600 or type(limit) is not int
            or not 1 <= limit <= 4):
        return _MODES(c, limit)
    x, d, n, h = c.x, c.disparity, c.votes, c.height
    if not (np.isfinite(x).all() and np.isfinite(d).all() and np.isfinite(n).all()
            and np.isfinite(h).all() and d.min() > 0. and h.min() > 0. and n.min() >= 0.):
        return _MODES(c, limit)
    # Preserve the contiguous row reduction and the mixed precision votes.
    dd = abs(np.log(d[:, None]/d))
    dh = abs(np.log(h[:, None]/h))
    eligible = (dd < .28) & (dh < .167)
    _mass(dd, .28)
    _mass(dh, .135)
    dd *= dh
    dd *= np.minimum(1., n/70.)**.45
    score = dd.sum(1)
    del dd, dh
    rank = np.argsort(-score)
    rank = rank[score[rank] >= 5.5]
    if not len(rank):
        return []

    # Membership of a connected run is independent of ordering among equal x.
    # Split at exactly the original adjacent gap. A center may vote only for
    # the run containing itself. Empty leading bins never enter a run.
    order = np.argsort(x)
    xs = x[order]
    pos = np.empty_like(order)
    pos[order] = np.arange(len(order))
    groups, seen = [], []
    for start in range(0, len(rank), 64):
        ids = rank[start:start+64]
        hit = eligible[ids[:, None], order]
        previous = np.maximum.accumulate(np.where(hit, xs, -np.inf), axis=1)
        gap = hit[:, 1:] & (xs[1:]-previous[:, :-1] > 55.)
        if gap.any():
            runs = np.empty(hit.shape, dtype=np.uint16)
            runs[:, 0] = 0
            np.cumsum(gap, axis=1, out=runs[:, 1:])
            hit &= runs == runs[np.arange(len(ids)), pos[ids], None]
        counts = hit.sum(1)
        lo = hit.argmax(1)
        hi = len(order)-1-hit[:, ::-1].argmax(1)
        allowed = (counts >= 8) & (xs[hi]-xs[lo] >= 25.)
        for earlier in seen:
            allowed &= (hit & earlier).sum(1) <= .65*counts

        while allowed.any():
            j = int(allowed.argmax())
            i = ids[j]
            # Do not sort just the chosen run. Equal x values in the original
            # quicksort may be ordered differently in the presence of other runs.
            all_ids = np.flatnonzero(eligible[i])
            asc = all_ids[np.argsort(x[all_ids])]
            idx = asc[hit[j, pos[asc]]]
            groups.append(uprights.Mode(np.median(d[idx]), np.median(h[idx]), idx,
                                        (x[idx].min(), x[idx].max()), score[i]))
            if len(groups) == limit:
                return groups
            seen.append(hit[j].copy())
            allowed &= (hit & hit[j]).sum(1) <= .65*counts
    return groups


def _fit_groups(chart, x, d, priority, xl, xm, xr):
    """Share the ray fan of all triples with the same apparent corner.

    Keep every depth, including zero-weight lanes. Reductions must still run
    over the full original positions in the original order. Only batch triples.
    """
    a, b, end = xl[:, None, None], xm[:, None, None], xr[:, None, None]
    left, right = (x > a+2.) & (x <= b), (x > b) & (x < end-2.)
    inside = left | right
    phi = np.linspace(.13, 1.44, 19)[None, :, None]-np.arctan(b/chart.F)
    tan = np.tan(phi)
    # A bit-level key keeps even -0.0/+0.0 distinct.
    _, roots, key = np.unique(xm.view(np.uint64), return_index=True, return_inverse=True)
    key = key.reshape(-1)
    b, tan = b[roots], tan[roots]
    slope = np.where(x < b, 1./(b+chart.F*tan), -tan/(chart.F-b*tan))
    factors = 1.+slope*(x-b)
    inferred = d/np.maximum(factors, .10)
    idx = inside.sum(-1)//2
    first = np.empty((len(xm), 19))
    second = np.empty_like(first)
    peaks = np.empty_like(first)
    block = max(1, 98304//(19*len(x)))
    for lo in range(0, len(xm), block):
        span = slice(lo, lo+block)
        factor, implied = factors[key[span]], inferred[key[span]]
        tmp = np.where(inside[span], implied, 1.e4)
        tmp.sort(axis=-1)
        peak = np.take_along_axis(tmp, idx[span, :, None], axis=2)
        active = inside[span]*priority
        for _ in range(2):
            np.multiply(peak, factor, out=tmp)
            tmp -= d
            tmp /= .18
            np.square(tmp, out=tmp)
            tmp += 1.
            np.divide(active, tmp, out=tmp)
            summed = np.maximum(.01, tmp.sum(-1, keepdims=True))
            np.multiply(implied, tmp, out=tmp)
            peak = tmp.sum(-1, keepdims=True)/summed
        peaks[span] = peak[:, :, 0]
        np.multiply(peak, factor, out=tmp)
        tmp -= d
        np.absolute(tmp, out=tmp)
        _mass(tmp, .43)
        np.square(tmp, out=tmp)
        tmp *= priority
        # Reuse a dead temporary, keeping both independent sums over all x.
        np.multiply(left[span], tmp, out=implied)
        first[span] = implied.sum(-1)
        np.multiply(right[span], tmp, out=implied)
        second[span] = implied.sum(-1)
    return first, second, peaks, phi


def triples(chart, cols, mode, peaks, limit=16):
    """Unchanged ordered scoring, with a smaller temporary footprint per tile."""
    # Tiny fans are cheaper with the original direct implementation.
    if len(peaks) <= 4 or not _standard(cols) or type(mode) is not uprights.Mode:
        return _TRIPLES(chart, cols, mode, peaks, limit)
    dm, hh, span = mode.disparity, mode.height, mode.span
    ids = ((abs(np.log(cols.disparity/dm)) < .29)
           & (cols.height > .24*hh) & (cols.height < 1.27*hh))
    x, d, n, h = [z[ids] for z in (cols.x, cols.disparity, cols.votes, cols.height)]
    if len(x) < 6 or len(x) > 384:
        return []
    priority = np.minimum(1., np.sqrt(n/45.))*(.40+.60*np.maximum(0., 1.-(np.log(h/hh)/.235)**2))
    opts = np.array(peaks[:12])
    if opts.dtype != np.float64:
        return _TRIPLES(chart, cols, mode, peaks, limit)
    abc = np.array(list(combinations(np.argsort(opts[:, 0]), 3)))
    grid, bright = opts[abc, 0], opts[abc, 1]
    xl, xm, xr = grid.T
    keep = ((xm-xl > 9.) & (xr-xm > 9.) & (xr-xl > 26.)
            & (np.maximum(xl, span[0]) < np.minimum(xr, span[1]))
            & (bright[:, 0]+bright[:, 2] > .38))
    if not keep.any():
        return []
    xl, xm, xr = grid[keep].T
    bright = bright[keep]
    first, second, peak, phi = _fit_groups(chart, x, d, priority, xl, xm, xr)
    cover = (np.minimum(1., first*3/(xm-xl-4)[:, None])
             * np.minimum(1., second*3/(xr-xm-4)[:, None]))
    score = ((first+second)**.4*((xr-xl)[:, None]/60.)**.34*cover**.23
             * (np.prod(bright, 1)**.3)[:, None])
    score[(np.minimum(first, second) < 1.15) | (peak < .8*dm) | (peak > 1.3*dm)] = 0.
    choice = score.argmax(1)
    out = []
    for k in np.argsort(-score.max(1))[:limit]:
        i = choice[k]
        if score[k, i] < .28:
            break
        pr = field_corner.Profile(xl[k], xm[k], xr[k], peak[k, i], phi[k, i, 0])
        if pr.at(pr.edges, chart.F).min() > 0.:
            out.append((score[k, i], pr, hh))
    return out
