"""Exact VGA helpers for the v19 upright-wall nomination.

Only the immutable VGA cell index survives a call. All samples, candidate
orders, depth votes, and fitted planes belong to the current eight exposures.
"""
from functools import lru_cache

import cv2
import numpy as np

from .. import panels
from ..panels import need


@lru_cache(maxsize=1)
def _cells():
    # np.nonzero indices have dtype intp. Preserve it through argsort: ties
    # in native code may select different addresses with another sort path.
    x = np.arange(640, dtype=np.intp)//8
    y = np.arange(480, dtype=np.intp)//8
    return np.frombuffer((y[:, None]*80 + x).tobytes(), dtype=np.intp)


def tiles(ev, cam):
    """Keep the original 8x8 middle observation, including equal-Q6 ties."""
    q, usable = ev.observed
    if (q.shape != (480, 640) or usable.shape != q.shape
            or q.dtype != np.uint16 or usable.dtype != np.bool_):
        from .discover_planes import tiles as reference
        return reference(ev, cam)
    flat = np.flatnonzero(usable & (q < 6144) & (q > 0))
    need(len(flat) >= 256, "no_native_pair")
    key = _cells()[flat]
    code = q.ravel()[flat].astype("i4")
    order = np.argsort(key*8192 + code)
    # Count cells directly. A second sort for unique counts cannot change
    # the first sort's per-cell sequence because 0 < code < 6144 < 8192.
    count = np.bincount(key)
    keep = count >= 4
    i = order[np.cumsum(count)[keep] - (count[keep]+1)//2]
    y, x = np.divmod(flat[i], 640)
    d = code[i]/64. - cam["d_cx"]
    valid = (d > 3.) & (x > d+3.)
    need(valid.sum() >= 26, "too_few_planar_cells")
    uv = np.column_stack([x, y])[valid]
    return uv, panels.rays(uv, cam), d[valid]


def _merits(p, test, offsets):
    # Preserve each 128-row f32 matmul, division and reduction tree. Using a
    # reciprocal or merging panels can change a tie in the original top 22.
    scores = np.empty(len(p), "f")
    for j in range(0, len(p), 128):
        e = p[j:j+128].astype("f") @ test.T
        e -= offsets
        e /= .28
        e *= e
        np.subtract(1., e, out=e)
        np.maximum(0., e, out=e)
        e.sum(1, out=scores[j:j+128])
    return scores


def candidates(uv, rays, d):
    """Reuse each peeling round's ray arrays without changing any draw."""
    rng = np.random.default_rng(983916)
    ix = np.arange(len(d))
    for _ in range(6):
        if len(ix) < 12:
            break
        current, depths = rays[ix], d[ix]
        sorted_ix = ix[np.argsort(depths)]
        n = min(len(ix)*7, 4096)
        rnd = rng.integers(len(ix), size=(n, 3))
        half = n//2
        extent = np.maximum(12, rng.integers(max(13, min(260, len(ix))), size=(half, 1)))
        rnd[:half, 1:] = np.clip(rnd[:half, :1] + rng.integers(-extent, extent, size=(half, 2)),
                                  0, len(ix)-1)
        sample = sorted_ix[rnd]
        triples = rays[sample]
        ok = abs(np.linalg.det(triples)) > .001
        sample = sample[ok]
        if not len(sample):
            break
        p = np.linalg.solve(triples[ok], d[sample, None])[:, :, 0]
        norm = np.linalg.norm(p, axis=1)
        p = p[(p[:, 2] > .18*norm) & (abs(p[:, 1]) < .65*norm)]
        if not len(p):
            break
        selected = ix if len(ix) <= 420 else ix[rng.choice(len(ix), 420, replace=False)]
        merits = _merits(p, rays[selected].astype("f"), d[selected].astype("f"))
        rank = np.argsort(-merits)[:22]
        error = (p[rank] @ current.T - depths)/.28
        score = np.maximum(0., 1.-error*error).sum(1)
        best = p[rank[score.argmax()]]
        for _ in range(6):
            err = (current @ best - depths)/.37
            w = np.maximum(0., 1.-err*err)**2
            best, _, rank, _ = np.linalg.lstsq(current*w[:, None], depths*w, rcond=None)
            if rank != 3:
                break
        if rank != 3:
            break
        match = abs(current @ best-depths) < .27
        if match.sum() < 10:
            break
        ids = ix[match]
        ix = ix[~match]
        a = np.zeros((60, 80), "u1")
        x, y = (uv[ids]//8).T
        a[y, x] = 1
        _, labels = cv2.connectedComponents(cv2.dilate(a, np.ones((3, 3), "u1")))
        region = labels[y, x]
        for k in np.unique(region):
            group = ids[region == k]
            if len(group) >= 10 and np.ptp(uv[group, 0]) >= 15 and np.ptp(uv[group, 1]) >= 24:
                yield group


def _median(values):
    """1-D nonnegative f64 residuals only. Keep np.median's nonfinite handling."""
    if not np.isfinite(values).all() or not len(values) or values.dtype != np.float64:
        return float(np.median(values))
    mid = len(values)//2
    if len(values) % 2:
        return float(np.partition(values, mid)[mid])
    ordered = np.partition(values, (mid-1, mid))
    return float(ordered[mid-1]+ordered[mid])*.5


def _pencil(xyd, cam):
    """Same five solves as panels.pencil. Reuse weighted rows and the norm."""
    A = panels.rays(xyd[:, :2], cam)
    d = xyd[:, 2]-cam["d_cx"]
    w = np.ones(len(d))
    for i in range(5):
        weighted = A.T*w
        v = np.linalg.solve(weighted @ A, weighted @ d)
        dev = np.abs(d-A@v)
        sigma = max(.065, 1.4826*_median(dev))
        if i != 4:
            w = 1./(1.+(dev/(2.25*sigma))**2)**2
    norm = np.linalg.norm(v)
    need(np.isfinite(norm) and norm > panels.EPS, "singular")
    normal, offset = v/norm, cam["fx"]*cam["baseline_mm"]/norm
    need(np.isfinite(offset) and offset > 0 and normal[2] > .22, "grazing")
    return normal, offset, sigma


def confirm(group, uv, rays, d, ev, cam):
    """Every group still requires its own two measured half-window votes."""
    from .discover_planes import Wall
    x, y = uv[group].T
    depth = d[group]
    n, dmm, sigma = _pencil(np.column_stack([x, y, depth+cam["d_cx"]]), cam)
    need(sigma < .22 and abs(n[1]) < .62, "weak_wall")
    selected = rays[group]
    fb = cam["fx"]*cam["baseline_mm"]
    ref = fb * (selected @ n)/dmm
    for i in (1, 2):
        sub = ev.pairs[i, y, x]
        err = ev.med[i, y, x]/64. - cam["d_cx"]-ref
        need(sub.sum() >= max(8, .60*len(group)) and _median(abs(err[sub])) < .22,
             "unstable_wall")
    return Wall(n, dmm, selected*(fb/depth[:, None]), sigma)
