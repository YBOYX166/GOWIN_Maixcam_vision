"""Support-independent nomination from two measured upright walls.

An empty or textureless desk can leave the floor unobservable. Two genuinely
intersecting planes then provide a vertical direction. The measured lower
limits of both surfaces only nominate the height of the ray chart. The
ordinary edge, extent, flat-wall, occlusion and native depth tests still have
to find the cuboid independently. This path cannot turn a single face into a
thickness, or supply a floor plane to other consumers.
"""
from dataclasses import dataclass
from itertools import combinations

import cv2
import numpy as np

from .. import measure, panels
from ..joint import facets, lines, uprights
from ..optics import native, bootstrap
from ..panels import need
from . import track_seed
from .work_cut import uninterrupted


@dataclass(frozen=True)
class Wall:
    normal: np.ndarray
    distance: float
    xyz: np.ndarray
    sigma: float


def tiles(ev, cam):
    """One terminally verified sample in each 8 x 8 cell. No added depths."""
    q, usable = ev.observed
    y, x = np.nonzero(usable & (q < 6144) & (q > 0))
    need(len(x) >= 256, "no_native_pair")
    code = q[y, x].astype("i4")
    key = y//8 * 80 + x//8
    order = np.argsort(key * 8192 + code)
    _, start, count = np.unique(key[order], return_index=True, return_counts=True)
    keep = count >= 4
    i = order[start[keep] + count[keep]//2]
    x, y = x[i], y[i]
    d = code[i]/64. - cam["d_cx"]
    valid = (d > 3.) & (x > d+3.)
    need(valid.sum() >= 26, "too_few_planar_cells")
    uv = np.column_stack([x, y])[valid]
    return uv, panels.rays(uv, cam), d[valid]


def candidates(uv, rays, d):
    """Peel supported planes with deterministic local and wide triples."""
    rng = np.random.default_rng(983916)
    ix = np.arange(len(d))
    for _ in range(6):
        if len(ix) < 12:
            break
        # A tight page of text on a box and a distant wall can have very
        # different projected areas. Keep separate depth-neighbour triples.
        sorted_ix = ix[np.argsort(d[ix])]
        n = min(len(ix)*7, 4096)
        rnd = rng.integers(len(ix), size=(n, 3))
        half = n//2
        extent = np.maximum(12, rng.integers(max(13, min(260, len(ix))), size=(half, 1)))
        rnd[:half, 1:] = np.clip(rnd[:half, :1]+rng.integers(-extent, extent, size=(half, 2)), 0, len(ix)-1)
        sample = sorted_ix[rnd]
        sample = sample[abs(np.linalg.det(rays[sample])) > .001]
        if not len(sample):
            break
        p = np.linalg.solve(rays[sample], d[sample, None])[:, :, 0]
        norm = np.linalg.norm(p, axis=1)
        p = p[(p[:, 2] > .18*norm) & (abs(p[:, 1]) < .65*norm)]
        if not len(p):
            break
        # Native residuals in px. Floors are deliberately not privileged.
        selected = ix if len(ix) <= 420 else ix[rng.choice(len(ix), 420, replace=False)]
        test = rays[selected].astype("f")
        offsets = d[selected].astype("f")
        merits = []
        for j in range(0, len(p), 128):
            e = (p[j:j+128].astype("f") @ test.T - offsets)/.28
            merits.append(np.maximum(0., 1.-e*e).sum(1))
        rank = np.argsort(-np.concatenate(merits))[:22]
        error = (p[rank] @ rays[ix].T - d[ix])/.28
        score = np.maximum(0., 1.-error*error).sum(1)
        best = p[rank[score.argmax()]]
        for _ in range(6):
            err = (rays[ix] @ best - d[ix])/.37
            w = np.maximum(0., 1.-err*err)**2
            best, _, rank, _ = np.linalg.lstsq(rays[ix]*w[:, None], d[ix]*w, rcond=None)
            if rank != 3:
                break
        if rank != 3:
            break
        match = abs(rays[ix] @ best-d[ix]) < .27
        if match.sum() < 10:
            break
        ids = ix[match]
        ix = ix[~match]
        # The supporting rays must be connected in the actual image. A
        # background wall cannot be joined to a distant coincident patch.
        a = np.zeros((60, 80), "u1")
        x, y = (uv[ids]//8).T
        a[y, x] = 1
        _, labels = cv2.connectedComponents(cv2.dilate(a, np.ones((3, 3), "u1")))
        region = labels[y, x]
        for k in np.unique(region):
            group = ids[region == k]
            if len(group) >= 10 and np.ptp(uv[group, 0]) >= 15 and np.ptp(uv[group, 1]) >= 24:
                yield group


def confirm(group, uv, rays, d, ev, cam):
    """Fit the same surface using the native votes in both temporal halves."""
    x, y = uv[group].T
    n, dmm, sigma = panels.pencil(np.column_stack([x, y, d[group]+cam["d_cx"]]), cam)
    need(sigma < .22 and abs(n[1]) < .62, "weak_wall")
    ref = cam["fx"]*cam["baseline_mm"] * (rays[group] @ n)/dmm
    for i in (1, 2):
        sub = ev.pairs[i, y, x]
        err = ev.med[i, y, x]/64. - cam["d_cx"]-ref
        need(sub.sum() >= max(8, .60*len(group)) and
             np.median(abs(err[sub])) < .22, "unstable_wall")
    xyz = rays[group]*(cam["fx"]*cam["baseline_mm"]/d[group, None])
    return Wall(n, dmm, xyz, sigma)


def partition(hypotheses, uv, rays, depth, ev, cam, *, verify=None):
    """Return corner cells to their nearest face after greedy plane peeling.

    At long range the disparity separation of two orthogonal faces can
    remain inside the initial consensus bandwidth for several cells. Jointly
    assign those samples before testing the independently measured spans.
    A wall cannot annex cells outside its original local neighbourhood.
    """
    if verify is None:
        verify = confirm
    eligible = []
    x, y = (uv//8).T
    for ids, _ in hypotheses:
        region = np.zeros((60, 80), "u1")
        region[y[ids], x[ids]] = 1
        allowed = cv2.dilate(region, np.ones((9, 9), "u1"))
        eligible.append(allowed[y, x].astype(bool))
    walls = [w for _, w in hypotheses]
    previous = None
    for _ in range(5):
        models = np.asarray([w.normal/w.distance for w in walls])
        error = abs((models @ rays.T) * (cam["fx"]*cam["baseline_mm"])-depth)
        error[~np.asarray(eligible)] = np.inf
        nearest = error.argmin(0)
        nearest[error.min(0) > .22] = -1
        if previous is not None and np.array_equal(previous, nearest):
            break
        previous = nearest
        for i in range(len(walls)):
            group = np.flatnonzero(nearest == i)
            need(len(group) >= 10, "unsupported_secondary")
            walls[i] = verify(group, uv, rays, depth, ev, cam)
    return walls


def upright(a, b, cam):
    """Use the line of intersection, then check the sign of the corner."""
    need(abs(a.normal @ b.normal) < .14, "nonorthogonal")
    up = panels.unit(np.cross(a.normal, b.normal))
    if up[1] > 0.:
        up = -up
    need(up[1] < -.64 and abs(up[0]) < .35 and up[2] < .08, "not_upright")
    base, roof = [], []
    for here, other in ((a, b), (b, a)):
        # A convex exterior must extend *behind* its adjacent near plane.
        distance = here.xyz @ other.normal - other.distance
        scale = float(np.median(here.xyz[:, 2])/cam["fx"])
        lo, hi = np.percentile(distance, [5., 95.])
        need(hi > 16.*scale and lo > -max(5.*scale, .12*hi)
             and lo < max(21.*scale, .35*hi), "not_adjacent")
        levels = here.xyz @ up
        bottom, top = np.percentile(levels, [2., 98.])
        need(top-bottom > 20.*scale, "short_wall")
        base.append(bottom-4.*scale)
        roof.append(top+4.*scale)
    span = np.subtract(roof, base)
    need(np.ptp(base) < .17*min(span) and np.ptp(roof) < .17*min(span), "unequal_contact")
    height = -float(np.mean(base))
    need(height > 0., "nonpositive_chart")
    return native.Chart((up, height), cam)


def find(ev, cam, frames, *, checkpoint=uninterrupted, wall_cache=None):
    """No rule in this method supplies dimensions except the stereo solver."""
    # The enhanced preview has its own hot path. The offline reference
    # and callers without a per-burst cache retain the original kernels.
    grid, peel, verify = tiles, candidates, confirm
    if wall_cache is not None:
        from . import wall_fast
        grid, peel, verify = wall_fast.tiles, wall_fast.candidates, wall_fast.confirm
    uv, rays, depth = grid(ev, cam)
    hypotheses = []
    for ids in peel(uv, rays, depth):
        checkpoint("wall_candidate")
        try:
            hypotheses.append((ids, verify(ids, uv, rays, depth, ev, cam)))
        except measure.NUMERIC:
            pass
    if wall_cache is not None:
        # Private to the current burst. The preview may inspect the original
        # supports but must not invent a second independent normal.
        wall_cache.append((len(uv), tuple(wall for _, wall in hypotheses)))
    if len(hypotheses) == 1:
        # A distinct observed top is another orthogonal surface. Never use
        # it to override a contradictory or ambiguous two-wall hypothesis.
        from . import discover_roof
        return discover_roof.find(hypotheses[0][1], uv, rays, depth, ev, cam)
    need(2 <= len(hypotheses) <= 12, "unresolved_uprights")
    checkpoint("wall_partition")
    walls = partition(hypotheses, uv, rays, depth, ev, cam, verify=verify)
    options = []
    for a, b in combinations(walls, 2):
        try:
            chart = upright(a, b, cam)
        except measure.NUMERIC:
            continue
        options.append((chart, a, b))
    if wall_cache is not None and len(options) > 1:
        wall_cache.clear()  # Multiple legitimate pairs cannot be disambiguated here.
    need(len(options) == 1, "unresolved_uprights")
    chart, a, b = options[0]
    q, mask = ev.observed
    columns = uprights.accumulate(chart, q, mask)
    proposals = facets.hypotheses(chart, ev.eyes, columns)
    hits = []
    fitted = 0
    for row in proposals:
        checkpoint("wall_fit")
        try:
            # The independent wall measurements already exist. Apply their
            # association test before spending a full nonlinear fit on an
            # interior stripe or a line belonging to the background.
            association(row[2], a, b, cam)
            fitted += 1
            box, info = bootstrap.evaluate(chart, q, mask, ev.eyes, columns, row)
        except measure.NUMERIC:
            continue
        hits.append((box, info))
    model, proof, work = track_seed.adjudicate(hits, frames, cam, checkpoint=checkpoint)
    association(model, a, b, cam)
    return chart, dict(model, method="facets"), dict(
        source="walls_only", support_counts=[len(a.xyz), len(b.xyz)],
        candidates=len(proposals), fitted=fitted, **work,
        flat_gain_px=proof["flat_test"]["gain_px"], normal=chart.n.tolist(),
        height_mm=chart.h, floor_observed=False)


def association(model, a, b, cam):
    # The accepted cuboid must correspond to the independently found pair.
    # Do not let an unrelated more contrasty object borrow this candidate.
    c = np.asarray(model["corners"])
    basis, lengths = lines.basis(c)
    agree = np.array([a.normal, b.normal]) @ basis[1:].T
    order = agree.argmax(1)
    need(len(set(order)) == 2 and np.min(agree.max(1)) > .985, "different_normals")
    lower = c[0] @ basis[0]
    for k, plane in zip(order, (a, b), strict=True):
        ortho = basis[1+k]
        along = basis[2-k]
        shift = plane.xyz-c[0]
        width = lengths[2-k]
        scale = np.median(plane.xyz[:, 2])/cam["fx"]
        depth_err = abs((shift @ ortho) * cam["fx"]*cam["baseline_mm"] /
                        (plane.xyz[:, 2] * (c[0] @ ortho)))
        valid = ((depth_err < .35) & (shift @ along >= -3.*scale)
                 & (shift @ along <= width+3.*scale)
                 & (plane.xyz @ basis[0] >= lower-3.*scale)
                 & (plane.xyz @ basis[0] <= lower+lengths[0]+3.*scale))
        need(valid.mean() >= .78, "unrelated_pair")
        # Check the converse as well. Do not extend or truncate the measured
        # span by more than a sampling cell or 15 percent of the face.
        lo, hi = np.percentile(shift@along, [2., 98.])
        need(max(abs(lo), abs(hi-width)) < max(8.*scale, .15*width), "wall_end_unverified")
