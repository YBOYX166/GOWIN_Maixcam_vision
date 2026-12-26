"""Nominate small projected solids using measured support and dense uprights.

The ordinary detector ranks vertical stacks in three-pixel cells. At long
range a fold may have only a few such votes. Here each reliable elevated
pixel is associated with one connected component before columns are binned
one pixel apart. The extent and fold of that component must still survive
the ordinary independent-eye, native-face, flat-panel and coverage tests.
No image rescaling, synthetic disparities, size table or empty view.
"""
from itertools import product

import cv2
import numpy as np

from .. import field_corner, field_solve, measure, panels
from ..joint import facets, lines, uprights
from .work_cut import uninterrupted
from ..optics import bootstrap
from ..panels import need


def component(chart, ev):
    """Use a compact, unique elevated component. Morphology labels only."""
    q, stable = ev.observed
    v, u = np.nonzero(stable & (q > 0) & (q < 6144))
    need(len(u) >= 100, "no_strong_pixels")
    xy = np.column_stack((u, v))
    x, y, d = chart.chart(xy, q[v, u]/64.)
    contact = d*chart.h/chart.B
    rise = contact-y
    # Apply the same final disparity admission as uprights.accumulate,
    # before topology so sub-threshold wall fragments cannot join a parcel.
    elevated = (rise > 7.) & (rise < 1.5*contact) & (d > 4.3)
    need(elevated.sum() >= 100, "no_elevated_stack")
    mask = np.zeros(q.shape, "u1")
    mask[v[elevated], u[elevated]] = 1
    # Holes and a second wall may leave only the odd original ray in a
    # column. Link immediate neighbours, then take ORIGINAL points only.
    solid = cv2.dilate(mask, np.ones((3, 3), "u1"))
    count, objects, stats, _ = cv2.connectedComponentsWithStats(solid)
    found = []
    for k in range(1, count):
        _, _, w, h, area = stats[k]
        if w >= 26 and h >= 13 and area >= 100:
            found.append(k)
    need(len(found) == 1, "ambiguous_dense_component")
    k = found[0]
    # A larger span already has many independent columns at the standard
    # sampling step. Keep the harder fallback out of that regime.
    need(stats[k, 2] <= chart.F/3., "not_compact")
    take = elevated & (objects[v, u] == k)
    need(take.sum() >= 100, "sparse_compact")
    return xy[take], x[take], y[take], d[take], rise[take]


def quantiles(ix, values, bins, fractions):
    """Order statistics in short cells without allocating a padded matrix."""
    order = np.lexsort((values, ix))
    count = np.bincount(ix, minlength=bins)
    start = np.cumsum(count)-count
    out = np.full((len(fractions), bins), np.nan)
    good = count > 0
    offset = np.asarray(fractions)[:, None]*(count[good]-1)
    ids = start[good]+offset.astype(int)
    out[:, good] = values[order[ids]]
    return count, out


def profile_columns(chart, x, d, rise):
    """Nominate one Q6 representative per upright, ignoring the roof strip."""
    level = rise*chart.B/d
    lo, hi = np.percentile(level, (10., 97.))
    visible = (level >= lo) & (level <= hi)
    # A true front wall reaches down to the support. Exclude samples that
    # see only the sloping top or a horizontal decorative band.
    step = np.rint(x[visible]).astype("i")
    need(len(step) > 0, "no_dense_columns")
    left, right = int(step.min()), int(step.max())
    bins = right-left+3
    # Three adjacent pixels, *sliding* one at a time. These overlapping
    # nominations are never treated as independent rays by the final tests.
    cells = (step-left+np.arange(3)[:, None]).ravel()
    level = np.tile(level[visible], 3)
    code = np.tile(d[visible], 3)
    count, (a, b) = quantiles(cells, level, bins, (.05, .95))
    wide = (count >= 8) & (a < .60*hi) & (b > .70*hi) & (b-a >= .25*hi)
    use = wide[cells] & (level < .86*hi)
    totals, (middle,) = quantiles(cells[use], code[use], bins, (.5,))
    good = use & (abs(code-middle[cells]) < .22)
    counts, (ds,) = quantiles(cells[good], code[good], bins, (.5,))
    keep = counts >= np.maximum(5., .60*totals)
    need(keep.sum() >= 24, "too_few_dense_columns")
    xs, ds = np.flatnonzero(keep)+left-1., ds[keep]
    votes, height = counts[keep], b[keep]
    need(np.ptp(xs) > 26. and np.diff(xs).max() < 9., "interrupted_uprights")
    charts = uprights.Columns(xs, ds*chart.h/chart.B, ds, votes, height)
    mode = uprights.Mode(np.median(ds), hi, np.arange(len(ds)), (xs.min(), xs.max()), 1.)
    return charts, mode


def constrained(chart, columns, edges):
    """Fit a physical right angle to dense Q6 observations, not printed edges.

    At a fixed yaw and fold the value at the fold is the only free
    coefficient. Solve the weighted scale exactly at each trial angle.
    """
    a, b, c = edges
    x = columns.x
    interior = (x > a+3.) & (x < c-3.) & (abs(x-b) > 3.)
    x, d = x[interior], columns.disparity[interior]
    first = x < b
    need(min(first.sum(), (~first).sum()) >= 4, "short_dense_span")
    base = np.sqrt(columns.votes[interior])
    for side in (first, ~first):
        base[side] /= base[side].sum()
    angle = np.linspace(.13, 1.44, 91)-np.arctan(b/chart.F)
    t = np.tan(angle[:, None])
    slope = np.where(first, 1./(b+chart.F*t), -t/(chart.F-b*t))
    mat = 1.+slope*(x-b)
    w = base
    for _ in range(3):
        peak = (w*mat*d).sum(1)/np.maximum(1.e-6, (w*mat*mat).sum(1))
        err = mat*peak[:, None]-d
        w = base/(1.+(err/.12)**2)
    loss = np.sqrt((base*np.minimum(err**2, .25**2)).sum(1)*.5)
    best = int(loss.argmin())
    need(0 < best < len(angle)-1 and loss[best] < .12, "unresolved_fold")
    profile = field_corner.Profile(a, b, c, peak[best], angle[best])
    need(profile.at(profile.edges, chart.F).min() > 0., "invalid_dense_plane")
    return profile, loss[best]


def propose(chart, eyes, columns, mode):
    peaks = uprights.transitions(chart, eyes, columns, mode)
    bound = mode.span
    # An inner printed line cannot truncate measured columns. Missing edge
    # returns are allowed up to the support radius of the descriptor.
    left = [p for p in peaks if -6. < p[0]-bound[0] < 2.]
    right = [p for p in peaks if -2. < p[0]-bound[1] < 6.]
    need(left and right, "missing_dense_silhouette")
    proposals = []
    for l, fold, r in product(left, peaks, right):
        a, b, c = l[0], fold[0], r[0]
        if min(b-a, c-b) <= 9. or l[1]+r[1] <= .38:
            continue
        try:
            profile, loss = constrained(chart, columns, (a, b, c))
            roof, y1 = facets.boundary(chart, eyes, profile, mode.height, True)
            foot, y0 = facets.boundary(chart, eyes, profile, mode.height, False)
            need(min(roof, foot) > .18 and abs(y0-chart.h) < .04*chart.h, "no_floor_contact")
            box = chart.box(profile, chart.h-y1)
            outline = facets.outlines(chart, eyes, box)
            merit = roof*foot*outline["score"]**2*(l[1]*fold[1]*r[1])**.3/(.03+loss)
            proposals.append((merit, profile, box, outline))
        except measure.NUMERIC:
            continue
    need(proposals, "no_dense_pair")
    return sorted(proposals, key=lambda row: -row[0])


def observations(ev, cam, corners):
    """Independent half-window Q6 readings in the interior of each face."""
    uv = panels.project(corners, cam)
    axes, _ = lines.basis(corners)
    parts = []
    for side, wall in enumerate((2, 4)):
        face = uv[[0, 1, wall+1, wall]]
        shape = ev.observed[0].shape
        patch = np.zeros(shape, "u1")
        cv2.fillConvexPoly(patch, np.rint(face).astype("i"), 1)
        # The same margin as field_solve.witness. No outer pixel or
        # intensity-only correspondence may testify to a second surface.
        interior = cv2.erode(patch, np.ones((9, 9), "u1"), borderValue=0)
        y, x = np.nonzero(interior)
        need(len(x) >= 64, "unresolved_held_face")
        rays = panels.rays(np.column_stack((x, y)), cam)
        matrix = rays@axes[1:].T
        wall_axis = axes[2-side]
        predicted = cam["fx"]*cam["baseline_mm"]*(rays@wall_axis)/(corners[0]@wall_axis)
        tile = (y//11)*shape[1]+x//11
        halves = []
        for half in (1, 2):
            ok = ev.pairs[half, y, x]
            need(ok.sum() >= 24 and len(np.unique(tile[ok])) >= 4, "sparse_held_face")
            measured = ev.med[half, y[ok], x[ok]]/64.-cam["d_cx"]
            halves.append((matrix[ok], measured, predicted[ok]))
        parts.append(halves)
    return parts


def cross_fold(ev, cam, corners):
    """Fit only A in time half 1 and predict B in half 2, then swap both.

    An exterior corner is concave in inverse depth. Extrapolation of either
    measured face must *overpredict* the other. A printed fold on one panel
    cannot pass by merely adding another coefficient to a shared fit.
    This is a geometric veto, not an independent accuracy or test split.
    """
    parts = observations(ev, cam, corners)
    axes, _ = lines.basis(corners)
    seam = (corners[0]/corners[0, 2])@axes[1:].T
    normals = np.zeros((2, 2, 2))
    intercepts = np.zeros((2, 2))
    gains = []
    for side in (0, 1):
        for time in (0, 1):
            design, q, _ = parts[side][time]
            goal, held, folded = parts[1-side][1-time]
            w = np.ones(len(q))
            for _ in range(4):
                plane, _, rank, _ = np.linalg.lstsq(design*w[:, None], q*w, rcond=None)
                need(rank == 2, "degenerate_held_wall")
                residual = design@plane-q
                w = 1./np.hypot(1., residual/.18)
            normal = plane/np.linalg.norm(plane)
            normals[time, side] = normal
            intercepts[time, side] = seam@plane
            need(normal[1-side] > .985, "unsupported_fold_angle")
            extended = goal@plane-held
            err = abs(folded-held)
            # Signed improvement against the opposite held-out wall.
            # Trim neither low-confidence errors nor unfavourable rows.
            gain = float(np.median(extended)-np.median(err))
            need(gain > 2./64. and np.mean(extended > 0.) > .75,
                 "flat_held_wall")
            gains.append(gain)
    mean = normals.mean(0)
    mean /= np.linalg.norm(mean, axis=1, keepdims=True)
    cosine = float(mean[0]@mean[1])
    need(abs(cosine) < .14 and np.min((normals[0]*normals[1]).sum(1)) > .985,
         "nonorthogonal_held_walls")
    need(np.max(abs(intercepts[:, 0]-intercepts[:, 1])) < .12,
         "inconsistent_held_seam")
    return dict(gains_px=gains, cosine=cosine, seam_px=intercepts.tolist())


def adjudicate(solutions, ev, cam):
    fits = sorted(solutions, key=lambda pair: -pair[1]["score"])
    try:
        model, proof = facets.choose(fits)
        path = "sparse_and_held"
    except measure.NUMERIC as exc:
        # Never try another hypothesis after ambiguity or a failed veto.
        # The new, explicitly selected protocol tests the same winning
        # hypothesis with four signed transfers instead of an averaged
        # gain over the two vertical bands. Preserve both diagnostics.
        if str(exc) != "single_plane_explains_corner":
            raise
        model, proof = fits[0]
        need(proof["flat_test"]["gain_px"] > 0., "negative_sparse_gain")
        path = "held_faces"
    held = cross_fold(ev, cam, np.asarray(model["corners"]))
    return model, dict(held, path=path, sparse_gain_px=proof["flat_test"]["gain_px"])


def recheck(model, chart, ev, frames):
    """A refinement may not inherit the earlier fold's evidence."""
    c = np.asarray(model["corners"])
    field_solve.witness(c, frames, chart.cam)
    sparse = facets.flat_challenge(chart.cam, c, *ev.observed)
    need(sparse["gain_px"] > 0., "negative_sparse_gain")
    extra = facets.continuation(chart, uprights.accumulate(chart, *ev.observed), c)
    need(max(extra) <= 4, "wall_continues")
    outline = facets.outlines(chart, ev.eyes, model)
    need(outline["boundary"] > .28 and outline["corner"] > .25 and
         outline["short_arc"] > .15 and outline["fold"] > .12, "broken_outline")
    return dict(cross_fold(ev, chart.cam, c), sparse_gain_px=sparse["gain_px"])


def temporal_conflict(ev, engine):
    """Reject a coherent change of depth even when printed edges are held.

    Two stationary planes on a pinhole camera differ by an affine disparity
    field. Compare the original strong samples from the two disjoint halves.
    In particular do not prefilter with the eight-frame agreement mask:
    that mask drops exactly the high residuals under investigation here.
    This is only an additional veto. The mandatory current.Patches and
    independent raw witness remain in effect for sparse or glancing areas.
    """
    c, cam = engine.start, engine.cam
    uv = panels.project(c, cam)
    facing = lines.facing(c, cam)
    shape = ev.observed[0].shape
    measurements = []
    for k in engine.patch.supported:
        bit = lines.BITS[k]
        face = bit if facing[1, k] else 0
        a, b = lines.BITS[lines.BITS != bit]
        quad = uv[face+np.array([0, a, a+b, b])]
        left, top = np.maximum(0, np.floor(quad.min(0)).astype(int)-1)
        right, bottom = np.minimum(shape[::-1], np.ceil(quad.max(0)).astype(int)+2)
        patch = np.zeros((bottom-top, right-left), "u1")
        cv2.fillConvexPoly(patch, np.rint(quad-[left, top]).astype("i"), 1)
        inside = cv2.erode(patch, np.ones((9, 9), "u1"), borderValue=0).astype(bool)
        paired = ev.pairs[1:, top:bottom, left:right]
        y, x = np.nonzero(inside & paired[0] & paired[1])
        x, y = x+left, y+top
        cells = len(np.unique((y//11)*shape[1]+x//11))
        if len(x) < 24 or cells < 4 or min(np.ptp(x), np.ptp(y)) == 0:
            continue
        delta = (ev.med[1, y, x].astype(float)-ev.med[2, y, x])/64.
        design = np.column_stack((np.ones(len(x)), (x-x.mean())/np.ptp(x),
                                  (y-y.mean())/np.ptp(y)))
        weight = np.ones(len(x))
        for _ in range(3):
            coef, _, rank, _ = np.linalg.lstsq(design*weight[:, None], delta*weight, rcond=None)
            predicted = design@coef
            noise = abs(delta-predicted)
            weight = 1./np.hypot(1., noise/.15)
        # Eight Q6 codes is an eighth pixel. An uncertain fit alone may
        # not certify *change*; the trend must also exceed twice its MAD.
        drift = float(np.percentile(abs(predicted), 90.))
        residual = float(np.median(noise))
        need(rank == 3 and drift <= max(8./64., 2.*residual), "temporal_surface_conflict")
        measurements.append(dict(face=int(k), cells=cells, p90_px=drift, residual_px=residual))
    return measurements


def find(chart, ev, frames, trace, *, checkpoint=uninterrupted):
    """Compact nomination has no authority to publish or to remove a veto."""
    _, x, _, d, rise = component(chart, ev)
    columns, mode = profile_columns(chart, x, d, rise)
    trace["dense_columns"] = len(columns.x)
    rows = propose(chart, ev.eyes, columns, mode)
    trace["dense_candidates"] = len(rows)
    q, mask = ev.observed
    original = uprights.accumulate(chart, q, mask)
    solutions = []
    for row in rows:
        checkpoint("compact_fit")
        try:
            candidate, checks = bootstrap.evaluate(chart, q, mask, ev.eyes, original, row)
            witness = field_solve.witness(candidate["corners"], frames, chart.cam)
        except measure.NUMERIC:
            continue
        solutions.append((candidate, dict(checks, observations=witness)))
    model, trace["held"] = adjudicate(solutions, ev, chart.cam)
    return dict(model, method="facets", unassisted_check=False,
                adjusted=False, dual_support=False)
