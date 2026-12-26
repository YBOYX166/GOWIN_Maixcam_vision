"""Can the other observed face corroborate a broad-face foot or cap?

Diagnostic only. Call contacts(ev, cam, frames, wall) after the ordinary motion
and dominant-plane checks. Never returns a Front, box, coordinate or size.
All images, Q6 and calibration remain read-only. The caller must supply the
same ordered eight exposures and excluded-motion zones used to build ev.

Keep the original failure, including ambiguous_border, even when a competitor
can be falsified. Both half-windows fit the short edge in each eye on their
own pixel columns. No front peak chooses the short edge or truncates a rival.
The short line fit does share the optical calibration, plane axes and common
native Q6 fold with the front estimate. These are consistency checks, not
four independent absolute measurements or statistical confidence bounds.
"""
from dataclasses import dataclass
from itertools import product
from time import perf_counter

import cv2
import numpy as np

from geometry_v11 import field_edges, measure, panels
from geometry_v11.field_lab import panel
from geometry_v11.panels import need
from geometry_v11.v19 import flank, flank_fast
from udp_contest_v9 import DTYPE


@dataclass(frozen=True)
class Plane:
    patch: object
    rotation: np.ndarray
    b: np.ndarray
    up: np.ndarray
    extent: np.ndarray
    lo: np.ndarray
    hi: np.ndarray
    mid: np.ndarray
    lower: np.ndarray
    upper: np.ndarray


@dataclass(frozen=True)
class Peak:
    index: int
    d: float
    k: float
    sigma: float
    report: dict


@dataclass(frozen=True)
class Fold:
    along: float
    depth: float      # Only the *extent sampled* by native Q6, never the far edge
    scatter: float


@dataclass(frozen=True)
class Line:
    plane: np.ndarray
    origin: np.ndarray
    elevation: float
    sigma: float
    polarity: int


def _number(x):
    return round(float(x), 5)


def _plane(ev, cam, wall):
    # Match flank.contacts: the chart has its origin at the measured
    # component median, not necessarily at the midpoint of the two edges.
    a = wall.normal
    tx = panels.unit(np.cross([0., -1., 0.], a))
    tx *= np.sign(tx[2])
    n = panels.unit(np.cross(a, tx))
    n *= -np.sign(n[1])
    t = np.stack([tx, n], axis=1)
    center = wall.distance*a+t@np.median(wall.xyz@t, axis=0)
    scale = center[2]/cam["fx"]
    need(scale > 0. and abs(a[1]) < .30 and tx[2] > .14, "no_oblique_front")
    xy = (wall.xyz-center)@t/scale
    patch = panel.Surface(a, wall.distance, wall.sigma, center, t, scale, xy, None)
    rot = panel.orient(ev.eyes, cam, patch)
    b, up = (t@rot).T
    need(-up[1] > .91 and -.24 < up[2] < .08 and b[2] > .12, "unresolved_vertical")
    extent = wall.xyz@np.stack([b, up]).T
    lo, hi = np.percentile(extent, [.5, 99.5], axis=0)
    need(min(hi-lo) > 48.*scale, "small_dominant_plane")
    mid = center@t@rot
    return Plane(patch, rot, b, up, extent, lo, hi, mid, (lo-mid)/scale, (hi-mid)/scale)


def _mark(mask, uv):
    # All bilinear taps in the entire panel search, including invalid samples
    # and both runner-up bands. Extra halo for rounding and interpolation.
    x, y = np.floor(uv.reshape(-1, 2)).astype(int).T
    for dx, dy in product((0, 1), repeat=2):
        mask[np.clip(y+dy, 0, mask.shape[0]-1), np.clip(x+dx, 0, mask.shape[1]-1)] = 1


def _regress(idx, x, delta, coords, line, low, high, report):
    # Same local regression as panel.scan, axis=1. k is a slope, not radians.
    band = abs(coords-x) < 2.5
    weights = np.minimum(abs(delta[:, band]), 40.)**2
    mass = weights.sum(1)
    ok = mass > 42.
    report["paired"] = _number(ok.mean())
    need(ok.mean() >= .42 and np.ptp(line[ok]) > .5*(high-low), "unpaired_border")
    location = weights[ok]@coords[band]/mass[ok]
    points = line[ok]-.5*(high+low)
    weights = np.minimum(1., np.sqrt(mass[ok])/30.)
    direction = np.column_stack([np.ones_like(points), points])
    w = weights.copy()
    for _ in range(3):
        params = np.linalg.solve((direction.T*w)@direction, (direction.T*w)@location)
        w = weights/np.hypot(1., (location-direction@params)/.7)
    d, k = map(float, params)
    rms = float(np.sqrt(np.average((location-direction@params)**2, weights=w)))
    report.update(slope=_number(k), angle_deg=_number(np.degrees(np.arctan(k))),
                  rms_chart_px=_number(rms), regression="ok")
    return Peak(idx, d, k, rms, report)


def _scan(ev, cam, p, side, masks, audit):
    """Mirror the two panel.scan profiles. Keep a direct production control."""
    try:
        native = panel.scan(ev.eyes, cam, p.patch, p.rotation, p.lower, p.upper, 1, side, 12.)
        audit["native"] = "ok"
    except measure.NUMERIC as exc:
        native = None
        audit["native"] = str(exc)[:72]
    expected = (p.lower if side < 0 else p.upper)[1]
    line = np.linspace(p.lower[0], p.upper[0], 63)[4:-4]
    t = expected+np.arange(-15., 15.01, .5)
    chart = np.empty((len(line), len(t), 2))
    chart[:, :, 1], chart[:, :, 0] = t, line[:, None]
    xyz = p.patch.center+p.patch.scale*chart@(p.patch.basis@p.rotation).T
    gradients = []
    for eye, image in enumerate(ev.eyes):
        uv = panels.project(xyz, cam, eye).astype("f")
        _mark(masks[eye], uv)
        gray = cv2.remap(image, uv, None, cv2.INTER_LINEAR).astype("f")
        inside = ((uv[:, :, 0] >= 1.) & (uv[:, :, 0] < image.shape[1]-2.) &
                  (uv[:, :, 1] >= 1.) & (uv[:, :, 1] < image.shape[0]-2.))
        gradients.append((gray[:, 6:]-gray[:, :-6])*inside[:, 6:]*inside[:, :-6])
    a, b = gradients
    delta = np.sign(a)*np.minimum(abs(a), abs(b))*(a*b > 0.)
    coords = t[3:-3]
    signed = np.array([np.clip(delta*s/24., 0., 1.).mean(0) for s in (-1., 1.)])
    quality = np.maximum(*signed)
    prior = coords-expected
    rank = quality/(1.+(prior/12.)**2+(np.maximum(-side*prior, 0.)/4.)**2)
    peaks = field_edges.peak_list(rank, coords, (abs(prior) <= 12.) & (quality > .18), 2., 4)
    reports = audit["peaks"] = []
    active = []
    for i, (x, strength) in enumerate(peaks):
        j = int(abs(coords-x).argmin())
        contender = bool(strength >= .90*peaks[0][1])
        row = dict(index=i, offset_chart_px=_number(x-expected), rank=_number(strength),
                   ratio=_number(strength/peaks[0][1]), contender=contender,
                   polarity=int(np.sign(signed[1, j]-signed[0, j])),
                   slope=None, angle_deg=None, correction_chart_px=None,
                   independent_region=False, agreement="unavailable")
        reports.append(row)
        try:
            peak = _regress(i, x, delta, coords, line, p.lower[0], p.upper[0], row)
            active.append(peak)
        except measure.NUMERIC as exc:
            row["regression"] = str(exc)[:72]
    if len(peaks) > 1:
        low, high = sorted([peaks[0][0], peaks[1][0]])
        audit["gap_chart_px"] = _number(high-low)
        audit["valley_ratio"] = _number(min(rank[(coords >= low) & (coords <= high)])/peaks[0][1])
    ambiguous = len(peaks) >= 2 and peaks[1][1] >= .90*peaks[0][1]
    need(ambiguous == (audit["native"] == "ambiguous_border"), "profile_control_mismatch")
    if native is not None:
        need(active and active[0].index == 0 and
             np.allclose([active[0].d, active[0].k], native[:2], rtol=0., atol=1.e-8),
             "regression_control_mismatch")
    return active


def _upright(p, foot, cap):
    s = p.patch.scale
    need(max(abs(foot.k), abs(cap.k)) < .065 and abs(foot.k-cap.k) < .05,
         "inconsistent_upright")
    low, high = foot.d*s+p.mid[1], cap.d*s+p.mid[1]
    need(low < -4*s and high > 3*s and high-low > 45*s, "outside_near_level_view")
    v = p.extent[:, 1]
    need(((v >= low-2*s) & (v <= high+2*s)).mean() > .985, "inscribed_height")
    return low, high


def _support(ev, cam, p, rows, bands, trace, *, describe=False):
    """Original flank.contacts Q6 gates. Intersect bands for the common fold."""
    ids, d, rays, level, along, recess = rows
    q = ev.observed[0]
    s, b = p.patch.scale, p.b
    height = max(high-low for low, high in bands)
    low = max(low+.1*(high-low) for low, high in bands)
    high = min(high-.1*(high-low) for low, high in bands)
    inside = ((level > low) & (level < high) & (recess > 8.*s) &
              (recess < .65*(p.hi[0]-p.lo[0])) & (abs(along-p.lo[0]) < 10*s))
    need(inside.sum() >= 80, "no_independent_side")
    fold = float(np.median(along[inside]))
    need(fold > 0 and fold-cam["baseline_mm"]*b[0] > 0 and p.hi[0] > fold+48*s,
         "invisible_fold")
    near, predicted = flank_fast.neighbours(rays, b, cam["fx"]*cam["baseline_mm"], fold, d, inside)
    y, x = np.divmod(ids[near], q.shape[1])
    tiles = np.unique((y//8)*80+x//8)
    trace.update(side_votes=len(near), side_cells=len(tiles))
    need(len(near) >= 60 and len(tiles) >= 10 and np.ptp(y) >= 45 and np.ptp(x) >= 6
         and np.ptp(level[near]) > .50*height, "no_side_span")
    split = []
    both = np.ones(len(near), bool)
    for slot in (1, 2):
        valid = ev.pairs[slot, y, x]
        diff = ev.med[slot, y, x]/64.-cam["d_cx"]-predicted
        need(valid.sum() >= max(48, .60*len(near)) and np.median(abs(diff[valid])) < .50,
             "side_disagreement")
        split.append(float(np.median(diff[valid])))
        both &= valid & (abs(diff) < .75)
    trace["half_offsets_px"] = list(map(_number, split))
    need(abs(split[0]-split[1]) < .14, "side_moved")
    if not describe:
        return fold
    # Determine an interior optical interval from depth observed BOTH times.
    # No width, end position, RGB peak or known object size chooses it.
    v = near[both]
    blocks = np.linspace(low, high, 5)
    spans, centers = [], []
    for l, h in zip(blocks[:-1], blocks[1:]):
        band = v[(level[v] >= l) & (level[v] < h)]
        if len(band) >= 8:
            spans.append(np.percentile(recess[band], 90.))
            centers.append(np.median(along[band]))
    need(len(spans) >= 3, "missing_independent_depth_bands")
    spread = float(np.max(abs(np.asarray(centers)-fold)))
    trace.update(depth_bands=len(spans), fold_jitter_chart_px=_number(spread/s))
    return Fold(fold, float(np.median(spans)), spread)


def _ribs(p, f, cam, eye, levels):
    start = p.patch.distance*p.patch.normal+f.along*p.b
    points = start+levels[:, None]*p.up
    return panels.project(np.stack([points, points+f.depth*p.patch.normal], axis=1), cam, eye)


def _strip(p, f, cam, eye, side, masks, zones, trace):
    """An unseeded vertical sweep covering the entire admissible main band.

    Work at integer pixels. Every retained column must project into the
    other wall, and the full search + derivative footprint must fit, not just
    whichever observation happens to be selected. No peak feeds this helper.
    """
    extent = (p.lo if side < 0 else p.hi)[1]
    # panel.scan's +/-12 search, +/-2.5 regression halo, plus worst tilt.
    lever = abs(f.along-.5*(p.lo[0]+p.hi[0]))
    reach = 15.*p.patch.scale+.065*lever
    ribs = _ribs(p, f, cam, eye, extent+np.array([-reach, 0., reach]))
    x0, y0 = ribs[:, 0, :].T
    dx, dy = (ribs[:, 1]-ribs[:, 0]).T
    sign = np.sign(dx[1])
    trace.update(side_span_px=_number(abs(dx[1])), independent_region=False)
    need((sign*dx > 0.).all(), "edge_on_side")
    # Enforce a gap from both fold and outer end, including uncertainty
    # in their positions over the entire unknown-height interval.
    start = np.max(sign*x0)+2.+f.scatter/p.patch.scale
    stop = np.min(sign*(x0+dx))-1.
    x = (sign*np.arange(np.ceil(start), np.floor(stop)+1.)).astype(int)
    trace["interior_columns"] = len(x)
    need(len(x) >= 7, "short_independent_span")
    y = y0[:, None]+(x-x0[:, None])*(dy/dx)[:, None]
    low, high = np.floor(y.min(0)).astype(int), np.ceil(y.max(0)).astype(int)
    rows = np.arange(low.min()-5, high.max()+6)[:, None]
    mask = masks[eye]
    need((x >= 2).all() and (x < mask.shape[1]-2).all() and
         rows.min() >= 2 and rows.max() < mask.shape[0]-2, "clipped_side")
    clean = ~np.any(mask[rows, x] != 0, axis=0)
    trace["overlap_columns"] = int((~clean).sum())
    need(clean.sum() >= 7, "front_overlap")
    x = x[clean]
    if zones is not None:
        need(not zones[rows, x].any(), "motion_at_object")
    trace.update(columns=len(x), independent_region=True)
    return x, rows, low[clean], high[clean], float(x0[1])


def _fit_strip(part, eye, strip, p, f, cam, trace):
    """Fit a free line in one eye and half, outside every broad scan tap."""
    x, rows, low, high, xref = strip
    name = ("left", "right")[eye]
    im = np.stack([frame[name][rows, x] for frame in part]).astype(float)
    y = rows[2:-2]
    grad = .5*(im[:, 4:]+im[:, 3:-1]-im[:, 1:-3]-im[:, :-4])
    mean = grad.mean(0)
    inside = (y >= low) & (y <= high)
    strength = np.where(inside, abs(mean), 0.)
    idx = strength.argmax(0)
    ix = np.arange(len(x))
    peak = mean[idx, ix]
    polarity = int(np.sign(np.median(peak)))
    noise = grad[:, idx, ix].std(0)
    usable = ((peak*polarity > np.maximum(6., 5.*noise)) &
              ((grad[:, idx, ix]*polarity > 2.).all(0)))
    trace.update(step_dn=_number(np.median(abs(peak))), sign=polarity,
                 paired_columns=int(usable.sum()))
    need(usable.sum() >= max(7, .75*len(x)), "no_stable_step")
    center = y[idx, 0]
    # A second coherent change, even with reverse polarity, makes the
    # region inconclusive. Keep a single interpretation across both halves.
    rival = np.max(np.where((abs(y-center) >= 4) | (mean*polarity < 0.), strength, 0.), axis=0)
    compete = rival > .65*abs(peak)
    trace["rival_fraction"] = _number(compete.mean())
    need(compete.mean() < .25, "multiple_short_steps")
    usable &= ~compete & (center > low+1) & (center < high-1)
    need(usable.sum() >= max(7, .70*len(x)), "insufficient_columns")
    w = np.where(abs(y-center) <= 2, np.maximum(polarity*mean, 0.)**2, 0.)
    values = ((y*w).sum(0)/np.maximum(1.e-10, w.sum(0)))[usable]
    xx = x[usable]-xref
    need(np.ptp(xx) >= 6 and np.min(abs(xx)) <= np.ptp(xx), "long_extrapolation")
    mat = np.column_stack([np.ones_like(xx), xx])
    weight = np.ones_like(xx)
    for _ in range(3):
        fit = np.linalg.solve((mat.T*weight)@mat, (mat.T*weight)@values)
        dev = values-mat@fit
        weight = 1./np.hypot(1., dev/.35)
    rms = float(np.sqrt(np.mean(dev**2)))
    lev = np.sqrt(np.linalg.inv((mat.T*weight)@mat)[0, 0])
    trace.update(rms_px=_number(rms), leverage=_number(lev), gradient=_number(fit[1]))
    need(rms < .42 and np.max(abs(dev)) < .90 and lev < 1.6, "weak_short_line")
    # Pull a unit-normal image line back to the camera. K differs in cx
    # between eyes. Baseline belongs only in the right camera centre.
    slope = fit[1]
    l = np.array([-slope, 1., slope*xref-fit[0]])/np.hypot(1., slope)
    m = np.array([l[0]*cam["fx"], l[1]*cam["fy"],
                  l[0]*(cam["cx"]-eye*cam["d_cx"])+l[1]*cam["cy"]+l[2]])
    O = np.array([eye*cam["baseline_mm"], 0., 0.])
    F = p.patch.distance*p.patch.normal+f.along*p.b
    need(abs(m@p.up) > .25*cam["fy"], "parallel_short_line")
    level = float(-m@(F-O)/(m@p.up))
    X = F+level*p.up-O
    need(X[2] > 0., "behind_camera")
    # The free fit must also point toward the short-plane vanishing point.
    a = p.patch.normal
    tangent = (a[:2]-X[:2]*a[2]/X[2])*[cam["fx"], cam["fy"]]
    turn = float(abs(l[:2]@panels.unit(tangent)))
    # Magnitude of the extrapolation and the observed Q6 fold scatter
    # both count against an apparent match. This is a guard, not a CI.
    sigma = .15+lev*max(.10, rms)+f.scatter*abs(m@p.b)/X[2]
    trace.update(direction_sine=_number(turn), guard_px=_number(sigma))
    need(turn < .10, "short_direction_mismatch")
    need(sigma < .75, "uncertain_extrapolation")
    return Line(m, O, level, sigma, polarity)


def _observe(frames, cam, p, f, side, masks, zones, report):
    checks = report["short"] = {}
    lines = []
    for eye, tag in enumerate(("left", "right")):
        r = checks[tag] = {}
        try:
            strip = _strip(p, f, cam, eye, side, masks, zones, r)
        except measure.NUMERIC as exc:
            r["reason"] = str(exc)[:72]
            continue
        for k, part in enumerate((frames[:4], frames[4:]), start=1):
            info = r[str(k)] = {}
            try:
                lines.append(_fit_strip(part, eye, strip, p, f, cam, info))
                info["reason"] = "ok"
            except measure.NUMERIC as exc:
                info["reason"] = str(exc)[:72]
    report["independent_region"] = all(c.get("independent_region", False) for c in checks.values())
    report["accepted_lines"] = len(lines)
    report["consistent"] = False
    if len(lines) == 4:
        heights = np.array([line.elevation for line in lines])/p.patch.scale
        report["spread_chart_px"] = _number(np.ptp(heights))
        time_gap = max(abs(heights[0]-heights[1]), abs(heights[2]-heights[3]))
        report["half_gap_chart_px"] = _number(time_gap)
        report["consistent"] = bool(time_gap < .6 and np.ptp(heights) < 1. and
                                    len({line.polarity for line in lines}) == 1)
    return lines


def _compare(p, f, peaks, lines, report):
    F = p.patch.distance*p.patch.normal+f.along*p.b
    arm = (f.along-p.mid[0])/p.patch.scale-.5*(p.lower[0]+p.upper[0])
    for peak in peaks:
        r = peak.report
        correction = peak.k*arm
        r.update(correction_chart_px=_number(correction),
                 independent_region=report["independent_region"])
        mids, ends, guard = [], [], []
        for line in lines:
            mid = F+(p.mid[1]+peak.d*p.patch.scale)*p.up-line.origin
            end = mid+correction*p.patch.scale*p.up
            need(min(mid[2], end[2]) > 0., "behind_camera")
            mids.append(float((line.plane@mid)/mid[2]))
            ends.append(float((line.plane@end)/end[2]))
            guard.append(line.sigma+peak.sigma*abs(line.plane@p.up)*p.patch.scale/end[2])
        if len(lines) == 4:
            r.update(mid_error_px=list(map(_number, mids)), fold_error_px=list(map(_number, ends)),
                     worst_guard_px=_number(max(guard)))
        if not report["consistent"]:
            continue
        error, budget = np.array(ends), np.array(guard)
        if np.max(abs(error)+budget) < 1.25:
            r["agreement"] = "supported"
        elif np.min(abs(error)-budget) > 1.25 and abs(np.sign(error).sum()) == 4:
            r["agreement"] = "contradicted"
        else:
            r["agreement"] = "inconclusive"


def _decide(edge):
    """A missing or noisy short edge must never be a vote against a rival."""
    rivals = [v for v in edge["peaks"] if v["contender"]]
    supported = [v for v in rivals if v["agreement"] == "supported"]
    if len(supported) == 1 and all(v is supported[0] or v["agreement"] == "contradicted"
                                   for v in rivals):
        edge["unique"] = supported[0]["index"]
        return supported[0]["index"]
    return None


def _burst(ev, frames):
    need(len(frames) == 8 and all(v.dtype == DTYPE and not v.flags.writeable and
         v.shape == (480, 640) for v in frames), "read_only_burst")
    need(all(np.shares_memory(ev.items[i], frames[j]) for i, j in enumerate((7, 3, 7))),
         "unrelated_evidence")
    need(not any(np.shares_memory(a, b) for i, a in enumerate(frames) for b in frames[:i]),
         "reused_exposure")
    # Native Evidence's full eight-frame means are rounded ties-to-even.
    for eye, key in enumerate(("left", "right")):
        total = np.zeros((480, 640), "u2")
        for frame in frames:
            total += frame[key]
        need(np.array_equal(np.rint(total.astype("f")*.125), ev.eyes[eye]), "unrelated_evidence")


def _run(ev, cam, frames, wall, zones, audit):
    _burst(ev, frames)
    try:
        original = flank.contacts(ev, cam, wall)
        audit["native"] = "ok"
    except measure.NUMERIC as exc:
        original = None
        audit["native"] = str(exc)[:72]
    p = _plane(ev, cam, wall)
    masks = [np.zeros(im.shape, "u1") for im in ev.eyes]
    edges = [audit["foot"], audit["cap"]]
    peaks = [_scan(ev, cam, p, s, masks, edge) for s, edge in zip((-1, 1), edges)]
    options = [[v for v in group if v.report["contender"]] for group in peaks]
    for edge, active in zip(edges, options):
        need(edge["native"] in ("ok", "ambiguous_border") and active, edge["native"])
    need(audit["native"] in ("ok", "ambiguous_border"), audit["native"])
    masks = [cv2.dilate(m, np.ones((5, 5), "u1")) for m in masks]
    excluded = None
    if zones is not None:
        excluded = cv2.dilate(zones.excluded.astype("u1"), np.ones((57, 57), "u1")).astype(bool)
        need(not any(np.any(m & excluded) for m in masks), "motion_at_object")
    ids, d, rays, xyz = flank_fast.rows(*ev.observed, cam)
    rows = (ids, d, rays, xyz@p.up, xyz@p.b, xyz@p.patch.normal-p.patch.distance)
    del xyz
    candidates = {}
    intervals = []
    for foot, cap in product(*options):
        record = dict(foot=foot.index, cap=cap.index)
        audit["pairs"].append(record)
        try:
            band = _upright(p, foot, cap)
            intervals.append(band)
            fold = _support(ev, cam, p, rows, [band], record)
            record["reason"] = "ok"
            candidates[(foot.index, cap.index)] = fold
        except measure.NUMERIC as exc:
            record["reason"] = str(exc)[:72]
    need(candidates, "no_native_pair")
    if original is not None:
        need((0, 0) in candidates and abs(original.fold-candidates[(0, 0)]) < 1.e-7,
             "contact_control_mismatch")
    # Even alternatives failing their individual side test cannot disappear
    # from the common interior or count as physical counter-evidence.
    common = _support(ev, cam, p, rows, intervals, audit["common"], describe=True)
    del rows
    winners = []
    for s, group, report in zip((-1, 1), peaks, edges):
        obs = _observe(frames, cam, p, common, s, masks, excluded, report)
        _compare(p, common, group, obs, report)
        winners.append(_decide(report))
    for row in audit["pairs"]:
        pair = row["foot"], row["cap"]
        if pair in candidates:
            row["fold_difference_chart_px"] = _number((candidates[pair]-common.along)/p.patch.scale)
    if None in winners:
        return "unresolved" if original is None else "native_not_corroborated"
    key = tuple(winners)
    need(key in candidates, "unsupported_native_pair")
    need(abs(candidates[key]-common.along) < .50*p.patch.scale, "different_fold")
    return "native_corroborated" if original is not None else "independent_preference"


def contacts(ev, cam, frames, wall, *, zones=None):
    """Trace both accepted and rejected contacts without ever issuing a model.

    audit.native is the unmodified flank.contacts result. foot/cap.peaks[i]
    records the broad-face fit and signed residuals before/after extrapolation.
    The 4-value order is left first half, left second, right first, right second.
    A unique index only compares competing peaks on that edge, conditional on
    a common depth-supported fold. Spatial separation applies to panel.scan
    photometry, not to shared orientation, rectification or Q6 measurements.
    Motion, identity, visibility and all later release checks remain mandatory.
    """
    start = perf_counter()
    audit = dict(diagnostic_only=True, metric=False, accuracy_verified=False,
                 native="not_run", foot={}, cap={}, pairs=[], common={})
    try:
        status = _run(ev, cam, frames, wall, zones, audit)
    except measure.NUMERIC as exc:
        status = audit["reason"] = str(exc)[:72]
    audit["elapsed_ms"] = _number((perf_counter()-start)*1000.)
    return {"methods": {"cross_seam": status}, "audit": audit}


analyze = contacts
