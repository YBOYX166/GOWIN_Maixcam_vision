"""Development-only radiometric update of an already verified stereo solid.

The input is a reviewed cuboid from the same eight immutable exposures.
No new face, missing extent or absent solid can be supplied by this code.
The optical evidence uses integer sensor pixels and no resampled Q6 values.
"""
from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np
from scipy.special import ndtr

from geometry_v11 import measure, panels
from geometry_v11.joint import current, lines
from geometry_v11.optics import projective as pg
from geometry_v11.panels import need
from geometry_v11.quality import solid_evidence, visibility
from geometry_v11.v19 import acquire, metric_native

# A fixed support in *sensor pixels*, independent of the metric range.
SAMPLES = np.arange(-7., 7.01)
LOC = np.arange(-3.5, 3.501, .125)
BLUR = (.72, 1.12, 1.64)
# Eliminate unknown local bias and illumination slope analytically.
DETREND = (np.eye(len(SAMPLES))-1./len(SAMPLES)
           - np.outer(SAMPLES, SAMPLES)/(SAMPLES@SAMPLES))


def reason(exc):
    s = str(exc)
    if not s.isascii() or not s.isidentifier() or len(s) > 72:
        raise exc
    return s


@dataclass(frozen=True)
class Fit:
    offset: np.ndarray
    contrast: np.ndarray
    confidence: np.ndarray
    shadow: np.ndarray


@dataclass(frozen=True)
class Ribbon:
    edge: tuple
    base: bool
    outer: bool
    anchor: np.ndarray   # eye, samples, xy
    normal: np.ndarray   # eye, xy
    jac: np.ndarray      # eye, samples, six displacements in nominal pixels
    span: float
    raw: np.ndarray      # time half, eye, samples, integer slots
    safe: np.ndarray


@dataclass(frozen=True)
class Datum:
    edge: tuple
    zone: int
    half: int
    eye: int
    shift: float
    jac: np.ndarray
    weight: float


@dataclass(frozen=True)
class Evidence:
    pose: object
    native: object
    ribbons: list
    contact: object
    signed: np.ndarray
    floor_note: str


@lru_cache(maxsize=2)
def _dictionary(crease):
    """Integrated step, optionally with a distinguishable dark contact valley.

    All templates fit independent gain and exposure slopes in every scanline.
    A luma valley is never itself accepted as evidence of ground contact.
    """
    x = (SAMPLES[None, None, :]-LOC[:, None, None])/np.array(BLUR)[None, :, None]
    step = ndtr(x)
    parts = [step]
    if crease:
        parts.append(np.exp(-.5*x*x))
    basis = np.stack(parts, axis=-1).reshape(-1, len(SAMPLES), len(parts))
    flat = DETREND@basis
    inv = np.linalg.pinv(flat)
    return flat, inv


def _fit(y, crease=False):
    """Subpixel variable projection on native columns or rows.

    Compare shapes after annihilating affine shading. Location is measured
    with respect to the *integer* middle pixel, even for a diagonal edge.
    """
    shape = y.shape[:-1]
    z = y.reshape(-1, y.shape[-1])@DETREND
    energy = np.einsum("ij,ij->i", z, z)
    rotation = np.arange(len(z))
    best_energy = np.zeros(len(z))
    pos, sign, confidence = [np.zeros(len(z)) for _ in range(3)]
    shadow = np.zeros(len(z), bool)
    for dark in ((False, True) if crease else (False,)):
        basis, inv = _dictionary(dark)
        step = z@inv[:, 0].T
        saved = step*(z@basis[:, :, 0].T)
        if dark:
            valley = z@inv[:, 1].T
            saved += valley*(z@basis[:, :, 1].T)
            # Penalize the extra parameter and require both flanks to
            # resolve a dark valley instead of fitting an arbitrary second edge.
            saved -= np.maximum(16., .08*energy)[:, None]
            saved[valley >= -np.maximum(6., .55*abs(step))] = -np.inf
        grid = saved.reshape(len(z), len(LOC), len(BLUR))
        winner = saved.argmax(axis=1)
        j, b = np.divmod(winner, len(BLUR))
        score = saved[rotation, winner]
        valid = (j > 0) & (j < len(LOC)-1) & (score > best_energy)
        if not valid.any():
            continue
        k = np.clip(j, 1, len(LOC)-2)
        peak = grid[rotation, k, b]
        left = grid[rotation, k-1, b]
        right = grid[rotation, k+1, b]
        clean = np.isfinite(left) & np.isfinite(right) & np.isfinite(peak)
        offset = np.zeros(len(z))
        offset[clean] = (.5*(right[clean]-left[clean])/
                         np.maximum(2.*peak[clean]-left[clean]-right[clean], .001))
        estimated = LOC[j]+(LOC[1]-LOC[0])*np.clip(offset, -.5, .5)
        intensity = step[rotation, winner]
        if dark:
            intensity = valley[rotation, winner]
        ratio = score/np.maximum(1., energy)
        quality = np.clip((ratio-.42)/.56, 0., 1.)*abs(intensity)/np.hypot(8., intensity)
        quality[(abs(intensity) < 5.) | (score < 30.)] = 0.
        pos[valid] = estimated[valid]
        sign[valid] = intensity[valid]
        confidence[valid] = quality[valid]
        best_energy[valid] = score[valid]
        shadow[valid] = dark
    return Fit(*(a.reshape(shape) for a in (pos, sign, confidence, shadow)))


def _ribbon(poses, frames, edge):
    """Each sample follows the same world fraction in both calibrated eyes."""
    a, b, outer = edge
    pose, xyz, uv = poses
    start, end = uv[:, a], uv[:, b]
    tangent = end-start
    length = np.linalg.norm(tangent, axis=1)
    need(length.min() >= 15., "short_projection")
    n = tangent[:, ::-1]*[-1., 1.]/length[:, None]
    if outer:
        n *= np.sign(np.einsum("ij,ij->i", n, .5*(start+end)-uv.mean(1)))[:, None]
    need(n[0]@n[1] > .94, "inconsistent_normals")
    u = np.linspace(.11, .89, min(39, int(length.min()*.7)))
    world = xyz[a]+u[:, None]*(xyz[b]-xyz[a])
    p = lines.projection(world, pose.cam)
    nearest = np.rint(p)
    axis = np.argmax(abs(n), axis=1)
    step = np.eye(2)[axis]*np.sign(n[np.arange(2), axis])[:, None]
    xy = (nearest[:, :, None, :]+SAMPLES[:, None]*step[:, None, None, :]).astype(int)
    size = np.array(frames[0].shape[::-1])
    safe = np.all((xy >= 1) & (xy < size-1), axis=(0, 2, 3))
    # Near-parallel projections can be one unresolved lid in both views.
    # Exclude the affected lanes, do not localize two edges on one slope.
    for first, last, _ in lines.visible(xyz, pose.cam):
        if (first, last) == (a, b):
            continue
        q = uv[:, first]
        d = uv[:, last]-q
        l = np.linalg.norm(d, axis=1)
        m = d[:, ::-1]*[-1., 1.]/np.maximum(.001, l[:, None])
        agreed = abs(np.sum(n*m, axis=1)) > .94
        v = p-q[:, None]
        gap = abs(np.sum(v*m[:, None], axis=2))
        along = np.sum(v*d[:, None], axis=2)/np.maximum(.001, l[:, None]**2)
        safe &= ~np.any(agreed[:, None] & (gap < 5.5) & (along >= 0.) & (along <= 1.), axis=0)
    need(safe.sum() >= 8, "unresolved_projection")
    xy = np.clip(xy, 0, size-1)
    values = []
    for group in (frames[:4], frames[4:]):
        sensors = []
        for eye, name in enumerate(("left", "right")):
            x, y = xy[eye].transpose(2, 0, 1)
            sensors.append(np.mean([frame[name][y, x] for frame in group], axis=0))
        values.append(sensors)
    # A translation parallel to the sampled edge cannot move its image
    # line. Signed offsets on the two perpendicular axes are observable.
    jac = np.zeros((2, len(u), 6))
    for eye in (0, 1):
        rel = world-[eye*pose.cam["baseline_mm"], 0., 0.]
        m = n[eye]*[pose.cam["fx"], pose.cam["fy"]]
        deriv = np.c_[np.tile(m, (len(u), 1)), -rel[:, :2]@m/rel[:, 2]]
        deriv *= pose.displacement()/rel[:, 2, None]
        for k, bit in enumerate(lines.BITS):
            if bit != (a ^ b):
                jac[eye, :, k+3*int(bool(a & bit))] = deriv@pose.axes[k]
    return Ribbon((a, b), not ((a | b) & 1), outer, p, n, jac, float(length.min()),
                  np.asarray(values), safe)


def _contact(chart, ev, pose, bands):
    """Measure the same floor *outside* the lower silhouette.

    A coherent floor return is required in both disjoint time halves across
    the width and outward distance. A shadow alone is not a support plane.
    """
    step = pose.displacement()
    align = chart.n@pose.axes[0]
    need(align > np.cos(np.deg2rad(3.)), "leaning_upright")
    base = pose.points()[::2]@chart.n
    need(np.ptp(base)/step < 2.2, "tilted_contact")
    offsets = np.arange(12., 36., 3.)
    samples = [r.anchor[0, :, None, :]+r.normal[0]*offsets[:, None]
               for r in bands if r.base and r.outer]
    need(samples, "no_base_band")
    xy = np.concatenate(samples, axis=0)
    h, w = ev.observed[0].shape
    x, y = np.rint(xy).astype(int).transpose(2, 0, 1)
    inside = (x >= 1) & (x < w-1) & (y >= 1) & (y < h-1)
    x, y = np.clip(x, 0, w-1), np.clip(y, 0, h-1)
    ray = ((x-chart.cam["cx"])/chart.cam["fx"]*chart.n[0]
           +(y-chart.cam["cy"])/chart.cam["fy"]*chart.n[1]+chart.n[2])
    expected = -chart.F*chart.B*ray/chart.h
    need(np.ptp(x[inside]) >= 26. if inside.any() else False, "short_contact")
    targets = []
    for half in (1, 2):
        q = ev.med[half, y, x]
        eligible = inside & ev.pairs[half, y, x] & (q > 0) & (q < 6144)
        d = q/64.-chart.cam["d_cx"]
        ok = eligible & (abs(d-expected) < .55) & (d > 3.)
        rows, cols = np.nonzero(ok)
        need(len(rows) >= 24 and len(rows) > .55*eligible.sum()
             and np.ptp(x[ok]) > .54*np.ptp(x[inside])
             and len(np.unique(rows)) >= 9 and np.ptp(cols) >= 4, "unconfirmed_floor")
        # Use median heights of spatial strips, not the number of pixels.
        field = (ray[ok]*(chart.F*chart.B)/d[ok]-np.mean(base))/(step*align)
        strips = x[ok]//12
        groups = np.array([np.median(field[strips == key]) for key in np.unique(strips)])
        need(len(groups) >= 4, "narrow_floor")
        midpoint = np.median(groups)
        need(np.median(abs(groups-midpoint)) < 1.4, "uneven_floor")
        targets.append(float(midpoint))
    prior = (-chart.h-base.mean())/(step*align)
    need(abs(targets[0]-targets[1]) < .85 and max(abs(u-prior) for u in targets) < 2.,
         "ground_conflict")
    return np.array(targets)


def collect(state, frames):
    """All fitters share the identical reviewed cuboid and input evidence."""
    need(len(frames) == 8 and all(not f.flags.writeable for f in frames), "immutable_burst")
    need(state.trace.get("floor_observed", False), "unobserved_floor")
    pose = pg.Pose.read(state.proposal["corners"], state.chart.cam)
    xyz = pose.points()
    signed = np.r_[xyz[0]@pose.axes.T, xyz[7]@pose.axes.T]
    native = metric_native.samples(state.evidence, pose)
    bands = []
    uv = lines.projection(xyz, pose.cam)
    for edge in lines.visible(xyz, pose.cam):
        try:
            bands.append(_ribbon((pose, xyz, uv), frames, edge))
        except panels.Rejected:
            continue
    need(len(bands) >= 2, "few_bands")
    try:
        contact = _contact(state.chart, state.evidence, pose, bands)
        floor_note = "measured"
    except panels.Rejected as exc:
        contact = None
        floor_note = reason(exc)
    return Evidence(pose, native, bands, contact, signed, floor_note)


def _groups(band, joint, floor):
    """Require agreement of time halves and eyes at the same world fractions.

    Contrast may change sign across an edge. It cannot reverse between
    stereo partners or exposures of the same individual scanline.
    """
    fit = _fit(band.raw, crease=band.base and joint)
    n = band.normal
    anchor = ((np.rint(band.anchor)-band.anchor)*n[:, None]).sum(-1)
    scale = np.max(abs(n), axis=1)
    shift = anchor[None]+fit.offset*scale[None, :, None]
    weight = fit.confidence.min(axis=(0, 1))
    valid = band.safe & (weight >= .18)
    valid &= abs(np.sign(fit.contrast).sum(axis=(0, 1))) == 4
    valid &= np.max(abs(shift[1]-shift[0]), axis=0) < .52
    valid &= np.max(abs(shift[:, 1]-shift[:, 0]), axis=0) < .97
    shadow = fit.shadow.any(axis=(0, 1))
    if shadow.any():
        if floor is None:
            valid &= ~shadow
        else:
            expected = band.jac[None, :, :, 0]*floor[:, None, None]
            agree = np.max(abs(shift-expected), axis=(0, 1)) < 1.
            valid &= ~shadow | (agree & fit.shadow.all(axis=(0, 1)))
            # A shadow centre has larger systematic uncertainty than an
            # isolated edge. Do not count many shadow lanes as multiple
            # independent subpixel observations of a physical contact.
            weight[shadow] *= .35
    if valid.sum() < max(5, .23*len(valid)):
        return []
    # Rows of a single physical edge are correlated. Compress independent
    # strips instead of letting a finely sampled line dominate the solve.
    pooled = shift.mean(axis=(0, 1))
    center = np.median(pooled[valid])
    robust = valid & (abs(pooled-center) < 1.25)
    count = min(5, max(3, int(band.span//14)))
    seen = []
    records = []
    for k, sector in enumerate(np.array_split(np.arange(len(valid)), count)):
        ids = sector[robust[sector]]
        if len(ids) < 2:
            continue
        seen.append(k)
        reliability = (weight[ids].mean()*np.sqrt(len(ids)/len(sector)) /
                       (.30 if band.outer else .39))
        for half in (0, 1):
            for eye in (0, 1):
                values = shift[half, eye, ids]
                location = np.median(values)
                scatter = np.median(abs(values-location))
                sigma = np.hypot(1., scatter/.32)
                records.append(Datum(band.edge, k, half, eye, float(location),
                                     band.jac[eye, ids].mean(0), float(reliability/sigma)))
    if len(seen) < 2 or seen[-1]-seen[0] < max(1, count//2):
        return []
    return records


def _exterior(ev, pose, band):
    """Challenge silhouette shifts outside the matching window.

    A geometrically nearer sheet or a solid continuation of the same
    surface through two exterior strips vetoes this edge. Missing exterior
    Q6 cannot supply positive evidence. A base has a separate ground test.
    """
    if not band.outer or band.base:
        return True
    a, b = band.edge
    cam = pose.cam
    v = pose.points()
    fraction = np.linspace(.11, .89, band.anchor.shape[1])
    depth = v[a, 2]*(1.-fraction)+v[b, 2]*fraction
    expected = (cam["fx"]*cam["baseline_mm"]/depth)[:, None]
    xy = band.anchor[0, :, None]+band.normal[0]*np.arange(11., 26.)[:, None]
    h, w = ev.observed[0].shape
    x, y = np.rint(xy).astype(int).transpose(2, 0, 1)
    safe = (x > 1) & (x < w-2) & (y > 1) & (y < h-2)
    x, y = np.clip(x, 0, w-1), np.clip(y, 0, h-1)
    for half in (1, 2):
        q = ev.med[half, y, x]
        valid = safe & ev.pairs[half, y, x] & (q > 0) & (q < 6144)
        d = q/64.-cam["d_cx"]
        same = valid & (d >= expected-.45)
        if min(same[:, :7].mean(), same[:, 7:].mean()) > .40:
            return False
    return True


@dataclass(frozen=True)
class Equations:
    optical: tuple
    depth: tuple
    level: tuple

    def loss(self, delta):
        values = []
        for J, target, weight, limit in (self.optical, self.depth, self.level):
            error = J@delta-target
            values.append(float((weight**2)@(np.hypot(1., error/limit)-1.))*limit**2)
        return np.asarray(values)

    def solve(self):
        A, target, w, _ = self.optical
        # A known plane is not a license to move an unseen boundary.
        # Only directions with measured optical leverage are considered.
        active = np.linalg.norm(A*w[:, None], axis=0) >= .52
        need(active.any(), "no_observed_coordinate")
        delta = np.zeros(6)
        for _ in range(7):
            h = np.eye(6)/2.5**2
            rhs = np.zeros(6)
            for J, y, weight, limit in (self.optical, self.depth, self.level):
                e = J@delta-y
                wt = weight**2/np.hypot(1., e/limit)
                h += (J.T*wt)@J
                rhs += J.T@(wt*y)
            h = h[np.ix_(active, active)]
            need(np.linalg.cond(h) < 1.e5, "poor_condition")
            new = np.linalg.solve(h, rhs[active])
            dist = np.max(abs(new-delta[active]))
            delta[active] = new
            if dist < 1.e-5:
                break
        # With the weak prior removed, reject ambiguous changed offsets.
        information = h-np.eye(len(h))/2.5**2
        sigma = np.sqrt(np.diag(np.linalg.inv(information+np.eye(len(h))*1.e-8)))
        need(not np.any((abs(delta[active]) > .12) & (sigma > 2.5)), "aperture_problem")
        return delta


def _equations(obs, records, joint, part):
    pose = obs.pose
    selected = [r for r in records if part is None or part == r.half]
    need(len({r.edge for r in selected}) >= 2, "too_few_edges")
    A = np.array([r.jac for r in selected])
    target = np.array([r.shift for r in selected])
    weights = np.array([r.weight for r in selected])/(np.sqrt(2.) if part is None else 1.)
    optical = A, target, weights, .42

    # The two independent Q6 subsets use the same geometry but different
    # exposures. Samples were selected before knowing their residuals.
    data = obs.native.subset(None if part is None else part+1)
    need(sum(n >= 4 for n in data.counts) >= 2, "one_native_surface")
    axis = data.ray[:, 3].astype(int)
    item = axis+3*(data.index[axis] != 0)
    denom = obs.signed[item]
    need(min(abs(denom)) > 1., "plane_at_lens")
    fb = pose.cam["fx"]*pose.cam["baseline_mm"]
    pred = fb*np.sum(data.ray[:, :3]*pose.axes[axis], axis=1)/denom
    J = np.zeros((len(pred), 6))
    J[np.arange(len(pred)), item] = -pred*pose.displacement()/denom
    depth = J, data.code-pred, data.inverse_sigma, .16

    # Add a floor equation only when the burst independently measures
    # that floor next to this object and the base itself has an image edge.
    if joint and obs.contact is not None and np.max(abs(A[:, 0])) > .22:
        level = obs.contact.mean() if part is None else obs.contact[part]
        level = np.eye(1, 6), np.array([level]), np.array([1./.60]), .65
    else:
        level = np.empty((0, 6)), np.empty(0), np.empty(0), .65
    return Equations(optical, depth, level)


def _translated(pose, delta):
    move = pose.displacement()*delta
    center = pose.center+.5*(move[3:]+move[:3])@pose.axes
    size = pose.side+move[3:]-move[:3]
    need(size.min() > 1., "invalid_span")
    return pg.Pose(center, pose.axes, size, pose.cam)


def _pixels(a, b):
    duv = lines.projection(a.points(), a.cam)-lines.projection(b.points(), b.cam)
    return float(np.max(np.linalg.norm(duv, axis=2)))


def propose(obs, ev, *, joint, trace):
    """Two disjoint fits must improve each other's optical measurements."""
    records = []
    outside = []
    for r in obs.ribbons:
        if not _exterior(ev, obs.pose, r):
            outside.append(list(map(int, r.edge)))
            continue
        records.extend(_groups(r, joint, obs.contact))
    trace["bands"] = len(obs.ribbons)
    trace["exterior_veto"] = outside
    trace["ground_check"] = obs.floor_note
    trace["edges"] = sorted({str(r.edge[0])+str(r.edge[1]) for r in records})
    trace["zones"] = len(records)//4
    trace["local_ground"] = obs.contact is not None
    first, last, both = [_equations(obs, records, joint, part) for part in (0, 1, None)]
    trace["ground_used"] = bool(len(both.level[1]))
    p, q = first.solve(), last.solve()
    pose = obs.pose
    difference = _pixels(_translated(pose, p), _translated(pose, q))
    trace["half_spread_px"] = difference
    need(difference < .55, "split_disagreement")
    delta = both.solve()
    trial = _translated(pose, delta)
    trace["offset_px"] = delta.tolist()
    trace["dimensions_change_mm"] = (trial.side-pose.side).tolist()
    gains = []
    for equation, holdout in ((first, q), (last, p)):
        initial = equation.loss(np.zeros(6))
        for displacement in (holdout, delta):
            gain = initial-equation.loss(displacement)
            need(gain[0] > .003 and gain.sum() > .003, "no_held_gain")
            gains.append(float(gain[0]))
    trace["optical_gain"] = min(gains)
    need(_pixels(pose, trial) > .06, "already_aligned")
    need(_pixels(pose, trial) <= 4. and np.max(abs(np.log(trial.side/pose.side))) <= np.log(1.08),
         "outside_local_basin")
    need(np.array_equal(lines.facing(pose.points(), pose.cam),
                        lines.facing(trial.points(), pose.cam)), "changed_faces")
    # Check the exact nonlinear depth residuals. The fit itself uses a
    # derivative, but these checks are in measured Q6 disparity pixels.
    for k in (1, 2):
        native = obs.native.subset(k)
        before = abs(native.error(pose.points(), pose.cam))
        after = abs(native.error(trial.points(), trial.cam))
        need(np.median(after) <= min(.28, np.median(before)+.025), "weaker_depth")
        for axis, count in enumerate(native.counts):
            if count < 4:
                continue
            mask = native.ray[:, 3] == axis
            need(np.median(after[mask]) <= min(.48, np.median(before[mask])+.045),
                 "weaker_depth_face")
    if joint and obs.contact is not None:
        gap_before = abs(np.median(obs.contact))
        gap_after = abs(delta[0]-np.median(obs.contact))
        need(gap_after <= max(.55, gap_before+.10), "ground_separation")
    return trial


def install(initial, baseline, frames, obs, *, joint):
    """Install only a fully verified correction. Otherwise keep the baseline.

    The cold hypothesis, original refinement and this correction are all
    measured on the same burst. No new previous-frame model is carried.
    """
    need(initial.evidence is baseline.evidence and initial.chart is baseline.chart,
         "unrelated_burst")
    need(np.allclose(obs.pose.points(), baseline.proposal["corners"], atol=1.e-6),
         "different_prior")
    ev, chart = baseline.evidence, baseline.chart
    name = "edge_joint" if joint else "edge_luma"
    info = dict(applied=False, accuracy_verified=False)
    trace = dict(baseline.trace, recover_edge=info)
    try:
        trial = propose(obs, ev, joint=joint, trace=info)
        # Enforce the original trust radius relative to the *original*
        # optical seed too, so this cannot accumulate successive updates.
        seed = pg.Pose.read(initial.proposal["corners"], chart.cam)
        need(_pixels(seed, trial) <= 4. and
             np.max(abs(np.log(trial.side/seed.side))) <= np.log(1.08), "cold_radius")
        need(np.linalg.norm(trial.axes[0]-chart.n) <= np.deg2rad(3.), "conflicting_upright")
        result = measure.geometry(trial.side[[1, 2, 0]], trial.points(), chart.cam)
        proposed = dict(result, method=baseline.proposal["method"],
                        review=dict(applied=True, path=name))
        if baseline.zones is not None:
            baseline.zones.disjoint(proposed)
        engine = current.Refit(chart, ev.eyes, *ev.observed, proposed)
        visibility.check(frames, chart.cam, proposed)
        solid_evidence.check(proposed, chart.cam, ev.eyes, ev.observed, refit=engine)
        acquire.half_check(trace, ev, engine, review=True)
        if trace.get("source") == "measured_compact":
            from geometry_v11.v19 import discover_compact
            trace["review_held"] = discover_compact.recheck(proposed, chart, ev, frames)
    except measure.NUMERIC as exc:
        info["reason"] = reason(exc)
        return replace(baseline, trace=trace)
    info["applied"] = True
    trace["review"] = name
    return replace(baseline, proposal=proposed, engine=engine, trace=trace)
