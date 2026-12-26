"""Independent study of dark occluding contours using the *far* texture.

At a right silhouette the right eye sees an extra strip of background.
Transfer its texture to the left eye using disparity measured well outside
the object. Locate where the transferred texture first ceases to explain
the left pixels. At a left silhouette exchange the eyes and reverse x.
This diagnostic may abstain even on a genuine opaque object: uniform or
repeated backgrounds, adjacent obstructions and sub-PSF exposed strips
cannot identify the missing contour.

analyze(ev, cam, raw, uv0, k) returns scalar diagnostics only. supplement()
can supply a missing optical vertical to a separate offline experiment. It
never returns depths, lengths, projected vertices or a success certificate.
No enclosure, support plane, model dimensions or nominal target distance.
Caller owns source validation, motion, independent half-window checks,
cross-checks against measured structure, and the final error budget.
"""
from dataclasses import dataclass
from math import erf

import numpy as np
import corner_bundle_study as cb
import optical_hinge_study as optical
from geometry_v11 import measure
from geometry_v11.joint import lines
from geometry_v11.panels import need


@dataclass(frozen=True)
class Search:
    sign: int              # +1 right silhouette; -1 left
    hidden: int            # eye with the missing background strip
    centre: float
    height: float
    x: float
    dxdy: float
    bands: np.ndarray

    def axis(self, y):
        return self.x + self.dxdy*(y-self.centre)

    def design(self, x, y):
        a, b = np.broadcast_arrays(self.sign*(x-self.axis(y))/32., (y-self.centre)/self.height)
        return np.stack([np.ones_like(a), a, b], axis=-1)

    def grid(self, y, s):
        return np.rint(self.axis(y)).astype(int) + self.sign*s


@dataclass(frozen=True)
class Transfer:
    coefficients: np.ndarray
    gain: float
    bias: float
    noise: float
    uncertainty: float


@dataclass(frozen=True)
class Interruption:
    y: float
    x: float
    blur: float
    uncertainty: float


def _search(uv, j):
    ends = uv[:, cb.EDGES[j]]
    mid = ends.mean(1)
    displacement = mid[:, 0] - uv[:, :2, 0].mean(1)
    need(displacement[0]*displacement[1] > 0., "inconsistent_order")
    sign = int(np.sign(displacement[0]))
    hidden = 0 if sign > 0 else 1
    a, b = ends[hidden]
    height = float(a[1]-b[1])
    need(height > 48., "short_silhouette")
    centre = float(mid[hidden, 1])
    count = min(7, int(.72*height/8.)+1)
    bands = np.rint(centre+height*np.linspace(-.35, .35, count)).astype(int)
    need(np.diff(bands).min() >= 7, "overlap")
    return Search(sign, hidden, centre, height, float(mid[hidden, 0]),
                  float((a[0]-b[0])/height), bands)


def _line_x(line, y):
    need(abs(line.n[0]) > .6, "inclined_contour")
    return (line.b-line.n[1]*y)/line.n[0]


def _anchor(H, V, search, centre, offset, cam):
    """Isolated stereo transfer patch with a uniqueness test over D96.

    The direction of motion comes from the baseline. Never choose a
    disparity using the proposed object's distance or its native Q6.
    """
    y = centre + np.arange(-3, 4)[:, None]
    s = offset + np.arange(-6, 7)
    x = search.grid(y, s)
    rows, cols = H.shape
    need(y.min() >= 1 and y.max() < rows-1 and x.min() >= 1 and x.max() < cols-1,
         "outside_image")
    maximum = min(95, int(x.min()-1) if search.sign > 0 else int(cols-2-x.max()))
    need(maximum >= 10, "no_transfer_aperture")
    # Use local horizontal texture. A smooth row or one common horizontal
    # shadow cannot establish correspondence along an epipolar line.
    ref = H[y, x].astype(float)
    d = np.arange(maximum+1)[:, None, None]
    other = V[y, x-search.sign*d].astype(float)
    a = ref-ref.mean(1, keepdims=True)
    b = other-other.mean(2, keepdims=True)
    excitation = float(np.linalg.norm(a))
    need(excitation > np.sqrt(a.size) and (np.std(a, axis=1)>1.).sum() >= 4, "flat_anchor")
    corr = np.sum(a*b, axis=(1, 2))/(excitation*np.maximum(cb.EPS, np.linalg.norm(b, axis=(1, 2))))
    i = int(corr.argmax())
    need(0 < i < maximum and corr[i] > .80, "unmatched_anchor")
    rival = float(corr[abs(np.arange(len(corr))-i) >= 3].max())
    need(corr[i]-rival > .12, "repeated_anchor")
    left, hit, right = corr[i-1:i+2]
    curvature = 2.*hit-left-right
    need(curvature > .03, "flat_transfer_cost")
    shift = i + .5*(right-left)/curvature
    need(shift > cam["d_cx"], "negative_transfer")
    design = search.design(x.astype(float), y).mean(axis=(0, 1))
    return design, float(shift)


def _remap(image, x, y):
    x, y = np.broadcast_arrays(x, y)
    need(x.min() >= 1. and x.max() < image.shape[1]-2. and
         y.min() >= 1. and y.max() < image.shape[0]-2., "clipped_transfer")
    return lines.sample(image, np.stack([x, y], axis=-1))


def _strips(H, V, search, coeff, bands, offsets):
    y = np.concatenate([band+np.arange(-3,4) for band in bands])[:, None]
    x = search.grid(y, offsets)
    need(x.min() >= 1 and x.max() < H.shape[1]-2, "outside_strip")
    disp = search.design(x, y)@coeff
    v = x-search.sign*disp
    return H[y, x].astype(float), _remap(V, v, y), x, y, disp


def _photometric(source, target):
    """Affine light transfer fitted on anchors, never on the silhouette."""
    A = np.column_stack([source.ravel(), np.ones(source.size)])
    b = target.ravel()
    weight = np.ones_like(b)
    for _ in range(4):
        model, _, rank, _ = np.linalg.lstsq(A*weight[:, None], b*weight, rcond=None)
        need(rank == 2 and .4 < model[0] < 2.5, "incompatible_photometry")
        difference = np.abs(A@model-b)
        scale = max(.5, 1.4826*float(np.median(difference)))
        weight = 1./np.sqrt(np.maximum(1., difference/(1.5*scale)))
    return float(model[0]), float(model[1]), scale


def _background(H, V, search, cam, q, valid, trace):
    """Independent plane fit, spatially held-out checking, then Q6 veto."""
    votes, failures = [], {}
    for band in search.bands:
        for distance in (19, 45):
            try:
                design, delta = _anchor(H, V, search, band, distance, cam)
                votes.append((design, delta, band, distance))
            except ValueError as exc:
                failures[str(exc)] = 1 + failures.get(str(exc), 0)
    trace.update(anchors=len(votes), anchor_failures=failures)
    need(len(votes) >= 7, "insufficient_background_texture")
    A, b, groups, distance = map(np.asarray, zip(*votes))
    def estimate(use):
        c, _, rank, _ = np.linalg.lstsq(A[use], b[use], rcond=None)
        need(rank == 3, "no_background_plane")
        return c
    mask = np.ones(len(b), bool)
    c = estimate(mask)
    for _ in range(3):
        gap = abs(b-A@c)
        mask = gap < max(.42, 2.5*float(np.median(gap)))
        c = estimate(mask)
    gap = abs(b-A@c)
    mask &= gap < .50
    active = np.unique(groups[mask])
    trace.update(valid_anchors=int(mask.sum()), anchor_bands=len(active),
                 anchor_med_px=optical._number(np.median(gap)))
    need(mask.mean() >= .8 and len(active) >= 4 and np.ptp(active) >= .48*search.height
         and min(np.sum(mask & (distance == d)) for d in (19, 45)) >= 3,
         "background_not_single")
    c = estimate(mask)
    # Check extrapolation at the actual search strip, not just training
    # residuals forty pixels away from a possibly slanted background.
    near = search.design(search.axis(active), active)
    jack = max(float(np.max(abs(near@(estimate(mask & (groups!=g))-c)))) for g in active)
    validation = []
    for g in active:
        try:
            row, d = _anchor(H, V, search, g, 32, cam)
        except ValueError:
            continue
        validation.append(float(abs(row@c - d)))
    trace.update(extrapolate_px=optical._number(jack), tested_patches=len(validation),
                 check_med_px=optical._number(np.median(validation)) if validation else None)
    need(len(validation) >= 3 and np.median(validation) < .3 and max(validation) < .60
         and jack < .35 and abs(c[1]) < 4., "transfer_unstable")
    need((near@c > cam["d_cx"]).all(), "background_behind_camera")
    h, v, _, _, _ = _strips(H, V, search, c, active, np.r_[15:25, 41:50])
    gain, bias, noise = _photometric(v, h)
    h, v, x, y, expected = _strips(H, V, search, c, active, np.arange(26, 39))
    err = abs(h-gain*v-bias)
    contrast = float(np.median(np.std(h, axis=1)))
    noise = max(noise, 1.4826*float(np.median(err)))
    trace.update(exterior_snr=optical._number(contrast/noise))
    need(contrast > 3.*noise and np.percentile(err, 90) < 4.*noise, "poor_exterior_transfer")
    # Native Q6 is measured only in left coordinates. Do not use the
    # missing edge's depth or pretend to have a right disparity image.
    left = x if search.hidden == 0 else np.rint(x+expected).astype(int)
    ok = valid[y, left]
    trace["exterior_q_votes"] = int(ok.sum())
    if ok.sum() >= 16:
        off = abs(q[y, left][ok].astype(float)/64.-expected[ok])
        need(np.median(off) < .75 and (off < 1.).mean() > .60, "exterior_q_conflict")
    sigma = max(jack, float(np.median(validation)), float(np.median(gap[mask])))
    return Transfer(c, gain, bias, noise, sigma), active



def _boundary(H, V, search, motion, band, trace):
    """Test the loss of exterior correspondence on real integer ray rows.

    Oriented coordinate s points outward. Blur of a locally linear
    background contributes sigma * dB/ds * phi to the transition. Ignoring
    that term can turn a bright texture maximum into a spurious boundary.
    The opposite eye's foreground edge is NOT an input to this fit.
    """
    a, v, x, y, d = _strips(H, V, search, motion.coefficients, [band], np.arange(-12, 13))
    s = search.sign*(x-search.axis(y))
    b = motion.gain*v + motion.bias
    gradient = np.gradient(b, axis=1)
    fg = np.median(a[:, :5], axis=1, keepdims=True)
    interior_noise = 1.4826*float(np.median(abs(a[:, :5]-fg)))
    # Only the five central pixels either side of the possible change
    # contribute to the fit. Independent inner/outer checks follow.
    fit = slice(5, -5)
    sigma = max(.6, motion.noise, interior_noise)
    tau = np.arange(-5., 5.01, .125)
    scales = np.asarray([.7, 1., 1.4, 1.8])
    z = ((tau[:, None, None, None]-s[None, None, :, fit])
         / scales[None, :, None, None])
    normal = np.exp(-.5*z*z)/np.sqrt(2.*np.pi)
    alpha = np.interp(z, _GRID, _CDF)
    pred = b[:, fit] + alpha*(fg-b[:, fit]) + normal*scales[None, :, None, None]*gradient[:, fit]
    residuals = pred-a[:, fit]
    def loss(delta):
        u = abs(delta)/sigma
        return np.sum(np.where(u < 2., u**2, 4.*(u-1.)), axis=(-2, -1))
    cost = loss(residuals)
    best = cost.min(1)
    k = int(best.argmin())
    j = int(cost[k].argmin())
    stop, blur = float(tau[k]), float(scales[j])
    base = float(best[k])
    null = min(float(loss(a[:, fit]-fg)), float(loss(a[:, fit]-b[:, fit])))
    residual_noise = max(1., base/(a[:, fit].size-2.))
    gain = (null-base)/residual_noise
    support = tau[best-base <= 9.*residual_noise]
    rival = (float(best[abs(tau-stop) >= 1.5].min())-base)/residual_noise
    trace.update(profile_gain=optical._number(gain), competing_gap=optical._number(rival),
                 support_px=optical._number(np.ptp(support)))
    need(abs(stop) <= 3.5 and gain > 24. and rival > 12. and np.ptp(support) <= 1.50,
         "ambiguous_visibility")
    # For a real occlusion the hidden eye becomes UNLIKE the background
    # immediately inside, and LIKE it immediately outside. Empty or dark
    # rows cannot vote. Both checks are local to the alleged first loss.
    relative = s-stop
    inner = (relative >= -4.) & (relative <= -1.)
    outer = (relative >= 1.) & (relative <= 4.)
    def energy(image, region):
        return float(np.sqrt(np.mean(np.square(image[region]))))
    outside_err = energy(a-b, outer)
    outside_power = energy(b-fg, outer)
    inside_err = energy(a-fg, inner)
    inside_power = energy(a-b, inner)
    # Distinct horizontal variation is required in the revealing eye,
    # not just a brighter layer in a single photometric step.
    active = abs(relative) <= 2.
    texture = np.nanmax(np.where(active, b, np.nan), axis=1) - np.nanmin(np.where(active, b, np.nan), axis=1)
    trace.update(texture_rows=int((texture > 3.*sigma).sum()),
                 inside_ratio=optical._number(inside_power/max(inside_err, sigma)),
                 outside_ratio=optical._number(outside_power/max(outside_err, sigma)))
    need((texture > 3.*sigma).sum() >= 4 and inside_power > 2.5*max(inside_err, sigma)
         and outside_power > 2.5*max(outside_err, sigma), "no_local_background_signal")
    # Badly aligned registration often gives a superb step fit on just one
    # side of the interval. Challenge the winning transfer with two wrong
    # local registrations on the clear exterior.
    strip = (relative >= 1.5) & (relative <= 8.)
    wrong = [motion.gain*_remap(V, x-search.sign*(d+delta), y)+motion.bias
             for delta in (-2., 2.)]
    true_error = energy(a-b, strip)
    alternate = min(energy(a-p, strip) for p in wrong)
    need(alternate > 1.5*max(sigma, true_error), "nonunique_local_transfer")
    # A pause in the texture can leave a whole unobservable interval
    # beside an apparently precise, but remote, first distinctive pixel.
    local = (abs(relative) <= 1.25)
    information = float(np.linalg.norm((b-fg)[local])/max(sigma, true_error))
    need(information > 6., "gap_at_contour")
    uncertainty = np.hypot(max(.25, np.ptp(support)/4.), motion.uncertainty)
    need(uncertainty < .58, "uncertain_break")
    return Interruption(float(band), float(search.axis(band)+search.sign*stop), blur, float(uncertainty))


_GRID = np.linspace(-8., 8., 4097)
_CDF = .5*(1.+np.array([erf(t/np.sqrt(2.)) for t in _GRID]))


def _vertical(search, events, trace):
    need(len(events) >= 4 and len(events) >= .60*len(search.bands), "inadequate_visibility_bands")
    y = np.asarray([e.y for e in events])
    x = np.asarray([e.x for e in events])
    err = np.asarray([e.uncertainty for e in events])
    t = (y-search.centre)/search.height
    need(t.min() < -.20 and t.max() > .20 and np.ptp(t) >= .48, "one_sided_aperture")
    A = np.stack([np.ones_like(t), t], axis=1)
    def fit(mask):
        return np.linalg.lstsq(A[mask]/err[mask, None], x[mask]/err[mask], rcond=None)[0]
    theta = fit(np.ones(len(events), bool))
    cross = [abs(A[i]@fit(np.arange(len(events)) != i)-x[i]) for i in range(len(events))]
    residual = float(np.sqrt(np.mean((x-A@theta)**2)))
    trace.update(rms_px=residual, held_max_px=float(max(cross)), supporting_bands=len(events))
    need(residual < .50 and max(cross) < 1., "bent_occlusion")
    n = np.array([1., -theta[1]/search.height])
    n /= np.linalg.norm(n)
    center = np.array([theta[0], search.centre])
    spread = max(cb.RIM_PX, float(np.hypot(residual, np.median(err))))
    need(spread < .58, "uncertain_contour")
    return optical.Line(n, float(n@center), spread, center, float(np.ptp(y)/n[0]))


def _observed(image, segment):
    n, b, sigma = cb._line(image, segment, "direct")
    p = segment + (b-segment@n)[:, None]*n
    return optical.Line(n, b, sigma, p.mean(0), float(np.linalg.norm(p[1]-p[0])))


def _inspect(ev, cam, raw, uv, k, j, info):
    search = _search(uv, j)
    index = search.hidden
    info["hidden"] = "LR"[index]
    frag = raw[4*(k-1):4*k]
    keys = (cb.CAMERAS[index], cb.CAMERAS[1-index])
    H, V = tuple(np.mean([f[key] for f in frag], axis=0, dtype="f") for key in keys)
    q = ev.med[k]
    ok = ev.pairs[k] & (ev.pool[k] >= 3) & (abs(q.astype("i")-frag[-1]["disp_q"]) <= 16)
    motion, active = _background(H, V, search, cam, q, ok, info)
    evidence, events = [], []
    for band in active:
        t = {}
        try:
            event = _boundary(H, V, search, motion, band, t)
            events.append(event)
            t["status"] = "break"
        except measure.NUMERIC as exc:
            t["status"] = str(exc)
        evidence.append(t)
    info.update(evidence=evidence, supporting_bands=len(events))
    hidden = _vertical(search, events, info)
    # Post-fit validation only. Never choose the location or the disparity
    # of the break from the opposite silhouette or an object-size prior.
    direct = _observed(V, uv[1-index, cb.EDGES[j]])
    heights = np.array([e.y for e in events])
    hidden_x = _line_x(hidden, heights)
    revealing_x = _line_x(direct, heights)
    raw_shift = search.sign*(hidden_x-revealing_x)
    background = search.design(hidden_x, heights)@motion.coefficients
    gap = raw_shift-background
    min_width = max(4.5, 3.*max(e.blur for e in events)+1.)
    info["exposed_strip_min_px"] = optical._number(gap.min())
    need((raw_shift > cam["d_cx"]).all() and (raw_shift < 96.).all() and gap.min() > min_width,
         "insufficient_revealed_strip")
    # Re-measure all accepted bands separately over frames 1-2 vs 3-4.
    # Do not pretend an exposure average provides four independent votes.
    splits = []
    for part in (frag[:2], frag[2:]):
        A, B = tuple(np.mean([f[key] for f in part], axis=0, dtype="f") for key in keys)
        offsets = []
        for event in events:
            try:
                other = _boundary(A, B, search, motion, int(event.y), {})
            except measure.NUMERIC:
                continue
            offsets.append(other.x-event.x)
        need(len(offsets) >= max(3, .75*len(events)), "unstable_short_window")
        splits.append(max(abs(np.array(offsets))))
    info["temporal_max_px"] = float(max(splits))
    need(max(splits) <= .50, "moving_boundary")
    try:
        previous = _observed(H, uv[index, cb.EDGES[j]])
    except ValueError:
        return index, hidden
    difference = float(np.max(abs(_line_x(previous, heights)-hidden_x)))
    info["direct_gap_px"] = difference
    need(difference < 1.25, "contradicts_visible_contour")
    return index, None


def supplement(ev, cam, raw, uv0, k, trace):
    """Coordinate-free audit plus optional missing vertical constraints.

    Returned dictionary indexes are (eye, vertical edge 1 or 2) in the
    *canonical* order used by optical_hinge_study. Never overwrite an
    existing line. Do not use one temporal window to repair the other.
    """
    need(len(raw) == 8 and k in (1, 2) and not trace, "window_contract")
    uv = optical._canonical(uv0)
    out = {}
    for j in (1, 2):
        info = trace[str(j)] = {}
        try:
            i, line = _inspect(ev, cam, raw, uv, k, j, info)
            if line is not None:
                out[i, j] = line
                info["status"] = "occlusion_candidate"
            else:
                info["status"] = "independent_agreement"
        except measure.NUMERIC as exc:
            info["status"] = str(exc)
    trace["added"] = sorted("LR"[i]+str(j) for i, j in out)
    return out


def analyze(ev, cam, raw, uv0, k):
    """One half-burst of scalar-only diagnostics. No live device access."""
    trace = {}
    supplement(ev, cam, raw, uv0, k, trace)
    return trace
