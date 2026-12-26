"""Conditional stereo occlusion at the end of a bright contact seam.

Pure research diagnostic. Eight immutable rectified exposures and the optical
nomination from the SAME burst are inputs. No sensor, storage or label access.
No physical size, known camera height, floor height or pose is assumed. The
unobserved support plane is a conditional *prediction* from the broad
panel's fitted Q6 plane and its foot. A printed stripe or a cast shadow can
be equally sharp. Such a stripe should align under the ground transfer.
An opaque upright contour should not. No completion of an open object,
terminal XYZ, target dimension or measurement flag is returned.

The caller owns calibration, provenance, motion checks and the two-wall
nomination. The optional zones mask protects both eyes, including controls.
Use open_one(ev, frames, cam, box, zones=zones) after the usual open_anchor.
"""
from dataclasses import dataclass
from time import perf_counter

import cv2
import numpy as np

import base_hinge_study as base
import corner_bundle_study as cb
import optical_hinge_study as optical
from geometry_v11 import measure, panels
from geometry_v11.joint import lines
from geometry_v11.panels import need
from geometry_v11.v19 import flank
from udp_contest_v9 import DTYPE


@dataclass(frozen=True)
class Chart:
    up: np.ndarray        # unit, camera coordinates, points toward the top
    foot: np.ndarray      # conditional common foot of the two visible walls
    into: np.ndarray      # broad face normal, points into the object

    @property
    def offset(self):
        return float(self.up@self.foot)


@dataclass(frozen=True)
class Rows:
    y: np.ndarray
    x: np.ndarray         # native sensor sample sites, not fitted coordinates
    grey: np.ndarray      # locally normalized step at those sites
    edge: np.ndarray      # unforced area estimate, one per scan line
    usable: np.ndarray
    sign: float


def _axes(cam, chart):
    """For p = up.X, x_R = A*x_L + b(y) for every point on that plane."""
    p = chart.offset
    need(p < -cb.EPS, "not_below_camera")
    scale = cam["baseline_mm"]/p
    A = 1.-scale*chart.up[0]
    need(A > 0. and np.isfinite(A), "reversed_contact_transfer")
    return A, scale


def _warp(cam, chart, y):
    A, scale = _axes(cam, chart)
    eta = (y-cam["cy"])/cam["fy"]
    b = ((1.-A)*cam["cx"]-cam["d_cx"]
         -cam["fx"]*scale*(chart.up[1]*eta+chart.up[2]))
    return A, b


def _slope(cam, chart, v0):
    """Exact upright under the *conditional* ground transfer.

    delta(y) = x_L(y) - inverse_ground(x_R(y)) = slope*(v0-y).
    It is positive ABOVE the contact, regardless of left/right silhouette.
    A true ground mark has zero width at all rows. A vertical line at an
    unrelated distance has a different zero crossing.
    """
    A, scale = _axes(cam, chart)
    eta = (v0-cam["cy"])/cam["fy"]
    denom = chart.up[1]-eta*chart.up[2]
    need(denom < -cb.EPS, "grazing_vertical")
    return float(cam["fx"]*scale/(A*cam["fy"]*denom))


def _project(cam, chart, end, y):
    """Project an actual 3D upright on selected common rectified rows."""
    eta = (y-cam["cy"])/cam["fy"]
    denom = chart.up[1]-eta*chart.up[2]
    need(np.all(denom < -cb.EPS), "grazing_vertical")
    t = (eta*end[2]-end[1])/denom
    return lines.projection(end+t[:, None]*chart.up, cam)[..., 0]


def _profile(stack, y, rough, sign, audit):
    """Integrate a finite blurred step at actual sensor sites.

    An optically symmetric unit step has the same integral before and after
    blur away from its tails. Each eye gets its own contrast and centroid.
    There is no ground transfer, vertical constraint or stereo shift in
    this estimate. A dark background on both sides is a missing observation.
    """
    x = np.rint(rough).astype(int)[:, None]+np.arange(-8, 9)
    need(x.min() >= 1 and x.max() < 639 and y.min() >= 1 and y.max() < 479, "clipped_row")
    values = np.stack([im[y[:, None], x] for im in stack]).astype(float)
    average = values.mean(0)
    start, stop = average[:, :3], average[:, -3:]
    inner, outer = (start, stop) if sign > 0 else (stop, start)
    low, high = np.median(inner, axis=1), np.median(outer, axis=1)
    amp = high-low
    noise = np.maximum(.5, np.sqrt(np.mean(np.var(values, axis=0, ddof=1), axis=1)/len(stack)))
    scale = np.maximum(1., amp)
    clear = (amp > np.maximum(10., 6.*noise)) & (high < 253.) & (low > .25)
    steady = (np.ptp(inner, axis=1) < np.maximum(4.*noise, .16*scale)) & (
              np.ptp(outer, axis=1) < np.maximum(4.*noise, .16*scale))
    norm = (average-low[:, None])/scale[:, None]
    dark = 1.-norm if sign > 0 else norm
    x0 = x[:, 0]-.5+dark.sum(1)
    # Reject repeated ridges, hand shadows, a broad penumbra and a transition
    # touching one of the plateaux used to normalize this very measurement.
    reversal = np.maximum(0., np.diff(dark, axis=1)).sum(1)
    d = x-x0[:, None]
    smooth = np.minimum.reduce([
        np.mean((dark-.5+.5*np.tanh(.844*d/s))**2, axis=1)
        for s in (.55, .85, 1.20, 1.65)])
    single = (smooth < .009) & (reversal < .33) & (abs(x0-rough) < 4.)
    good = clear & steady & single
    audit.update(contrast_rows=int(clear.sum()), plateau_rows=int((clear & steady).sum()),
                 single_rows=int(good.sum()), median_step_dn=optical._number(np.median(amp)),
                 peak_step_dn=optical._number(np.max(amp)), noise_dn=optical._number(np.median(noise)))
    return Rows(y, x, norm, x0, good, sign)


def _scan(scope, uv, info):
    """The nomination supplies a search strip, never a measured endpoint."""
    bottom = uv[:, 4]
    y = int(round(float(bottom[:, 1].mean())))+np.arange(-22, 4)
    data = []
    for eye, name in enumerate(cb.CAMERAS):
        up = uv[eye, 5]-bottom[eye]
        need(up[1] < -12., "short_rim")
        rough = bottom[eye, 0]+(y-bottom[eye, 1])*up[0]/up[1]
        sign = np.sign(bottom[eye, 0]-uv[eye, 0, 0])
        need(sign != 0., "ambiguous_outside")
        data.append(_profile([f[name] for f in scope], y, rough, sign,
                             info.setdefault(name, {})))
    need(data[0].sign == data[1].sign, "opposite_silhouettes")
    paired = data[0].usable & data[1].usable
    info["paired_rows"] = int(paired.sum())
    info["vertical_span_px"] = int(np.ptp(y[paired])) if paired.any() else 0
    return data


def _lines(scope, uv, info):
    """No weak upper short edge or preassigned upright is fitted. The
    broad lower line fixes the candidate support plane independently of
    the short endpoint. The broad upper line challenges the upward direction.
    """
    eyes = tuple(np.mean([f[key] for f in scope], axis=0, dtype="f") for key in cb.CAMERAS)
    light = flank.lightcurve(tuple(np.rint(img).astype("u1") for img in eyes))
    found = {}
    for eye in (0, 1):
        for j in (3, 4, 5):
            seg = uv[eye, cb.EDGES[j]]
            name = "LR"[eye]+str(j)
            edge = base._edge(eyes[eye], light[eye], seg, name, info.setdefault(name, {}))
            mid = edge.end-.5*edge.length*edge.tangent
            found[eye, j] = optical.Line(edge.normal, edge.offset, edge.sigma, mid, edge.length)
    return eyes, found


def _frame(cam, uv, primary, edges, audit):
    """Predict the local contact plane from independent broad-face returns.
    The measured bend supplies only the tangential coordinate of the hinge.
    """
    axes, distance, spread = optical._axis(primary, edges, cam, uv)
    up, across, normal = axes
    audit["up_spread_deg"] = optical._number(spread)
    need(spread <= 2., "up_conflict")
    angle, sigma, free = optical._free_turn(edges, up, across, normal, cam)
    audit.update(free_turn_deg=free, turn_sigma_deg=optical._number(sigma))
    need(abs(angle) <= 3.*sigma and max(abs(v) for v in free) < 10., "nonorthogonal_turn")
    bottom, bends, offsets, along = [], [], [], []
    for eye in (0, 1):
        first, other = edges[eye, 3], edges[eye, 5]
        m = np.stack([first.n, other.n])
        need(abs(np.linalg.det(m)) > .30, "unresolved_bend")
        cut = np.linalg.solve(m, [first.b, other.b])
        bends.append(cut)
        K = base._projector(cam, eye)
        origin = base._origin(cam, eye)
        def on_face(pixel):
            r = np.linalg.solve(K, np.r_[pixel, 1.])
            need(r@normal > cb.EPS, "edge_on_broad_face")
            return origin+r*((distance-origin@normal)/(r@normal))
        bottom.append(on_face(first.mid))
        offsets.append(float(up@bottom[-1]))
        along.append(float(across@on_face(cut)))
    foot = distance*normal+np.mean(offsets)*up+np.mean(along)*across
    xy = lines.projection(foot[None], cam)[:, 0]
    residual = np.asarray(bends)-xy
    err = np.linalg.norm(residual, axis=1)
    gap = abs(residual[0]-residual[1])
    audit.update(bend_max_px=optical._number(err.max()), stereo_residual_px=optical._values(gap),
                 contact_split_px=optical._number(np.ptp(offsets)*cam["fy"]/foot[2]))
    need(foot[2] > 0. and np.mean(offsets) < 0., "bad_contact_geometry")
    need(gap[0] < 1.25 and gap[1] < 1.2 and err.max() < 1.5 and
         np.ptp(offsets)*cam["fy"]/foot[2] < 1.2, "fold_conflict")
    return Chart(up, foot, normal)


def _contact_check(eyes, cam, chart, end, edges, trace):
    """The seam must actually stop on a shared bright substrate. Both
    samples outside must be bright, not two equally black pixels. A step
    through the proposed endpoint or a shadow continuing outward vetoes it.
    """
    uv = lines.projection(np.stack([chart.foot, end]), cam)
    records = trace["release"] = []
    for eye, im in enumerate(eyes):
        a, b = uv[eye]
        length = np.linalg.norm(b-a)
        need(length > 12., "short_seam")
        t = (b-a)/length
        n = t[[1, 0]]*[-1., 1.]
        n *= np.sign(n[1])
        shift = np.linspace(3.5, min(8., length*.60), 9)
        center = b+np.r_[-shift, shift][:, None]*t
        xy = center[:, None]+np.array([-3., -2., 2., 3.])[:, None]*n
        need((xy > 1.).all() and (xy < [638., 478.]).all(), "clipped_release")
        left, right = np.split(lines.sample(im, xy), 2)
        dark, bright = np.median(left[:, :2]), np.median(left[:, 2:])
        gain = bright-dark
        released = float(np.median(right[:, :2])-dark)/max(1., gain)
        continued = float(np.median(abs(right[:, 2:].mean(1)-right[:, :2].mean(1))))/max(1., gain)
        # The broad and receding hems are supposed to touch the same bright
        # support. Establish a separate reference below the broad panel.
        # A penumbra attached to its foot invalidates the proposed plane.
        line = edges[eye, 3]
        m = line.n*np.sign(line.n[1])
        t0 = m[[1, 0]]*[1., -1.]
        points = line.mid+np.linspace(-.30, .30, 21)[:, None]*line.span*t0
        strip = points[:, None]+np.array([3., 5., 8.])[:, None]*m
        need((strip > 1.).all() and (strip < [638., 478.]).all(), "missing_floor_control")
        reference = np.median(lines.sample(im, strip))
        mismatch = float(abs(bright-reference)/max(1., gain))
        records.append(dict(inside_dn=optical._number(gain), recovered=optical._number(released),
                            continued=optical._number(continued),
                            substrate_gap=optical._number(mismatch)))
        need(mismatch < .38, "nonuniform_contact_shadow")
        need(gain > 10. and released > .55 and continued < .32, "no_bright_release")
        need((right > dark+.42*gain).mean() > .83, "continued_darkness")


def _width_observation(rows, select, cam, chart):
    y = rows[0].y[select].astype(float)
    x = np.stack([r.edge[select] for r in rows])
    A, b = _warp(cam, chart, y)
    # Both centroids were integrated independently before invoking this map.
    return y, x, x[0]-(x[1]-b)/A


def _endpoints(cam, chart, y, x):
    """Every one of the two eyes first votes for its own support abscissa.
    Use a plane through the optical centre, measured pixel and vertical
    direction. No Q6 from the short panel enters this construction.
    """
    positions = []
    for eye in (0, 1):
        rays = panels.rays(np.c_[x[eye]+eye*cam["d_cx"], y], cam)
        m = np.cross(rays, chart.up)
        slope = m@chart.into
        need(np.min(abs(slope)) > cb.EPS, "grazing_short_face")
        positions.append(m@(base._origin(cam, eye)-chart.foot)/slope)
    return np.asarray(positions)


def _wedge(rows, cam, chart, info):
    """Conditional F-test analogue with explicit wrong-geometry controls.
    Scanlines are correlated. Scores here are falsification tests only,
    not calibrated probabilities, independent pixels or confidence bounds.
    """
    keep = rows[0].usable & rows[1].usable
    need(keep.sum() >= 6, "insufficient_common_rows")
    y, xy, widths = _width_observation(rows, keep, cam, chart)
    spans = _endpoints(cam, chart, y, xy)
    lengths = np.median(spans, axis=1)
    need(lengths.min() > 0., "backward_contact")
    at = float(np.mean(lengths))
    end = chart.foot+at*chart.into
    contact = lines.projection(end[None], cam)[:, 0]
    # Never cherry-pick by agreement with predicted wedge width. Only
    # exclude near-foot rows where the two edges overlap in the optical PSF.
    use = y < contact[0, 1]-2.
    y, xy, widths, spans = y[use], xy[:, use], widths[use], spans[:, use]
    info.update(usable_above=int(len(y)), eye_gap=optical._number(np.ptp(lengths)/at))
    need(len(y) >= 6 and np.ptp(y) >= 6., "short_visibility")
    independent = []
    for group in (np.arange(len(y)) % 2 == 0, np.arange(len(y)) % 2 == 1):
        independent.append(float(np.median(spans[:, group])))
    info["band_gap"] = optical._number(np.ptp(independent)/at)
    predicted = _project(cam, chart, end, y)
    position_error = abs(predicted-xy)
    v0 = float(contact[0, 1])
    k = _slope(cam, chart, v0)
    expected = k*(v0-y)
    deviations = widths-expected
    # Estimate both parameters without a contact or right-angle constraint.
    # A floor-aligned shadow has zero slope. A foreground occluder can have
    # the correct slope but the wrong intercept.
    x = y.mean()-y
    fit = float(x@widths/(x@x))
    error = widths-widths.mean()-fit*x
    rms = max(.18, np.sqrt(np.mean(error**2)))
    sdev = rms/np.sqrt(x@x)
    drift = float(widths.mean()/fit+y.mean()-v0) if fit > cb.EPS else np.inf
    gap = float(np.median(abs(widths))-np.median(abs(deviations)))
    info.update(pred_slope=optical._number(k), free_slope=optical._number(fit),
                noise_slope=optical._number(sdev), zero_error_px=optical._number(drift),
                signed_area_px=optical._number(np.median(widths)),
                shadow_gap_px=optical._number(gap),
                residual90_px=optical._number(np.percentile(abs(deviations), 90)),
                upright90_px=optical._number(np.percentile(position_error, 90)))
    need(np.median(expected) > 1. and np.ptp(expected) > 1., "insufficient_wedge_leverage")
    need(fit > 3.*sdev and gap > .65 and (widths > 0.).mean() > .85, "ground_like_or_reversed")
    need(abs(fit-k) < 3.*sdev and abs(drift) < 1.5, "wrong_wedge_origin")
    need(np.percentile(abs(deviations), 90) < .65 and
         np.percentile(position_error, 90) < .65, "unrelated_occluder")
    need(np.ptp(lengths)/at < cb.MAX_RELATIVE and
         np.ptp(independent)/at < cb.MAX_RELATIVE, "inconsistent_endpoints")
    return end, at, contact


def _window(ev, frames, cam, uv, k, trace):
    scope = frames[(k-1)*4:k*4]
    rows = _scan(scope, uv, trace)
    planes = optical._plane_split(ev, k, scope, cam, uv, trace)
    eyes, edges = _lines(scope, uv, trace.setdefault("lines", {}))
    fits = []
    for name, plane in zip(("train", "held"), planes):
        audit = trace[name] = {}
        frame = _frame(cam, uv, plane.coefficient, edges, audit)
        end, length, pixels = _wedge(rows, cam, frame, audit)
        _contact_check(eyes, cam, frame, end, edges, audit)
        _exterior(ev, k, cam, frame, end, rows[0].sign, audit)
        fits.append((length, pixels))
    change = abs(fits[0][0]-fits[1][0])/min(v[0] for v in fits)
    trace["spatial_gap"] = optical._number(change)
    need(change < cb.MAX_RELATIVE, "spatial_conflict")
    return fits[0]


def _exterior(ev, k, cam, chart, end, sign, trace):
    """Native returns outside the illuminated line can disprove a free
    terminal, never set its length. No sample in a correlation halo votes.
    """
    y = np.rint(lines.projection(end[None], cam)[0, 0, 1]).astype(int)-np.arange(7, 23)
    x = _project(cam, chart, end, y)
    columns = np.rint(x[0, :, None]+sign*np.arange(7, 15)).astype(int)
    need(columns.min() >= 3 and columns.max() < 637, "no_exterior_control")
    d = ev.med[k, y[:, None], columns].astype(float)/64.
    ok = ev.pairs[k, y[:, None], columns] & (ev.pool[k, y[:, None], columns] >= 3)
    ok &= (d > 0.) & (d < 96.) & (columns-d >= 3.)
    border = (x[0]-x[1])[:, None]
    side = np.cross(chart.up, chart.into)
    offset = side@end
    need(abs(offset) > cb.EPS, "side_parallel_to_view")
    r = panels.rays(np.c_[columns.ravel(), np.repeat(y, columns.shape[1])], cam)
    side_d = cam["d_cx"]+cam["fx"]*cam["baseline_mm"]*(r@side).reshape(d.shape)/offset
    # The infinite short wall and the contact plane intersect along their
    # shared bottom line. Their similar extrapolated disparities there cannot
    # disprove a physical endpoint. A closer-than-border layer still vetoes.
    floor = cam["d_cx"]+cam["fx"]*cam["baseline_mm"]*(r@chart.up).reshape(d.shape)/chart.offset
    separable = abs(side_d-floor) > 1.
    conflict = ok & ((d >= border-.40) |
                     (separable & (side_d > 0.) & (abs(d-side_d) < .50)))
    trace["exterior"] = dict(valid=int(ok.sum()), distinguishable=int((ok & separable).sum()),
                             contradict=int(conflict.sum()))
    need(all(np.mean(q) <= .20 for q in np.split(conflict, 2)), "continued_or_occluded")


def _stability(ev, uv, trace):
    """The two half-bursts must agree BEFORE the full-burst stability mask.
    Otherwise a modest shift of the whole scene can preserve its wedge.
    """
    core = np.zeros((480, 640), "u1")
    cv2.fillConvexPoly(core, np.rint(uv[0, list(cb.FACES[0])]).astype("i"), 1)
    inside = cv2.erode(core, np.ones((23, 23), "u1")).astype(bool)
    y, x = np.nonzero(inside & ev.pairs[1] & ev.pairs[2])
    need(len(x) >= 32 and min(np.ptp(x), np.ptp(y)) > 0, "few_shared_broad_returns")
    delta = (ev.med[1, y, x].astype(float)-ev.med[2, y, x])/64.
    trend = np.column_stack((np.ones(len(x)), (x-x.mean())/np.ptp(x), (y-y.mean())/np.ptp(y)))
    wt = np.ones(len(x))
    for _ in range(3):
        coeff, _, rank, _ = np.linalg.lstsq(trend*wt[:, None], delta*wt, rcond=None)
        prediction = trend@coeff
        noise = abs(prediction-delta)
        wt = 1./np.hypot(1., noise/.15)
    drift = float(np.percentile(abs(prediction), 90))
    trace["raw_drift90_px"] = optical._number(drift)
    need(rank == 3 and drift <= max(.125, 2.*np.median(noise)), "temporal_surface_conflict")


def open_one(ev, frames, cam, raw, *, zones=None):
    """Supply ev and box from open_anchor on the same verified eight frames.
    Only numbers and refusal causes leave this call, even on success.
    """
    start = perf_counter()
    trace = dict(floor_observed=False, diagnostic_only=True, metric=False,
                 accuracy_verified=False, halves=[])
    try:
        need(len(frames) == 8 and all(f.dtype == DTYPE and f.shape == (480, 640)
             and not f.flags.writeable for f in frames), "read_only_burst")
        need(all(np.shares_memory(ev.items[i], frames[j])
                 for i, j in enumerate((7, 3, 7))), "unrelated_evidence")
        vertices = np.asarray(raw["corners"] if isinstance(raw, dict) else raw, float)[:6]
        need(vertices.shape == (6, 3) and np.isfinite(vertices).all() and
             np.all(vertices[:, 2] > 0.), "invalid_open_faces")
        uv = lines.projection(vertices, cam)
        if zones is not None:
            for xy in uv:
                mask = np.zeros((480, 640), "u1")
                cv2.fillConvexPoly(mask, cv2.convexHull(np.rint(xy).astype("i")), 1)
                need(not np.any(cv2.dilate(mask, np.ones((57, 57), "u1")) & zones.excluded),
                     "motion_at_object")
        uv = optical._canonical(uv)
        trace["short_bit"] = 4 if np.allclose(uv[0, 4], panels.project(vertices, cam)[4]) else 2
        results = []
        for k in (1, 2):
            audit = {}
            trace["halves"].append(audit)
            try:
                results.append(_window(ev, frames, cam, uv, k, audit))
            except measure.NUMERIC as error:
                audit["reason"] = str(error)[:72]
        if len(results) != 2:
            raise ValueError(next(a["reason"] for a in trace["halves"] if "reason" in a))
        _stability(ev, uv, trace)
        (a, left), (b, right) = results
        temporal = abs(a-b)/min(a, b)
        delta = np.linalg.norm(left-right, axis=1).max()
        trace.update(temporal_gap=optical._number(temporal), shift_px=optical._number(delta))
        need(temporal < cb.MAX_RELATIVE and delta <= .65, "temporal_conflict")
        status = "conditional_wedge"
    except measure.NUMERIC as exc:
        status = trace["reason"] = str(exc)[:72]
    trace["elapsed_ms"] = round((perf_counter()-start)*1.e3, 3)
    return {"methods": {"sole": status}, "audit": trace}
