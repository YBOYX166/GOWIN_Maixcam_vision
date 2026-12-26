"""Research-only optical endpoints where a contact shadow continues past a box.

A vertical gradient alone is not a corner. In local coordinates along an
observed transverse line and the projected upright, remove arbitrary row
and column brightness and their linear trends. Fit a mixed 2-D interaction:
the amplitude, phase or edge spread of the transverse profile changes at a
possible endpoint. Thus a dark-on-dark silhouette can nominate a point even
when the continuation of the shadow leaves almost the same step contrast.

A local photometric event may itself be a shadow or print. Never report it
as a length. Both eyes must independently locate it, and real exterior Q6
must contradict continuation. A phase/blur event without a distinct matte
step needs an independent upright or a paired opposite-height termination.

analyze(ev, cam, raw, uv0, k) returns a coordinate-free diagnostic for one
half-window. supplement(...) returns only additional tangential constraints
for optical_hinge_study, with explicit rejection reasons. The caller remains
responsible for both half-windows, motion, timing, spatial and metric gates.
No media, files, dimensions, station numbers, names or instruments are inputs.
"""
from dataclasses import dataclass
from math import erf
import numpy as np

import base_hinge_study as base
import corner_bundle_study as cb
import optical_hinge_study as optical
from geometry_v11 import panels, measure
from geometry_v11.joint import lines
from geometry_v11.panels import need


def _cdf(x):
    return .5*(1.+np.vectorize(erf, otypes=[float])(x/np.sqrt(2.)))


def _remove_trend(x):
    basis, _ = np.linalg.qr(np.stack([np.ones_like(x), x], axis=1))
    return np.eye(len(x))-basis@basis.T


X = np.arange(-8., 8.1)
Y = np.arange(-6., 6.1)
PX, PY = _remove_trend(X), _remove_trend(Y)
TAU = np.arange(-4.5, 4.501, .0625)
BLUR = np.array([.70, 1., 1.4, 1.8])
TF = _cdf((TAU[:, None, None]-X)/BLUR[None, :, None])@PX
TF /= np.linalg.norm(TF, axis=2, keepdims=True)
# A continuing blurred step allows three independent changes on either
# side of the corner. Linearized centre and width responses are G and yG.
G = np.exp(-.5*(Y/1.10)**2)
MODES = np.linalg.qr(PY@np.column_stack([_cdf(Y/1.10), G, Y*G]))[0]
# Smooth vignetting or a shadow ramp must be worse than a genuine change
# point, not merely worse than an untextured single colour.
RAMP = np.linalg.qr(PX@np.column_stack([X**2, X**3]))[0]
DOF = (len(X)-2)*(len(Y)-2)-5
LOG_SEARCH = 2.*np.log(TF.shape[0]*TF.shape[1])


@dataclass(frozen=True)
class Vertex:
    pixel: np.ndarray
    tangent: np.ndarray
    inward: np.ndarray
    uncertainty: float
    shape_only: bool

    def line(self):
        return optical.Line(self.tangent, float(self.tangent@self.pixel),
                            self.uncertainty, self.pixel, 1.)


def _score(residual):
    modes = MODES.T@residual
    projection = modes@TF.transpose(0, 2, 1)
    gain = np.sum(projection**2, axis=1)
    return gain, projection, float(np.sum((modes@RAMP)**2))


def _change(stack, trace):
    """Fit a PSF-smoothed change point with profiled brightness nuisance.

    All gates are in relative, noise-normalized, or pixel units. This
    is an engineering test, not a p-value for correlated sensor pixels.
    """
    need(stack.shape == (4, len(Y), len(X)) and np.isfinite(stack).all(), "patch_shape")
    data = (PY@stack)@PX
    signal = data.mean(axis=0)
    gain, coeff, ramp = _score(signal)
    curve = gain.max(axis=1)
    best = int(np.argmax(curve))
    blur = int(np.argmax(gain[best]))
    amount = float(curve[best])
    power = float(np.sum(signal**2))
    noise = max(.35**2, float(np.var(data, axis=0, ddof=1).mean()/4.),
                (power-amount)/DOF)
    trace.update(explained=optical._number(amount/max(power, cb.EPS)),
                 snr=optical._number(amount/noise), ramp_gap=optical._number((amount-ramp)/noise))
    need(amount/noise > 5.*np.log(DOF)+LOG_SEARCH and amount > .35*power, "no_interaction")
    need(amount-ramp > LOG_SEARCH*noise, "smooth_transition")
    best_t = float(TAU[best])
    need(abs(best_t) <= 3.5, "outside_window")
    # Keep the full support of competing blur modes. Do not shrink the
    # uncertainty because four time samples saw the same illumination.
    support = TAU[amount-curve <= 9.*noise]
    width = float(np.ptp(support))
    rival = float((amount-curve[abs(TAU-best_t) >= 1.5].max())/noise)
    halves = [float(TAU[np.argmax(_score(part.mean(axis=0))[0].max(axis=1))])
              for part in (data[:2], data[2:])]
    amplitude = float(coeff[best, 0, blur]**2/amount)
    trace.update(spread_px=width, other_gap=optical._number(rival),
                 temporal_px=abs(halves[0]-halves[1]),
                 matte_fraction=optical._number(amplitude), blur_px=float(BLUR[blur]))
    need(rival > LOG_SEARCH and width <= 1.5 and support.min() > TAU[0] and support.max() < TAU[-1],
         "competing_corner")
    need(abs(halves[0]-halves[1]) <= .5, "changing_corner")
    # If the signal changes only centre or width, both sides may really
    # be equally dark. Demand extra geometry even if this fit is excellent.
    shape_only = amplitude < .45
    trace["shape_only"] = bool(shape_only)
    return best_t, max(cb.RIM_PX, width/4.), shape_only


def _patch(frag, cam, eye, line, segment, up, top, info):
    projected = segment + (line.b-segment@line.n)[:, None]*line.n
    tangent = projected[1]-projected[0]
    length = np.linalg.norm(tangent)
    need(length > 12., "short_transverse")
    tangent /= length
    at = projected[1]
    centre = [cam["cx"]-eye*cam["d_cx"], cam["cy"]]
    v = up[:2]*[cam["fx"], cam["fy"]] - (at-centre)*up[2]
    need(abs(v@line.n) > .30*np.linalg.norm(v), "edge_on_vertex")
    inward = v/abs(v@line.n) * (-1. if top else 1.)
    xy = at + X[:, None]*tangent + Y[:, None, None]*inward
    key = cb.CAMERAS[eye]
    height, width = frag[0][key].shape
    need((xy > 1.).all() and (xy < [width-2, height-2]).all(), "clipped_patch")
    # Interpolate light only. Never interpolate Q6 or confidence.
    stack = np.stack([lines.sample(f[key], xy) for f in frag])
    centre_px, sigma, shape_only = _change(stack, info)
    return Vertex(at+centre_px*tangent, tangent, inward, sigma, shape_only)


def _texture(eyes, xy, observed, projected):
    """Challenge the exterior with the continuation stereo transfer.

    Locally centred five-point derivatives remove DC brightness in each
    eye. Require horizontal texture before treating coherence as evidence.
    The stereo transfer and Q6 are not statistically independent.
    """
    if len(xy) < 8:
        return None
    strip = xy[:, None] + np.arange(-2., 2.1)[:, None]*np.array([1., 0.])
    first = lines.sample(eyes[0], strip)
    second = lines.sample(eyes[1], strip-observed[:, None, None]*[1., 0.])
    same = lines.sample(eyes[1], strip-projected[:, None, None]*[1., 0.])
    a, b, c = [p-p.mean(axis=1, keepdims=True) for p in (first, second, same)]
    # A normalized test on a featureless exterior is undefined. Evaluate
    # distinguishability relative to the local repeatability of the match.
    excitation = np.linalg.norm(a, axis=1)
    informative = (excitation > 2.*np.linalg.norm(a-b, axis=1)) & (excitation > np.sqrt(5.))
    if informative.sum() < 8:
        return None
    true = np.linalg.norm(a[informative]-b[informative], axis=1)
    alternate = np.linalg.norm(a[informative]-c[informative], axis=1)
    return float(np.median((alternate-true)/excitation[informative]))


def _exterior(vertex, normal, point, cam, q, valid, eyes, trace):
    """Reject co-planar ink, near occluders and unobserved exterior.

    Probe the outer face side of the corner, 9+ pixels away from both
    boundaries. A surface just below a bottom edge could be a nearer
    support plane and is deliberately excluded. Depth is a veto only.
    """
    distances = np.arange(9., 22.)
    levels = np.arange(9., 24.)
    coords = vertex.pixel + distances[:, None]*vertex.tangent + levels[:, None, None]*vertex.inward
    xy = np.rint(coords).astype(int)
    x, y = xy.transpose(2, 0, 1)
    h, w = q.shape
    need((x >= 3).all() and (y >= 3).all() and (x < w-3).all() and (y < h-3).all(),
         "outside_not_visible")
    rays = panels.rays(xy.reshape(-1, 2), cam)
    fb = cam["fx"]*cam["baseline_mm"]
    denom = normal@point
    need(denom > cb.EPS, "rear_extension")
    predicted = (fb*(rays@normal)/denom).reshape(x.shape) + cam["d_cx"]
    # Compare the outside layer to the depth AT the edge, in addition
    # to the (potentially very steep) extension of a receding plane.
    edge_xy = vertex.pixel + levels[:, None]*vertex.inward
    border = fb*(panels.rays(edge_xy, cam)@normal)/denom + cam["d_cx"]
    observed = q[y, x].astype(float)/64.
    ok = (valid[y, x] & (observed > 0.) & (observed < 96.) & (x-observed >= 3.)
          & (x-predicted >= 3.) & (x-predicted < w-3.) & (predicted > 0.))
    extends = ok & (abs(observed-predicted) < .50)
    obstruction = ok & (observed >= border[:, None]-.40)
    far = ok & (observed < border[:, None]-.80) & (abs(observed-predicted) > .80)
    per_band = [int(a.sum()) for a in np.split(far, 3)]
    trace.update(valid_q=int(ok.sum()), continues=int(extends.sum()),
                 near=int(obstruction.sum()), far_bands=per_band)
    need(not any(b.mean() > .20 for b in np.split(extends|obstruction, 3)), "continued_or_occluded")
    need(min(per_band) >= 4 and far.sum() >= .65*ok.sum(), "unknown_exterior")
    check = _texture(eyes, xy[far], observed[far], predicted[far])
    trace["texture_advantage"] = None if check is None else optical._number(check)
    if check is not None:
        need(check > .15, "equally_textured_extension")


def _pair(vertices, cam, H, axes, edge, trace):
    """Pure stereo challenge before illumination endpoints affect a span."""
    side = (edge-3)//2
    point = H[int(edge % 2 == 0)]
    direction = axes[1+side]
    normal = axes[2-side]
    xy = np.stack([v.pixel for v in vertices])
    disparity, dy = xy[0]-xy[1]
    prediction = float(cam["fx"]*cam["baseline_mm"] * (panels.rays(xy[:1], cam)[0]@normal)
                       /(point@normal)+cam["d_cx"])
    trace.update(epipolar_px=optical._number(abs(dy)), d_error_px=optical._number(abs(disparity-prediction)))
    need(abs(dy) < 1.2 and abs(disparity-prediction) < 1.25 and disparity > cam["d_cx"],
         "unpaired_vertex")
    values = []
    for i, v in enumerate(vertices):
        m = v.line().normal(cam, i)
        need(abs(m@direction) > cb.EPS, "grazing_vertex")
        values.append(float(m@(base._origin(cam, i)-point)/(m@direction)))
    need(min(values) > 0., "negative_span")
    gap = abs(values[0]-values[1])/min(values)
    trace["eye_gap"] = optical._number(gap)
    need(gap < cb.MAX_RELATIVE, "binocular_span")
    estimate = np.mean(values)
    projection = lines.projection((point+direction*estimate)[None], cam)[:, 0]
    err = np.linalg.norm(xy-projection, axis=1)
    trace["joint_error_px"] = optical._number(err.max())
    need(err.max() < 1.5, "bad_vertex_projection")
    return float(estimate)


def _challenge(vertices, edge, span, paired, detected, info):
    """Do not promote a shadow-only event with no additional witness."""
    other = edge+1 if edge%2 else edge-1
    upright = 1 + (edge-3)//2
    has_vertical = any((eye, upright) in detected for eye in (0, 1))
    if other in paired:
        # Opposite-height ends must give the same physical extent on both
        # sides. A printed shadow can otherwise truncate a taller parcel.
        opposite = paired[other][1]
        relative = abs(span-opposite)/min(span, opposite)
        info["top_bottom_gap"] = optical._number(relative)
        need(relative < cb.MAX_RELATIVE, "taper_or_shadow")
    if any(v.shape_only for v in vertices):
        need(has_vertical or other in paired, "unwitnessed_shadow")
    for i, v in enumerate(vertices):
        if (i, upright) in detected:
            line = detected[i, upright]
            need(abs(v.pixel@line.n-line.b) < 1.25, "upright_conflict")
        if (i, edge+4) in detected:
            line = detected[i, edge+4]
            need(abs(v.pixel@line.n-line.b) < 1., "terminal_conflict")


def supplement(ev, cam, raw, uv, k, axes, H, detected, trace):
    """Return missing stop rows *only*. No mutation of the supplied fit.

    Arguments follow optical_hinge_study._window. Pass the canonical uv,
    the free fold endpoints H, and the line dictionary after _stops. Add
    the result before _spans only in a separate offline ablation. All
    earlier and later gates, including both half fits, must remain active.
    """
    need(k in (1, 2) and len(raw) == 8 and not trace, "window_contract")
    cb._geometry(uv)
    frag = raw[4*(k-1):4*k]
    eyes = tuple(np.mean([f[key] for f in frag], axis=0, dtype="f") for key in cb.CAMERAS)
    q = ev.med[k]
    valid = ev.pairs[k] & (ev.pool[k] >= 3) & (abs(q.astype("i")-frag[-1]["disp_q"]) <= 16)
    paired = {}
    for j in range(3, 7):
        info = trace[str(j)] = {}
        points = []
        for i in (0, 1):
            evidence = info["LR"[i]] = {}
            if (i, j) not in detected:
                evidence["status"] = "line_absent"
                continue
            try:
                vertex = _patch(frag, cam, i, detected[i, j], uv[i, cb.EDGES[j]],
                                axes[0], not j%2, evidence)
            except measure.NUMERIC as exc:
                evidence["status"] = str(exc)
                continue
            evidence["status"] = "local_candidate"
            points.append(vertex)
        if len(points) != 2:
            info["status"] = "missing_bilateral_candidate"
            continue
        try:
            span = _pair(points, cam, H, axes, j, info)
            _exterior(points[0], axes[2-(j-3)//2], H[int(not j%2)], cam, q, valid, eyes, info)
        except measure.NUMERIC as exc:
            info["status"] = str(exc)
            continue
        paired[j] = (points, span)
    accepted = {}
    for j, (points, span) in paired.items():
        info = trace[str(j)]
        try:
            _challenge(points, j, span, paired, detected, info)
        except measure.NUMERIC as exc:
            info["status"] = str(exc)
            continue
        accepted[j] = points
    out = {}
    for j, points in accepted.items():
        opposite = j+1 if j%2 else j-1
        if opposite in paired and opposite not in accepted:
            trace[str(j)]["status"] = "other_height_contradicted"
            continue
        trace[str(j)]["status"] = "paired_candidate"
        for i, p in enumerate(points):
            if (i, j+4) not in detected:
                out[i, j+4] = p.line()
    trace["added"] = sorted("LR"[i]+str(j-4) for i, j in out)
    return out


def analyze(ev, cam, raw, uv0, k):
    """Standalone scalar-only report. Does not emit any dimensions or qualify."""
    need(len(raw) == 8 and k in (1, 2), "window_contract")
    audit = {}
    uv = optical._canonical(uv0)
    frag = raw[4*(k-1):4*k]
    try:
        plane, _ = optical._plane_split(ev, k, frag, cam, uv, audit)
        eyes, detected = optical._observe(frag, uv, audit)
        axes, dist, _ = optical._axis(plane.coefficient, detected, cam, uv)
        H = optical._fold(axes, dist, detected, cam, audit)
        detected.update(optical._stops(eyes, detected, axes[0], uv, cam, audit))
        vertices = audit["vertices"] = {}
        supplement(ev, cam, raw, uv, k, axes, H, detected, vertices)
    except measure.NUMERIC as exc:
        audit["unresolved"] = str(exc)
    return audit
