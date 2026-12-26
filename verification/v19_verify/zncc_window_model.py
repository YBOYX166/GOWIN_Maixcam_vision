"""Offline finite-window diagnostic, without a range, box or camera prior.

study() receives only rectified uint8 images, original Q6/flags and calibration.
A measured chart and/or an unrefined box define where to look, never a target
disparity or replacement dimension. No images, frame ids or locations leave it.
The physical question is whether Q6 responds to texture on one side of a
sloped patch. Predict Q6 from *left* luma and a plane fitted in a disjoint
space/time fold. The right image only authenticates the measured observation.

The three integer correlations and peak divider follow zncc11_refine_v6.
An optical rendering from sampled luma is an approximation. It is not a
simulation of the lenses, SGM, the camera ISP, sensor noise or vertical drift.
All fits here are diagnostic only, even when every held-out check agrees.
"""
from dataclasses import dataclass
import math

import numpy as np


SIZE = (480, 640)
RADIUS = 10  # Left modeling halo. The actual left hardware radius is five.
NX, NY = 2*RADIUS+1, 11
FLOOR, MIN_PEAK, MIN_CURVE = -566484, -81460, 1891
LOG_ROM = np.array([round(65536*math.log2(1.+j/256.)) for j in range(257)], "i8")
DY = np.arange(-5, 6)[:, None]
DX = np.arange(-5, 6)
TAPS = np.arange(-7, 8)
BITS = np.array([1, 2, 4])
METHODS = ("center", "gradient", "window")
MIN_CELLS = 6  # Three coefficients and at least three redundant spatial observations.


def _require(ok, reason):
    if not ok:
        raise ValueError(reason)


def _log(x):
    """u31 input. Nonpositive terms will be replaced by the RTL score floor."""
    x = np.maximum(x, 1).astype("i8")
    e = np.frexp(x)[1].astype("i8")-1
    a = ((x << 16) >> e) & 65535
    i, f = a >> 8, a & 255
    return (e << 16) + LOG_ROM[i] + (((LOG_ROM[i+1]-LOG_ROM[i])*f+128) >> 8)


def _scores(l, r):
    """Rows of [score(k-m), ..., score(k+m)]. The right index goes backwards."""
    l = l.astype("i8")
    r = r.astype("i8")
    def total(a):
        return a.sum((1, 2))
    sl = total(l)
    vl = 121*total(l*l) - sl*sl
    ll = _log(vl)
    score = []
    for j in range(r.shape[2]-11, -1, -1):
        patch = r[:, :, j:j+11]
        sr = total(patch)
        vr = 121*total(patch*patch)-sr*sr
        cov = 121*total(l*patch)-sl*sr
        t = 2*_log(cov)-ll-_log(vr)
        score.append(np.where((vl > 0) & (vr > 0) & (cov > 0), np.maximum(t, FLOOR), FLOOR))
    return np.column_stack(score)


def _peak(scores, k):
    """Return Q6 integer and validity, including the signed tie convention."""
    tm, t0, tp = scores.T
    den = 2*t0-tm-tp
    good = ((k >= 1) & (k < 96) & (t0 >= MIN_PEAK) & (t0 >= tm) & (t0 >= tp)
            & (den > MIN_CURVE))
    # floor(0.5 + 32*(tp-tm)/den), including negative values.
    delta = (64*(tp-tm)+den)//(2*np.maximum(1, den))
    return np.where(good, 64*k+delta, -1), good


def sensor_q6(left, right, k):
    """Pure scalar witness on the native left 11x11 and right 11x13 windows."""
    _require(left.shape == (11, 11) and right.shape == (11, 13)
             and left.dtype == right.dtype == np.uint8 and type(k) is int and 1 <= k < 96,
             "bad_native_windows")
    q, ok = _peak(_scores(left[None], right[None]), np.array([k]))
    return int(q[0]) if ok[0] else None


def _texture(core, dx):
    """Eliminate unknown offset and gain, as in the ZNCC normalization."""
    def dot(a, b):
        return (a*b).sum((1, 2))
    v = core-core.mean((1, 2), keepdims=True)
    power = dot(v, v)
    scale = dot(v, dx)/np.maximum(power, 1.e-12)
    px = dx-dx.mean((1, 2), keepdims=True)-v*scale[:, None, None]
    energy = dot(px, px)
    # Quantization variances for an intensity and a central difference.
    ok = (power > 121./12.) & (energy > 121./24.)
    weight = px*dx/np.maximum(energy[:, None, None], 1.e-12)
    mx = (weight*DX).sum((1, 2))
    my = (weight*DY).sum((1, 2))
    # A negative-leverage fit can put its effective point outside the patch.
    ok &= (abs(mx) <= 5.) & (abs(my) <= 5.)
    return np.column_stack([mx, my]), ok


def _center(a):
    j = a.shape[-1]//2
    return a[..., j-5:j+6]


def _gradient(left):
    """First-order response from left texture alone, before seeing a residual.

    For local d = d0 + a*x + b*y and a trial constant shift s, the horizontal
    resampling error at (x,y) is (d-s)/(1-a). If P removes gain and offset,
    the least-squares shift is d0 + (P gx)'[gx*(a*x+b*y)] / ||P gx||².
    """
    a = left.astype(float)
    c = _center(a)
    dx = .5*(a[:, :, RADIUS-4:RADIUS+7]-a[:, :, RADIUS-6:RADIUS+5])
    mu, good = _texture(c, dx)
    # A periodic patch may pass the three-point peak check under a wrong
    # disparity. Reject a local repeated copy down to quantization precision.
    for step in range(2, RADIUS-5+1):
        for shift in (-step, step):
            diff = a[:, :, RADIUS-5+shift:RADIUS+6+shift]-c
            good &= np.var(diff, axis=(1, 2)) > 1./6.
    return mu, good


def _interpolate(left, x):
    """Horizontal Catmull-Rom at integer rows, no off-aperture extrapolation."""
    good = (abs(x).max((1, 2)) <= RADIUS-1.)
    safe = np.where(good[:, None, None], x, 0.) + RADIUS
    j = np.minimum(np.floor(safe).astype(int), NX-3)
    t = safe-j
    p, q, r, s = [np.take_along_axis(left, j+u, axis=2).astype(float) for u in (-1, 0, 1, 2)]
    k = 2*q + t*((r-p)+t*(2*p-5*q+4*r-s+t*(3*(q-r)+s-p)))
    return np.clip(np.rint(.5*k), 0., 255.).astype("u1"), good


def _render(left, d, du, dv, predicted):
    """Predict the integer basin independently of the measured Q6.

    Invert uR = uL - (d + du*x + dv*y). Five trial scores allow one change
    of integer basin without borrowing the measured code. Only the selected
    central triple enters the hardware-equivalent subpixel expression.
    """
    n = len(d)
    if du >= 1.:
        return np.zeros(n), np.zeros(n, bool)
    k = np.floor(np.clip(predicted, -1., 97.)+.5).astype(int)
    x = (TAPS+(d-k)[:, None, None]+dv*DY)/(1.-du)
    right, inside = _interpolate(left, x)
    scores = _scores(_center(left), right)
    mid = scores[:, 1:4].argmax(1)+1
    pick = np.arange(n)
    triplet = scores[pick[:, None], mid[:, None]+np.arange(-1, 2)]
    code, valid = _peak(triplet, k+mid-2)
    # The middle score must also beat the outer guards. Nonadjacent equal
    # maxima are ambiguous, even if the central three appear well formed.
    rival = ((scores >= triplet[:, 1:2]) & (abs(np.arange(5)-mid[:, None]) > 1)).any(1)
    return code/64., valid & inside & ~rival


def _effects(left, mu, d, du, dv):
    grad = mu[:, 0]*du + mu[:, 1]*dv
    flat, planar, good = np.empty(len(d)), np.empty(len(d)), np.zeros(len(d), bool)
    for begin in range(0, len(d), 96):
        s = slice(begin, begin+96)
        flat[s], ok = _render(left[s], d[s], 0., 0., d[s])
        planar[s], ok2 = _render(left[s], d[s], du, dv, d[s]+grad[s])
        good[s] = ok & ok2
    # Contrast with a frontoparallel control on exactly the same texture
    # and subpixel phase. A pure image-phase error is not evidence of slant.
    return grad, planar-flat, flat-d, good


def response(left, d, du, dv):
    """Synthetic or local diagnostic on one left 11x21 patch, no right target."""
    _require(left.shape == (NY, NX) and left.dtype == np.uint8
             and np.isfinite([d, du, dv]).all() and 0. < d < 96., "bad_window_query")
    mu, usable = _gradient(left[None])
    if not usable[0]:
        return dict(status="unresolved_texture")
    grad, bias, phase, ok = _effects(left[None], mu, np.array([d]), du, dv)
    if not ok[0]:
        return dict(status="unresolved_peak_or_aperture")
    return dict(status="ok", gradient_px=float(grad[0]), window_px=float(bias[0]),
                flat_phase_px=float(phase[0]), modeled_q6=int(round(64*(d+phase[0]+bias[0]))))


def _hull(uv):
    """Small convex hull, counterclockwise in numerical image coordinates."""
    p = sorted(set(map(tuple, uv)))
    def chain(rows):
        out = []
        for point in rows:
            while len(out) >= 2:
                a, b = out[-2:]
                if (b[0]-a[0])*(point[1]-a[1]) > (b[1]-a[1])*(point[0]-a[0]):
                    break
                out.pop()
            out.append(point)
        return out[:-1]
    return np.asarray(chain(p)+chain(p[::-1]))


@dataclass(frozen=True)
class _Region:
    name: str
    cam: dict
    hulls: tuple
    up: object = None

    def safe(self, x, y, eye):
        """Pixel cells, not just their centers, must lie wholly on one face."""
        rx, ry = (6.5 if eye else RADIUS+.5), 5.5
        ok = (x >= rx-.5) & (x <= SIZE[1]-.5-rx) & (y >= 5) & (y < SIZE[0]-5)
        if self.up is not None:
            # Both eyes must see real ground below their own horizon.
            cam = self.cam
            a, b, c = self.up
            h = ((x-cam["cx"]+eye*cam["d_cx"])*a/cam["fx"]+(y-cam["cy"])*b/cam["fy"]+c)
            ok &= h+abs(a/cam["fx"])*rx+abs(b/cam["fy"])*ry < 0.
            if not self.hulls:
                return ok
        hull = self.hulls[eye]
        if len(hull) < 3:
            return np.zeros_like(ok)
        clear = np.zeros_like(ok)
        for (u, v), (dx, dy) in zip(hull, np.roll(hull, -1, axis=0)-hull):
            margin = abs(dy)*rx+abs(dx)*ry
            signed = dx*(y-v)-dy*(x-u)
            if self.up is None:
                ok &= signed >= margin
            else:
                # A separating edge suffices. A tangency is not clear ground.
                clear |= signed < -margin
        return ok if self.up is None else ok & clear


def _regions(cam, chart, corners):
    faces = {}
    hulls = ()
    B = cam["baseline_mm"]
    if corners is not None:
        p = np.asarray(corners, float)
        _require(p.shape == (8, 3) and np.isfinite(p).all() and p[:, 2].min() > 0., "invalid_box")
        vectors = p[BITS]-p[0]
        sizes = np.linalg.norm(vectors, axis=1)
        _require(sizes.min() > 0., "empty_box")
        axes = vectors/sizes[:, None]
        reconstructed = p[0]+((np.arange(8)[:, None] & BITS) != 0)@vectors
        _require(np.max(abs(reconstructed-p)) < .02 and np.max(abs(axes@axes.T-np.eye(3))) < 1.e-4,
                 "nonrectangular_box")
        eyes = np.array([[0., 0., 0.], [B, 0., 0.]])
        uv = ((p[None, :, :2]-eyes[:, None, :2])/p[None, :, 2:]*[cam["fx"], cam["fy"]]
              +np.array([[cam["cx"], cam["cy"]], [cam["cx"]-cam["d_cx"], cam["cy"]]])[:, None])
        hulls = tuple(_hull(points) for points in uv)
        side = (eyes-p[0])@axes.T
        for j, bit in enumerate(BITS):
            if np.all(side[:, j] > sizes[j]):
                base = bit
            elif j != 0 and np.all(side[:, j] < 0.):
                base = 0
            else:
                continue
            a, b = BITS[BITS != bit]
            polys = tuple(_hull(points[base+np.array([0, a, a+b, b])]) for points in uv)
            faces[f"axis{j}"] = _Region(f"axis{j}", cam, polys)
    if chart is not None:
        up = np.asarray(chart.n, float)
        h = float(chart.h)
        _require(up.shape == (3,) and np.isfinite(up).all() and np.isclose(np.linalg.norm(up), 1.)
                 and up[1] < 0. and math.isfinite(h) and min(h, h+B*up[0]) > 0., "invalid_ground")
        faces["floor"] = _Region("floor", cam, hulls, up)
    return faces


def _lattice(region):
    # Pick the phase maximizing *geometric* coverage, before inspecting pixels
    # or Q6. Left apertures never overlap. Right collisions are checked later.
    y, x = np.ogrid[:SIZE[0], :SIZE[1]]
    v, u = np.nonzero(region.safe(x, y, 0))
    if not len(u):
        return u, v
    phase = v % NY*NX + u % NX
    keep = phase == np.bincount(phase).argmax()
    return u[keep], v[keep]


def _disjoint(row, low, high):
    """Discard both members of any overlapping right-window pair."""
    good = np.ones(len(row), bool)
    for y in np.unique(row):
        group = np.flatnonzero(row == y)
        intersect = low[group, None] <= high[group]
        good[group] = (intersect & intersect.T).sum(1) == 1
    return good


@dataclass(frozen=True)
class _Cells:
    x: np.ndarray
    y: np.ndarray
    image: np.ndarray  # [spatial cell, half, 11, 21], never returned
    mu: np.ndarray     # [spatial cell, half, 2]
    q: np.ndarray      # [spatial cell, half, exposure] unchanged Q6
    valid: np.ndarray


def _collect(frames, region):
    x, y = _lattice(region)
    n = len(x)
    codes, usable = np.zeros((n, 8), "u2"), np.zeros((n, 8), bool)
    low, high = np.full(n, SIZE[1]), np.full(n, -1)
    image = np.zeros((n, 2, NY, NX), "u2")
    rejected = dict(no_strong_q6=0, right_aperture=0, not_reproduced=0, weak_right=0)
    for t, frame in enumerate(frames):
        left = frame["left"][y[:, None, None]+DY, x[:, None, None]+np.arange(-RADIUS, RADIUS+1)]
        image[:, t//4] += left
        codes[:, t] = frame["disp_q"][y, x]
        q = codes[:, t].astype(int)
        qualified = (frame["conf"][y, x] & 0xd2) == 0xc2
        rejected["no_strong_q6"] += int((~qualified).sum())
        # A high-confidence refinement must have a feasible integer seed.
        # Contradictory words cannot disappear into the aperture exclusions.
        strong = qualified & (q >= 32) & (q <= 95*64+32)
        rejected["not_reproduced"] += int((qualified & ~strong).sum())
        # Q6 cannot reveal the pre-refinement integer for an exact half-code.
        # Require coverage of BOTH possible right footprints in that case.
        k = (q+32)//64
        other = k-((q % 64) == 32)
        k = np.minimum(k, 95)
        other = np.maximum(other, 1)
        legal = strong & region.safe(x-k, y, 1) & region.safe(x-other, y, 1)
        rejected["right_aperture"] += int((strong & ~legal).sum())
        hit, real = np.zeros(n, bool), np.zeros(n, bool)
        for candidate, eligible in ((k, legal), (other, legal & (k != other))):
            ids = np.flatnonzero(eligible)
            for start in range(0, len(ids), 128):
                j = ids[start:start+128]
                centre = x[j]-candidate[j]
                right = frame["right"][y[j, None, None]+DY, centre[:, None, None]+np.arange(-6, 7)]
                observed, ok = _peak(_scores(_center(left[j]), right), candidate[j])
                ok &= observed == q[j]
                real[j] |= ok
                r = right.astype(float)
                _, textured = _texture(_center(r), .5*(r[:, :, 2:]-r[:, :, :-2]))
                hit[j] |= ok & textured
        rejected["not_reproduced"] += int((legal & ~real).sum())
        rejected["weak_right"] += int((real & ~hit).sum())
        usable[:, t] = hit
        low[hit] = np.minimum(low[hit], x[hit]-k[hit]-6)
        high[hit] = np.maximum(high[hit], x[hit]-other[hit]+6)
    h = np.rint(image*.25).astype("u1")
    mu, ok = _gradient(h.reshape(-1, NY, NX))
    mu, ok = mu.reshape(n, 2, 2), ok.reshape(n, 2)
    valid = usable.reshape(n, 2, 4)
    repeated = (valid.sum(2) >= 2).all(1)
    rejected["missing_half_cells"] = int((~repeated).sum())
    rejected["degenerate_cells"] = int((repeated & ~ok.all(1)).sum())
    ids = np.flatnonzero(repeated & ok.all(1))
    keep = _disjoint(y[ids], low[ids], high[ids])
    rejected["overlap_cells"] = int((~keep).sum())
    ids = ids[keep]
    return (_Cells(x[ids], y[ids], h[ids], mu[ids], codes.reshape(n, 2, 4)[ids], valid[ids]),
            n, rejected)


class _Unresolved(ValueError):
    pass


@dataclass(frozen=True)
class _Rows:
    cell: np.ndarray
    design: np.ndarray
    image: np.ndarray
    mu: np.ndarray
    q: np.ndarray
    valid: np.ndarray

    @property
    def gradient_design(self):
        result = self.design.copy()
        result[:, 1:] += self.mu
        return result


def _rows(cells, cam, half=None, parity=None):
    if half is None:
        i, j = np.indices((len(cells.x), 2)).reshape(2, -1)
    else:
        i = np.flatnonzero((cells.x//NX+cells.y//NY) % 2 == parity)
        j = np.full(len(i), half, int)
    design = np.column_stack([np.ones(len(i)), cells.x[i]-cam["cx"], cells.y[i]-cam["cy"]])
    return _Rows(i, design, cells.image[i, j], cells.mu[i, j], cells.q[i, j], cells.valid[i, j])


def _span(rows, use):
    # A 3-parameter plane requires actual area. A single stripe, even with
    # hundreds of readings, does not resolve the second slope.
    _, first = np.unique(rows.cell[use], return_index=True)
    if len(first) < MIN_CELLS:
        raise _Unresolved("few_spatial_cells")
    centers = rows.design[use, 1:][first]
    rms = np.linalg.svd(centers-centers.mean(0), compute_uv=False)[-1]/np.sqrt(len(first))
    if rms < 5.:
        raise _Unresolved("stripe_not_plane")
    return len(first)


def _fit(rows, design, bias, use):
    """Robust affine fit. Each spatial aperture gets one total vote.

    Keep all actual codes in the objective. The positive order-statistic bias
    of consistently taking the upper middle observation is not needed here.
    """
    cells = _span(rows, use)
    ids = rows.cell[use]
    x = design[use].copy()
    origin = x[:, 1:].mean(0)
    x[:, 1:] -= origin
    signal = rows.q[use]/64.
    valid = rows.valid[use]
    fixed = bias[use]
    mass = valid/valid.sum(1, keepdims=True)/np.bincount(ids)[ids, None]
    p = np.zeros(3)
    for turn in range(10):
        residual = signal-(x@p+fixed)[:, None]
        if turn:
            e = residual[valid]
            sigma = max(1./64., 1.4826*float(np.median(abs(e-np.median(e)))))
            weights = mass/(1.+(residual/(2.385*sigma))**2)
        else:
            weights = mass
        gram = (x.T*weights.sum(1))@x
        if not np.isfinite(gram).all() or np.linalg.cond(gram) > 1.e10:
            raise _Unresolved("unresolved_normal")
        delta = np.linalg.solve(gram, x.T@(weights*residual).sum(1))
        p += delta
        if np.max(abs(x@delta)) < 1.e-7:
            break
    p[0] -= origin@p[1:]
    if not np.isfinite(p).all() or p[1] >= 1.:
        raise _Unresolved("invalid_plane")
    return p, cells


def _models(rows):
    use = np.ones(len(rows.cell), bool)
    zero = np.zeros(len(rows.cell))
    result = {}
    errors = {}
    try:
        result["center"] = _fit(rows, rows.design, zero, use)
        result["gradient"] = _fit(rows, rows.gradient_design, zero, use)
        # A single frozen linearization: exact rendered bias at the
        # training-only gradient fit, first-order slope derivatives. Do not
        # iterate on the discrete quantizer or feed measured Q6 into _render.
        p = result["gradient"][0]
        slope, window, _, ok = _effects(rows.image, rows.mu, rows.design@p, *p[1:])
        result["window"] = _fit(rows, rows.gradient_design, window-slope, ok)
    except _Unresolved as exc:
        errors[METHODS[len(result)]] = str(exc)
    return result, errors


def _plane(p, cells, cam):
    # d_raw(u,v) = d_center_px + du*(u-cx) + dv*(v-cy).
    # The normal points towards the camera, with normal dot X + h_mm = 0.
    a = np.array([cam["fx"]*p[1], cam["fy"]*p[2], p[0]-cam["d_cx"]])
    h = float(np.linalg.norm(a))
    if not math.isfinite(h) or h < 1.e-9:
        return None
    return dict(normal=(-a/h).tolist(), h_mm=float(cam["fx"]*cam["baseline_mm"]/h),
                d_center_px=float(p[0]), du=float(p[1]), dv=float(p[2]), cells=cells)


def _loss(rows, pred, use):
    err = rows.q[use]/64.-pred[use, None]
    valid = rows.valid[use]
    mae = (valid*abs(err)).sum(1)/valid.sum(1)
    return dict(mae_px=float(mae.mean()), medae_px=float(np.median(mae)),
                p90_px=float(np.percentile(mae, 90)),
                bias_px=float(np.mean((valid*err).sum(1)/valid.sum(1))))


def _signs(rows, base, effect, phase, use):
    # The sign partition is predicted solely from training geometry and the
    # held-out *left* texture, with no access to the sign of measured errors.
    positive = use & (effect >= 1./64.)
    negative = use & (effect <= -1./64.)
    counts = dict(positive=int(positive.sum()), negative=int(negative.sum()))
    if min(counts.values()) < 3:
        return counts
    residual = ((rows.q/64.-base[:, None])*rows.valid).sum(1)/rows.valid.sum(1)
    def span(x):
        return float(np.median(x[positive])-np.median(x[negative]))
    return dict(counts, predicted_px=span(effect), observed_px=span(residual),
                adjusted_px=span(residual-phase))


def _validate(cells, cam, t, parity):
    train = _rows(cells, cam, t, parity)
    test = _rows(cells, cam, 1-t, 1-parity)
    rec = dict(train_half=t, train_parity=parity, test_half=1-t, test_parity=1-parity,
               train_rows=len(train.cell), test_rows=len(test.cell), common=0)
    fits, errors = _models(train)
    # The predetermined gradient comparison has no dependency on whether
    # the sampled-luma renderer works. Give its *own* full denominator.
    if "gradient" in fits:
        all_test = np.ones(len(test.cell), bool)
        try:
            _span(test, all_test)
        except _Unresolved as exc:
            rec["gradient_pair"] = dict(status="test_censored", reason=str(exc))
        else:
            p = fits["center"][0]
            d = test.design@p
            g = test.mu@p[1:]
            rec["gradient_pair"] = dict(
                status="available", common=len(test.cell),
                center=_loss(test, d, all_test), gradient=_loss(test, d+g, all_test),
                reverse=_loss(test, d-g, all_test),
                refit=_loss(test, test.gradient_design@fits["gradient"][0], all_test))
    if errors:
        return dict(rec, status="training_censored", reasons=errors)
    center = fits["center"][0]
    base = test.design@center
    grad, step, phase, valid = _effects(test.image, test.mu, base, *center[1:])
    # Fixed-geometry test: do we predict the residual of the existing point
    # model? Opposite sign and phase-only are prespecified negative controls.
    forward = dict(center=base, gradient=base+grad, window=base+step, reverse=base-step,
                   phase=base+phase, phase_window=base+phase+step)
    # Separate question: if we fit an actual metric plane with the proposed
    # measurement model, does the plane generalize to the other cells?
    p = fits["window"][0]
    d = test.design@p
    _, updated, _, good = _effects(test.image, test.mu, d, *p[1:])
    use = valid & good
    rec.update(common=int(use.sum()), training_window_cells=fits["window"][1])
    try:
        _span(test, use)
    except _Unresolved as exc:
        return dict(rec, status="test_censored", reason=str(exc))
    fitted = dict(center=base, gradient=test.gradient_design@fits["gradient"][0], window=d+updated)
    measure = lambda cases: {name: _loss(test, pred, use) for name, pred in cases.items()}
    pre = measure(forward)
    post = measure(fitted)
    sign = _signs(test, base, step, phase, use)
    if not use.all() or fits["window"][1] != len(train.cell):
        status = "partial_support"
    elif "adjusted_px" not in sign:
        status = "one_sided_or_subcode"
    elif (sign["observed_px"] > 0. and sign["adjusted_px"] > 0.
          and pre["window"]["mae_px"] < min(pre["center"]["mae_px"], pre["reverse"]["mae_px"])
          and pre["phase_window"]["mae_px"] < pre["phase"]["mae_px"]
          and post["window"]["mae_px"] < post["center"]["mae_px"]):
        status = "consistent"
    else:
        status = "not_supported"
    return dict(rec, status=status, forward=pre, refit=post, sign=sign)


def _diagnose(frames, region):
    cells, sites, rejected = _collect(frames, region)
    rec = dict(name=region.name, sites=sites, rows=len(cells.x), rejections=rejected,
               exposures=int(cells.valid.sum()), fits=dict.fromkeys(METHODS), validation=[])
    if rejected["not_reproduced"]:
        return dict(rec, status="sensor_mismatch")
    rows = _rows(cells, region.cam)
    fit, errors = _models(rows)
    for method, (p, count) in fit.items():
        rec["fits"][method] = _plane(p, count, region.cam)
    if "gradient" in fit:
        rec["validation"] = [_validate(cells, region.cam, t, parity)
                             for t in (0, 1) for parity in (0, 1)]
    if errors:
        return dict(rec, status="insufficient_support", reasons=errors)
    outcomes = {a["status"] for a in rec["validation"]}
    if any(v is None for v in rec["fits"].values()):
        status = "invalid_plane"
    elif fit["window"][1] != len(cells.x):
        status = "partial_support"
    elif outcomes == {"consistent"}:
        status = "consistent"
    elif "not_supported" in outcomes:
        status = "not_supported"
    elif "training_censored" in outcomes or "test_censored" in outcomes:
        status = "insufficient_validation"
    elif "partial_support" in outcomes:
        status = "partial_support"
    else:
        status = "one_sided_or_subcode"
    return dict(rec, status=status)


def study(frames, cam, *, chart=None, corners=None):
    """Diagnose an already stationary, physically calibrated 8-exposure burst.

    frames: 8 read-only 480x640 arrays in the unaltered seven-byte DTYPE.
    cam: measure.camera calibration. chart: optional observed n, h; corners:
    optional binary-order 8x3 in left camera mm. Supply both to exclude the
    whole cuboid in both eye masks when diagnosing adjacent ground. Without
    corners this is a horizon-only ground search, useful for an empty scene.
    Face proposals and static admission are the caller's responsibility.

    One row is one spatially distinct cell supported in both time halves;
    each half must have at least two actual eligible, reproduced Q6 readings.
    The eligibility mask is shared, fitted coefficients are not. Four paired
    challenge folds share data; never report them as independent scenes.
    """
    _require(chart is not None or corners is not None, "geometry_required")
    model = {k: float(cam[k]) for k in ("fx", "fy", "cx", "cy", "baseline_mm", "d_cx")}
    _require(np.isfinite(list(model.values())).all() and min(model["fx"], model["fy"],
             model["baseline_mm"]) > 0., "invalid_camera")
    dtype = np.dtype([("raw_left", "u1"), ("raw_right", "u1"), ("left", "u1"),
                      ("right", "u1"), ("disp_q", "<u2"), ("conf", "u1")])
    _require(len(frames) == 8 and all(type(f) is np.ndarray and f.shape == SIZE and f.dtype == dtype
             and not f.flags.writeable for f in frames), "eight_immutable_native_frames")
    # Repeated content can be genuine. The very same underlying pixels
    # cannot prove support in two exposures. Caller verifies sequence ids.
    _require(not any(np.shares_memory(frames[i], frames[j]) for i in range(8)
                     for j in range(i)), "aliased_exposures")
    regions = _regions(model, chart, corners)
    return dict(schema="zncc-window-1", diagnostic_only=True, excludes_hull=corners is not None,
                planes={name: _diagnose(frames, region) for name, region in regions.items()})
