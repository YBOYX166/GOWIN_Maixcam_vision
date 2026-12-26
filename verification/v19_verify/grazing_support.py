"""Research-only support-plane estimator for shallow views, VGA D96 Q6.

dense(evidence, slot, cam) and fit(evidence, cam, motion) have the same
positional interface as geometry_v11.optics.support. Only fit challenges a
candidate against both disjoint four-exposure windows. Optional trace receives
scalar diagnostics, including the failing stage. No I/O, inference of box
dimensions, production hooks, reference scene or fitted replacement depths.
"""
from dataclasses import dataclass
import numpy as np

from geometry_v11 import field_support, panels
from geometry_v11.optics import native
from geometry_v11.panels import need


HEIGHT, WIDTH = 480, 640
TILE = 12
COLS = (WIDTH+TILE-1)//TILE
CELLS = COLS*((HEIGHT+TILE-1)//TILE)


@dataclass(frozen=True)
class Samples:
    x: np.ndarray
    y: np.ndarray
    d: np.ndarray
    rays: np.ndarray
    band: np.ndarray
    cell: np.ndarray

    def select(self, mask):
        return Samples(*(a[mask] for a in (self.x, self.y, self.d, self.rays,
                                            self.band, self.cell)))


def _valid(d, x, cam):
    # A plane may intersect only the bottom of the image. Above its horizon
    # neither a wall nor a foreground occluder can supply a ground vote.
    fb = cam["fx"]*cam["baseline_mm"]
    code = d+cam["d_cx"]
    return field_support.measurable(d, fb) & (code > 0.) & (code < 96.) & (x-code >= 3.)


def _cells(evidence, slot, cam, log):
    """One deterministic native vote per tile. Denser, capped votes for IRLS."""
    med, last = evidence.med[slot], evidence.items[slot]
    q, c = last["disp_q"], last["conf"]
    votes = evidence.pool[slot]
    need(q.shape == med.shape == c.shape == (HEIGHT, WIDTH) and
         q.dtype == med.dtype == np.uint16 and c.dtype == np.uint8, "wrong_layout")
    # The temporal median and a terminal, strongly confirmed Q6 sample
    # must correspond. Retain the original per-slot vote and motion masks.
    valid = (evidence.pairs[slot] & (votes >= 3) & (med > 0) & (med < 6144)
             & (q > 0) & (q < 6144) & ((c & 210) == 194)
             & (abs(q.astype("i4")-med) <= 16))
    y, x = np.nonzero(valid)
    d = med[y, x]/64.-cam["d_cx"]
    keep = _valid(d, x, cam) & _valid(q[y, x]/64.-cam["d_cx"], x, cam)
    x, y, d = x[keep], y[keep], d[keep]
    # At the same rectified right pixel a markedly closer trusted ray is
    # positive occlusion evidence, even when the blocked texture repeats.
    raw = q[y,x].astype("i4")
    ix = y*WIDTH+x-(raw+32)//64
    nearest = np.zeros(HEIGHT*WIDTH, "i4")
    np.maximum.at(nearest, ix, raw)
    visible = nearest[ix]-raw <= 16
    log["occluded_samples"] = int((~visible).sum())
    x, y, d = x[visible], y[visible], d[visible]
    log["trusted_samples"] = len(x)
    need(len(x) >= 120, "too_few_floor_returns")

    def select(step):
        count = (WIDTH+step-1)//step
        key = (y//step)*count+x//step
        radius = (2*(x%step)+1-step)**2+(2*(y%step)+1-step)**2
        value = (votes[y,x].astype("i8")*512-radius)*(len(x)+1)+np.arange(1, len(x)+1)
        best = np.zeros(count*((HEIGHT+step-1)//step), "i8")
        np.maximum.at(best, key, value)
        index = (best[best>0] % (len(x)+1))-1
        u, v, z = x[index], y[index], d[index]
        A = panels.rays(np.column_stack([u, v]), cam)
        return Samples(u, v, z, A, np.clip(.013*z, .12, .5), v//TILE*COLS+u//TILE)

    seeds = select(TILE)
    log["trusted_cells"] = len(seeds.x)
    need(len(seeds.x) >= 75, "sparse_confirmed_floor")
    return seeds, select(TILE//4)


def _orientation(p, fb):
    # Pitch (the sign of p_z in particular) is not specified. A downward
    # support must be Y-dominant, not a front wall with a few sloped rays.
    mag = np.linalg.norm(p, axis=-1)
    return ((p[...,1] > .70*mag) & (abs(p[...,0]) < .45*mag)
            & (mag > fb/4500.) & (mag < fb/60.))


def _seed(s, fb, slot):
    """Broad triangles and long lower-field baselines, deterministic per slot."""
    n = len(s.x)
    if n < 3:
        return None
    rng = np.random.default_rng(490817+slot)
    k = min(4096, 12*n)
    ids = rng.integers(n, size=(3*k, 3))
    lower = np.flatnonzero(s.y > .55*HEIGHT)
    if len(lower) >= 3:
        ids[k:2*k, 0] = rng.choice(lower, k)
        ids[2*k:] = rng.choice(lower, (k, 3))
    rays = s.rays[ids]
    spread = abs(np.linalg.det(rays)) > .01
    if not np.any(spread):
        return None
    planes = np.linalg.solve(rays[spread], s.d[ids[spread], None])[:, :, 0]
    planes = planes[_orientation(planes, fb)]
    A = np.ascontiguousarray(s.rays.T, dtype="f")
    z, band = s.d.astype("f"), s.band.astype("f")
    best = winner = None
    for i in range(0, len(planes), 128):
        group = planes[i:i+128]
        r = (group.astype("f")@A-z)/band
        weights = np.maximum(0., 1.-r*r)
        score = weights.sum(1)
        index = score.argmax()
        if best is None or score[index] > best:
            best, winner = score[index], group[index]
    return winner


def _solve(A, d, weights):
    gram = A.T@(A*weights[:, None])
    need(np.linalg.cond(gram) < 1.e5, "floor_ill_conditioned")
    return np.linalg.solve(gram, A.T@(weights*d))


def _refine(s, p):
    # Equalize tile mass. An arbitrarily dense logo or reflection cannot
    # dominate the fit. Every residual is evaluated on measured disparity.
    for _ in range(8):
        ratio = (s.rays@p-s.d)/(2.*s.band)
        weight = np.maximum(0., 1.-ratio*ratio)**2
        den = np.bincount(s.cell, weights=weight, minlength=CELLS)
        weight /= np.maximum(1., den[s.cell])
        q = _solve(s.rays, s.d, weight)
        if np.linalg.norm(q-p) < 1.e-5:
            return q
        p = q
    return p


def _span(s, log):
    x, y = s.x, s.y
    bins = np.histogram(x, 6, (0, WIDTH))[0]
    log.update(lower=int((y > .55*HEIGHT).sum()), horizontal=int((bins >= 4).sum()),
               x_span=int(np.ptp(x)), y_span=int(np.ptp(y)))
    need(log["lower"] >= 30 and log["horizontal"] >= 4 and
         np.ptp(x) > .42*WIDTH and np.ptp(y) > .19*HEIGHT, "partial_floor")
    # A diagonal streak can pass separate x and y extents. Demand transverse
    # spread and independent held-out support across the measured footprint.
    xy = np.column_stack([x/WIDTH, y/HEIGHT])
    minor = np.linalg.svd(xy-xy.mean(0), compute_uv=False)[-1]/np.sqrt(len(x))
    log["minor_spread"] = float(minor)
    need(minor > .04, "thin_floor")
    sector = (x > np.median(x)).astype(int)+2*(y > np.median(y))
    errors = []
    for i in range(4):
        group = sector == i
        if group.sum() < 5:
            continue
        p = _solve(s.rays[~group], s.d[~group], np.ones((~group).sum()))
        errors.append(float(np.median(abs(s.rays[group]@p-s.d[group]))))
    log.update(sectors=len(errors), holdout_px=errors)
    need(len(errors) >= 3 and max(errors) < .25, "inconsistent_regions")


def _appearance(s, p, item, cam, log):
    """Check support against the unmodified rectified images in each window.

    Only intensity is interpolated. The centre offset is the actual terminal
    FPGA code. Local offsets follow the fitted slope, without disparity search.
    """
    y, x = s.y[:, None], s.x[:, None]
    dy, dx = np.mgrid[-2:3,-3:4].reshape(2, -1)
    u, v = x+dx, y+dy
    disp = item["disp_q"][y, x]/64.
    rx = u-disp-dx*(p[0]/cam["fx"])-dy*(p[1]/cam["fy"])
    ok = ((u >= 0) & (u < WIDTH) & (v >= 0) & (v < HEIGHT)
          & (rx >= 0.) & (rx < WIDTH-1)).all(1)
    u, v, rx = u[ok], v[ok], rx[ok]
    i = np.floor(rx).astype(int)
    left = item["left"][v, u].astype(float)
    right = item["right"][v, i]*(1.-(rx-i))+item["right"][v, i+1]*(rx-i)
    def relief(values):
        # A horizontal stripe or a uniform ramp has no finite horizontal
        # localization despite high ordinary patch correlation.
        rows = values.reshape(len(values), 5, 7)
        flat = (rows-rows.mean(2, keepdims=True)).reshape(len(values), 35)
        return flat-np.sum(flat*dx, axis=1, keepdims=True)*dx/(dx@dx)

    l, r = relief(left), relief(right)
    a, b = np.mean(l*l, axis=1), np.mean(r*r, axis=1)
    textured = np.minimum(a,b) >= 4.
    corr = np.mean(l*r, axis=1)/np.sqrt(np.maximum(a*b, 1.))
    agrees = textured & (corr > .55)
    count = int(agrees.sum())
    log.update(textured=int(textured.sum()), paired=count)
    need(count >= max(16, .25*len(s.x)) and count >= .60*textured.sum(),
         "unverified_floor_texture")
    seen = s.select(np.flatnonzero(ok)[agrees])
    need(np.ptp(seen.x) > .32*WIDTH and np.ptp(seen.y) > .13*HEIGHT and
         (np.histogram(seen.x,6,(0,WIDTH))[0] >= 2).sum() >= 3, "isolated_floor_texture")
    return seen.cell


def _challenge(s, p, fb, slot, cam, log):
    remaining = s.select(abs(s.rays@p-s.d) > s.band)
    log["secondary_cells"] = 0
    if len(remaining.x) < 25:
        return
    other = _seed(remaining, fb, 7+slot)
    if other is None:
        return
    # Competing surfaces need not win the main tile vote. A smaller but
    # coherent lower strip is sufficient to veto this interpretation.
    chosen = remaining.select((abs(remaining.rays@other-remaining.d) < remaining.band)
                              & _valid(remaining.rays@other, remaining.x, cam))
    log["secondary_cells"] = len(chosen.x)
    if len(chosen.x) >= 25:
        wide = np.ptp(chosen.x) > .18*WIDTH and np.ptp(chosen.y) > .12*HEIGHT
        low = (chosen.y > .55*HEIGHT).sum() >= 12
        need(not (wide and (low or np.ptp(chosen.x) > .42*WIDTH)), "ambiguous_support")


def _dense(ev, slot, cam, log):
    need(slot in (0, 1, 2) and all(np.isfinite(cam[k]) for k in
         ("fx","fy","cx","cy","baseline_mm","d_cx")) and
         min(cam["fx"], cam["fy"], cam["baseline_mm"]) > 0., "invalid_calibration")
    fb = cam["fx"]*cam["baseline_mm"]
    s, full = _cells(ev, slot, cam, log)
    start = _seed(s, fb, slot)
    need(start is not None, "no_ground_direction")
    p = _refine(full, start)
    need(_orientation(p, fb), "wall_or_ceiling")
    predicted = s.rays@p
    eligible = _valid(predicted, s.x, cam)
    choose = eligible & (abs(s.d-predicted) < s.band)
    log.update(eligible=int(eligible.sum()), cells=int(choose.sum()))
    need(log["cells"] >= max(50, .12*log["eligible"]), "weak_floor_consensus")
    inliers = s.select(choose)
    _span(inliers, log)
    _challenge(s, p, fb, slot, cam, log)
    paired = _appearance(inliers, p, ev.items[slot], cam, log)
    residual = inliers.rays@p-inliers.d
    norm = np.linalg.norm(p)
    sigma = max(1./64., 1.4826*float(np.median(abs(residual-np.median(residual)))))
    need(sigma < .25, "noisy_floor")
    report = dict(height_mm=float(fb/norm), normal=(-p/norm).tolist(),
                  down_deg=float(np.rad2deg(np.arcsin(p[2]/norm))), sigma_px=sigma,
                  cells=len(inliers.x), paired_cells=len(paired))
    log.update(report)
    return p, report, inliers.cell, paired


def dense(evidence, slot, cam, *, trace=None):
    """Diagnostic single-window fit. Never a substitute for fit()."""
    log = {} if trace is None else trace
    log.clear()
    try:
        p, report, _, _ = _dense(evidence, slot, cam, log)
    except ValueError as err:
        log["reason"] = str(err)
        raise
    return p, report


def fit(evidence, cam, motion, *, trace=None):
    """Three independent fits plus comparisons in measurement space."""
    log = {} if trace is None else trace
    log.clear()
    try:
        return _fit(evidence, cam, motion, log)
    except ValueError as err:
        log["reason"] = str(err)
        raise


def _fit(evidence, cam, motion, log):
    need(0. <= motion <= 1., "moved_surface")
    windows = []
    log["windows"] = []
    for slot in (0, 1, 2):
        detail = dict(slot=slot)
        log["windows"].append(detail)
        windows.append(_dense(evidence, slot, cam, detail))
    p, report, _, _ = windows[0]
    corners = np.array([[x, y] for x in (0., WIDTH-1.) for y in (HEIGHT/2., HEIGHT-1.)])
    rays = panels.rays(corners, cam)
    spread = [float(np.max(abs(rays@(windows[i][0]-windows[j][0]))))
              for i, j in ((0,1), (0,2), (1,2))]
    overlap = set.intersection(*(set(w[2]) for w in windows))
    paired = set.intersection(*(set(w[3]) for w in windows))
    log.update(common_cells=len(overlap), paired_common=len(paired),
               split_error_px=spread[:2], half_error_px=spread[2])
    need(max(spread) <= max(.50, 3.*report["sigma_px"]), "inconsistent_floor")
    need(len(overlap) >= max(25, .35*min(len(w[2]) for w in windows)) and
         len(paired) >= 8, "inconsistent_support")
    chart = native.Chart((report["normal"], report["height_mm"]), cam)
    return chart, dict(report, motion=float(motion), split_error_px=spread[:2],
                       half_error_px=spread[2], common_cells=len(overlap), paired_common=len(paired))
