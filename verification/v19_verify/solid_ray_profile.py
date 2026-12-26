"""Physical support-line search for solid_ray_study.

For a donor plane X.a = p, the ray r sees X = p*r/(r.a). The trial boundary
X.b = s appears at the image line (p*b-s*a).r = 0. This makes it possible to
enumerate separated optical peaks *without* restricting the search to the
same local gradient as the original outline. Donor interiors, the actual
sensor rays and both independent exposure sets stay fixed across all peaks.
"""
from dataclasses import dataclass
import numpy as np

from geometry_v11.joint import lines
from geometry_v11.panels import need

import solid_ray_geometry as geo


@dataclass(frozen=True)
class Peak:
    s: float
    energy: float
    spread: float
    support: float


def _view(axes, cut, i, k, end, s, t, cam):
    """Project a segment on a fixed donor. Its pixel normal points outward."""
    j = 3-i-k
    p = cut[:, i][int(cut[1, i] < 0.)]
    world = (p*axes[i]+s[:, None, None]*axes[k]+
             (cut[0, j]+np.ptp(cut[:, j])*t)[None, :, None]*axes[j])
    uv = lines.projection(world, cam)
    along = uv[:, :, -1]-uv[:, :, 0]
    length = np.linalg.norm(along, axis=-1)
    normal = along[..., [1, 0]]*[-1., 1.]/np.maximum(1.e-8, length[..., None])
    centre = np.array([[cam["cx"], cam["cy"]], [cam["cx"]-cam["d_cx"], cam["cy"]]])
    speed = (axes[k, :2]*[cam["fx"], cam["fy"]]-
             (uv-centre[:, None, None])*axes[k, 2])/world[None, ..., 2:]
    v = np.sum(speed*normal[:, :, None], axis=-1)
    normal *= (np.sign(v.mean(-1))*(2*end-1))[..., None]
    return uv, normal, length, v


def _photometry(eyes, uv, normal):
    """An unknown sign per edge, with identical polarity across observers.
    A single print spike may propose a support. It cannot certify one.
    """
    d = normal[:, :, None, :]*1.25
    ok = np.all((uv > 3.) & (uv < [636., 476.]), axis=(0, 3))
    value = []
    for img, q, e in zip(eyes, uv, d):
        value.append(lines.sample(img, q+e)-lines.sample(img, q-e))
    left, right = value
    strength = np.minimum(abs(left), abs(right))*ok
    good = (strength >= 4.) & (left*right > 0.)
    amount = np.sqrt(np.minimum(strength/100., 1.))
    return np.maximum.reduce([np.mean(amount*good*(left*sign > 0.), axis=1)
                               for sign in (1., -1.)])


def _profile(shots, axes, cut, donors, k, end, cam):
    """Compute physically corresponding step energies over a broad interval.
    Exposure halves also interleave spatial blocks on each segment.
    """
    view = []
    p = cut[end, k]
    size = np.ptp(cut[:, k])
    for i in donors:
        if i == k:
            continue
        _, _, span, grad = _view(axes, cut, i, k, end, np.array([p]),
                                np.array([.12, .5, .88]), cam)
        response = np.median(abs(grad))
        if span.min() >= 10. and response*size > 4.:
            view.append((i, response, float(span.min())))
    need(view, "edge_on_support")
    speed = max(m[1] for m in view)
    radius = min(.62*size, max(.32*size, 18./speed), 60./speed)
    need(radius*speed > 2., "unresolved_support_span")
    steps = int(np.clip(np.ceil(radius*speed/.4), 8, 150))
    grid = np.linspace(p-radius, p+radius, 2*steps+1)
    scores = np.zeros((2, len(grid)))
    total = 0.
    for i, response, length in view:
        weight = min(1., length/60.)*np.sqrt(response/speed)
        count = int(np.clip(length/12., 4, 11))
        for half, shot in enumerate(shots):
            x = np.arange(count)[:, None]+(half+np.array([.18, .5, .82]))*.5
            t = .12+.76*x.ravel()/count
            uv, normal, span, grad = _view(axes, cut, i, k, end, grid, t, cam)
            scores[half] += weight*_photometry(shot.eye, uv, normal)*(span.min(0) > 8.)
        total += weight
    return grid, speed, scores/total


def _peaks(grid, speed, scores):
    """Two separately located maxima. No reward for proximity to the seed."""
    mean = scores.mean(0)
    pair = np.minimum(*scores)
    valid = (mean[1:-1] >= mean[:-2]) & (mean[1:-1] > mean[2:])
    ids = np.flatnonzero(valid & (pair[1:-1] >= .105))+1
    out = []
    for j in ids[np.argsort(-mean[ids])]:
        if any(abs(p.s-grid[j])*speed < 2.4 for p in out):
            continue
        nearby = abs(grid-grid[j])*speed <= 1.4
        if nearby[0] or nearby[-1]:
            continue
        # A flat top is allowed only if both halves have a bracketed peak.
        local = scores[:, nearby]
        if np.min(np.maximum(local[:, 0], local[:, -1])-local.max(1)) >= -.003:
            continue
        q = np.maximum(0., local-local.min(1)[:, None])**1.5
        if min(q.sum(1)) <= 1.e-8:
            continue
        x = (q@grid[nearby])/q.sum(1)
        spread = np.ptp(x)*speed
        if spread > .85 or max(abs(x-grid[j]))*speed > .8:
            continue
        out.append(Peak(float(x.mean()), float(mean[j]), float(spread), float(pair[j])))
    need(out, "no_paired_transition")
    # A strong printed ridge can be vetoed later. Do not drop alternatives
    # relative to that ridge until all peaks have faced the same evidence.
    return out


@dataclass(frozen=True)
class Strip:
    coordinate: np.ndarray
    rate: np.ndarray
    rate_r: np.ndarray
    span: np.ndarray
    near: np.ndarray
    free: np.ndarray
    measured: np.ndarray
    agreement: np.ndarray
    contrary: np.ndarray
    cam: dict
    axes: np.ndarray
    i: int
    k: int
    plane: float

    def distance(self, s, end):
        # Distance in each eye is for the same point on the donor. A point
        # unresolved in either eye cannot certify that it crosses the edge.
        a, b = self.axes[[self.i, self.k]]
        f = np.array([self.cam["fx"], self.cam["fy"]])
        base = self.cam["baseline_mm"]
        left = self.plane*b-s*a
        right = (self.plane-base*a[0])*b-(s-base*b[0])*a
        gain = np.minimum(self.rate/max(1.e-9, np.linalg.norm(left[:2]/f)),
                          self.rate_r/max(1.e-9, np.linalg.norm(right[:2]/f)))
        return (self.coordinate-s)*(2*end-1)*gain


def _strip(lookup, axes, cuts, donors, k, i, cam):
    shot = lookup.shot
    j = 3-k-i
    p = cuts[donors[i], i]
    fb = cam["fx"]*cam["baseline_mm"]
    rate = shot.ray@axes[i]
    d = fb/p*rate
    depth = fb/np.maximum(d, .001)
    along = ((shot.ray@axes[j])*depth-cuts[0, j])/np.ptp(cuts[:, j])
    coord = (shot.ray@axes[k])*depth
    size = np.ptp(cuts[:, k])
    use = ((d > 0.) & (d+cam["d_cx"] < 96.) & (shot.xy[:, 0]-d-cam["d_cx"] >= 4.) &
           (along > .10) & (along < .90) &
           (coord > cuts[0, k]-.8*size) & (coord < cuts[1, k]+.8*size))
    ids = np.flatnonzero(use)
    delta = shot.obs[ids]-d[ids]
    valid = shot.ok[ids]
    yes, no = lookup.query(ids, i, axes, p, cam)
    other = p-cam["baseline_mm"]*axes[i, 0]
    return Strip(coord[ids], abs(rate[ids]), abs(other/depth[ids]),
                 np.minimum(5, ((along[ids]-.1)*7.5).astype(int)),
                 valid & (abs(delta) <= .25), valid & (delta < -.52), valid,
                 yes, no & (delta < -.52), cam, axes, i, k, p)


def _extent(mark, seen, span):
    """Count coherent sectors, never raw pixel mass."""
    counts = np.bincount(span[mark], minlength=6)
    total = np.bincount(span[seen], minlength=6)
    positive = (counts >= 2) & (counts > .42*total)
    return int(positive.sum()), int(counts.sum())


def _cost(strip, s, end, mode):
    """Negative evidence is signed. A nearer occluder cannot prove empty
    space behind it, and no disparity at all is not evidence of free space.
    """
    x = strip.distance(s, end)
    core = (x < -5.5) & (x > -22.)
    outside = (x > 5.5) & (x < 22.)
    continuation = np.bincount(strip.span[core & strip.near], minlength=6) >= 1
    omitted = outside & strip.near & continuation[strip.span]
    free, _ = _extent(core & strip.free, core & strip.measured, strip.span)
    missed, _ = _extent(omitted, outside & strip.measured, strip.span)
    veto = max(free, missed)
    cost = (free+missed)/6.
    if mode:
        # Distinct same-plane texture that crossed a proposed terminus is
        # additional evidence against a printed edge. Bad brightness alone
        # has no vote unless a farther *measured* correspondence explains it.
        into = (x < -4.) & (x > -18.)
        beyond = (x > 4.) & (x < 18.)
        good = strip.agreement
        shared = np.bincount(strip.span[into & good], minlength=6) > 0
        texture = good | strip.contrary
        lost, _ = _extent(beyond & good & shared[strip.span], beyond & texture, strip.span)
        wrong, _ = _extent(into & strip.contrary, into & texture, strip.span)
        veto = max(veto, lost, wrong)
        cost += (lost+wrong)/6.
    return veto, cost


def profile(shots, axes, cuts, donors, k, end, cam, strips):
    grid, speed, scores = _profile(shots, axes, cuts, donors, k, end, cam)
    peaks = _peaks(grid, speed, scores)
    return peaks, speed, strips


def bands(lookups, axes, cuts, donors, k, cam):
    return [[_strip(table, axes, cuts, donors, k, i, cam) for i in donors if i != k]
            for table in lookups]


def finite_edges(shots, axes, cuts, donors, paths, cam):
    """Recheck every inferred support on the finite, *resolved* segments.
    The proposed length of a donor may have shortened. Samples now outside
    it, e.g. an extension into a shadow or neighbouring print, have no say.
    """
    for k, end in paths:
        p = np.array([cuts[end, k]])
        t = np.linspace(.11, .89, 25)
        present = False
        for i in donors:
            if i == k:
                continue
            uv, normal, span, grad = _view(axes, cuts, i, k, end, p, t, cam)
            if span.min() < 10. or np.median(abs(grad))*np.ptp(cuts[:, k]) <= 4.:
                continue
            # The original nomination cannot replace evidence in a missing
            # exposure half, nor can a small logo at a single corner.
            if all(sum(_photometry(shot.eye, uv[:, :, band], normal)[0] >= .11
                       for band in np.array_split(np.arange(len(t)), 3)) >= 2
                   for shot in shots):
                present = True
                break
        need(present, "unsupported_finite_edge")


def choose(path, end, mode, trace):
    peaks, speed, strips = path
    scored = []
    disputed = 0
    for peak in peaks:
        tests = [[_cost(b, peak.s, end, mode) for b in batch] for batch in strips]
        excluded = max(x[0] for batch in tests for x in batch) >= 3
        if excluded:
            disputed += 1
            continue
        penalty = np.mean([max(x[1] for x in batch) for batch in tests])
        scored.append((float(peak.energy-penalty), peak))
    trace.update(peaks=len(peaks), contradicted=disputed)
    need(scored, "all_boundaries_contradicted")
    scored.sort(key=lambda row: -row[0])
    best, winner = scored[0]
    trace.update(score=best, spread_px=winner.spread, support=winner.support)
    need(best > .08, "weak_boundary")
    for score, alternative in scored[1:]:
        if abs(alternative.s-winner.s)*speed > 2.:
            trace["gap"] = float(best-score)
            need(best-score > max(.035, .18*best), "multiple_boundaries")
            break
    return winner.s, speed
