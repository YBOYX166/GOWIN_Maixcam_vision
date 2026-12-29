"""E97 observability only. Never move a vertex, score a model or save a chip.

After directed.replay(), frames 2,3 nominate a normal gradient and a small
interior registration. Frames 4,5 challenge them at those locations. This
split is disjoint from the appearance matcher and the registration challenge,
not from the original eight-frame shape estimate. All frame indices are zero based.
"""
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import directed as d

np, cv, need, Local = d.np, d.faces.cv2, d.need, d.faces.Local
NORMAL = np.arange(-4., 4.01, .25)
CENTERS = NORMAL[2:-2]  # one-pixel finite difference
MARGIN = 12            # extension in rectified wall coordinates


class Veto(Exception):
    """Expected lack of optical information. Never swallow a replay failure."""


def check(ok, reason):
    if not ok:
        raise Veto(reason)


@dataclass(frozen=True, repr=False)
class Chart(Local):
    matrix: np.ndarray
    inward: np.ndarray
    adjacent: object

    def xy(self, u, v):
        """u goes toward the opposite edge, v follows directed endpoints."""
        m = self.matrix
        z = m[2, 0] * u + m[2, 1] * v + m[2, 2]
        need(np.all(z > 1.e-6), "wall_projection")
        return np.stack([(row[0] * u + row[1] * v + row[2]) / z for row in m[:2]], axis=-1)

    def scale(self, v):
        # Exact signed normal distance in this eye = s*u / (1 + c*u).
        m = self.matrix
        z = m[2, 1] * v + m[2, 2]
        s = (m[:2, 0] @ self.inward - m[2, 0] * (self.xy(0., v) @ self.inward)) / z
        need(np.all(s > 0.), "reversed_wall")
        return s, m[2, 0] / z


def chart(quad, adjacent=None):
    a, c, _, b = np.asarray(quad, float)
    n = (b - a)[::-1] * [-1., 1.]
    n *= np.sign(n @ (c - a)) / np.linalg.norm(n)
    matrix = cv.getPerspectiveTransform(np.float32([[0, 0], [1, 0], [1, 1], [0, 1]]),
                                        np.float32(quad))
    return Chart(matrix, n, adjacent)


def geometry(track, views):
    charts, widths, heights = {}, [], []
    for i, key in enumerate(track.visits):
        a, b = track.edge[i]
        c, e = track.opposite[i]
        bit = 7 ^ (a ^ e)
        need({a, b, c, e} == set(track.walls[i]) and bit in (1, 2, 4), "wrong_wall")
        for eye, uv in enumerate(views[key].uv):
            adjacent = uv[[a, b, b ^ bit, a ^ bit]] if track.roles[i] == "fold" else None
            g = chart(uv[[a, c, e, b]], adjacent)
            charts[i, eye] = g
            widths.append((g.xy(1., .5) - g.xy(0., .5)) @ g.inward)
            heights.append(np.linalg.norm(uv[b] - uv[a]))
    # Sampling caps only. Pixel offsets and transfer residuals use the
    # original per-eye projection, never a canonical-pixel tolerance.
    return charts, min(224, round(float(np.median(widths)))), min(160, round(float(np.median(heights))))


def middle(frames, field):
    need(len(frames) == 8 and field in ("left", "right"), "middle_split")
    return tuple(np.add(frames[i][field], frames[i+1][field], dtype=np.float32) * .5
                 for i in (2, 4))


@dataclass(frozen=True, repr=False)
class Strip(Local):
    chart: Chart
    w: int
    h: int
    profiles: np.ndarray
    atlas: np.ndarray


def remap(image, xy):
    return cv.remap(image, np.float32(xy), None, cv.INTER_LINEAR, borderMode=cv.BORDER_CONSTANT)


def sample(g, w, h, images):
    """Keep one small atlas per two-frame mean, no full exposure or crop."""
    v = np.arange(h + 1) / h
    rows = v[(v >= .2) & (v <= .8)]
    normal = g.xy(0., rows)[:, None] + NORMAL[None, :, None] * g.inward
    x = np.arange(-MARGIN, int(.84 * w) + .25, .5)
    grid = g.xy(x[None, :] / w, v[:, None])
    return Strip(g, w, h, np.stack([remap(img, normal) for img in images]),
                 np.stack([remap(img, grid) for img in images]))


def subpixel(a, i):
    l, m, r = map(float, a[i-1:i+2])
    return float(np.clip(.5 * (r-l) / max(1.e-6, 2*m-l-r), -.5, .5))


@dataclass(frozen=True, repr=False)
class Peak(Local):
    offset: float
    radius: float
    contrast: float


def locate(profiles):
    """Nominate on the first half. The second half may only veto the peak."""
    grad = profiles[:, :, 4:] - profiles[:, :, :-4]
    check(grad.shape[1] >= 16, "short_edge")
    fit, held = np.median(np.abs(grad), axis=1)
    i = int(np.argmax(fit))
    check(fit[i] >= 5. and held[i] >= 5., "weak_gradient")
    check(abs(CENTERS[i]) <= 2., "peak_outside_search")
    # Perturb the nominated cut by +/-1.5 original pixels. A broad ramp
    # or a second comparably strong print line cannot localize a boundary.
    outside = np.abs(CENTERS - CENTERS[i]) >= 1.5
    check(all(max(s[i-6], s[i+6]) <= .8 * s[i] and s[outside].max() < .9 * s[i]
              for s in (fit, held)), "ambiguous_gradient")
    check(np.mean(grad[0, :, i] * grad[1, :, i] > 0) >= .75, "unstable_polarity")

    def position(score):
        k = int(np.argmax(score))
        check(0 < k < len(score)-1, "unstable_peak")
        return float(CENTERS[k] + .25 * subpixel(score, k))

    offset = position(fit)
    errors = [abs(position(held) - offset)]
    for block in np.array_split(np.arange(grad.shape[1]), 4):
        retained = np.delete(grad[0], block, axis=0)
        errors.append(abs(position(np.median(np.abs(retained), axis=0)) - offset))
    # Descriptive resolution radius, not a probabilistic confidence interval.
    width = max(np.ptp(CENTERS[s >= .8*s.max()]) for s in (fit, held))
    radius = max(.125 + float(width)*.5, *errors)
    check(radius <= 1., "unstable_peak")
    return Peak(offset, radius, float(min(fit[i], held[i])))


def register(a, b):
    """Translation only, using training texture strictly inside the panel."""
    w, h = a.w, a.h
    need((w, h) == (b.w, b.h), "incompatible_atlas")
    rx, ry = max(3, round(.08*w)), max(3, round(.08*h))
    x0, x1 = MARGIN + max(12, round(.15*w)), MARGIN + int(.82*w)
    y0, y1 = round(.14*h), round(.86*h)
    check(x1-x0-2*rx >= 14 and y1-y0-2*ry >= 14, "small_interior")

    def interior(s):
        patch = np.ascontiguousarray(s.atlas[0, y0:y1, 2*x0:2*x1:2])
        # Blur only this interior ROI so no candidate edge enters the search.
        band = patch - cv.GaussianBlur(patch, (0, 0), 3.)
        check(band.std() >= 3., "flat_interior")
        return band

    def match(x, y):
        scores = cv.matchTemplate(y, x[ry:-ry, rx:-rx], cv.TM_CCOEFF_NORMED)
        j, i = np.unravel_index(scores.argmax(), scores.shape)
        check(scores[j, i] >= .5 and 0 < i < 2*rx and 0 < j < 2*ry, "poor_alignment")
        row, col = np.ogrid[:2*ry+1, :2*rx+1]
        far = (row-j)**2 + (col-i)**2 >= 9
        check(scores[far].max() <= scores[j, i] - .05, "repeated_interior")
        return np.array([i-rx + subpixel(scores[j], i), j-ry + subpixel(scores[:, i], j)])

    x, y = interior(a), interior(b)
    forward, back = match(x, y), match(y, x)
    check(np.linalg.norm(forward + back) <= .8, "nonreciprocal_alignment")
    return forward / [w, h]


def _challenge(s, u, v):
    """Read the validation half at the transferred material coordinates."""
    xy = s.chart.xy(u, v[:, None])
    x = (u*s.w + MARGIN) * 2.
    y = np.broadcast_to(v[:, None]*s.h, x.shape)
    check(x.min() >= 1 and x.max() < s.atlas.shape[2]-1 and np.all(xy > 1.)
          and np.all(xy < [638., 478.]), "outside_support")
    if s.chart.adjacent is not None and (u < 0).any():
        check(d.cov._inside(s.chart.adjacent, xy[u < 0]), "outside_fold")
    return remap(s.atlas[1], np.stack((x, y), axis=-1))


def _tangent(field):
    # High-pass ONLY along the directed edge. A shared normal intensity
    # step or an illumination offset cannot certify a shared printed face.
    band = field - cv.GaussianBlur(field, (1, 13), 2.4, sigmaY=2.4)
    return band - band.mean(0)


def _cc(x, y):
    return float((x*y).sum() / max(1.e-8, float(np.linalg.norm(x)*np.linalg.norm(y))))


def termination(a, b, pa, pb, shift, metrics):
    """Require predicted material correspondence before testing texture loss."""
    du, dv = shift
    va = np.arange(a.h+1) / a.h
    va = va[(va >= .2) & (va <= .8) & (va+dv >= .2) & (va+dv <= .8)]
    vb = va + dv
    check(len(va) >= 16, "short_overlap")
    sa, ca = a.chart.scale(va)
    sb, cb = b.chart.scale(vb)
    ua = pa.offset / (sa - ca*pa.offset)
    ub = pb.offset / (sb - cb*pb.offset)
    err_a = sa*(ub-du)/(1.+ca*(ub-du)) - pa.offset
    err_b = sb*(ua+du)/(1.+cb*(ua+du)) - pb.offset
    error = float(np.percentile(np.maximum(np.abs(err_a), np.abs(err_b)), 90))
    metrics["transfer_error_px"].append(error)
    check(error <= 1., "transfer_mismatch")

    # One common material cut and identical taps in both eyes' respective
    # pose pairs. Never independently recenter on the two observed steps.
    center = .5*(ua + ub - du)
    pitch = 1./np.maximum(sa, sb)
    distances = np.array([-1.5, -2.2, -2.9, 1.5, 2.2, 2.9, 5.9, 6.6, 7.3])
    x = center[:, None] + pitch[:, None]*distances
    for u, scale, c, delta in ((x, sa, ca, pa.offset), (x+du, sb, cb, pb.offset)):
        pixel = scale[:, None]*u / (1.+c[:, None]*u)
        check(pixel.min() >= -4. and (pixel[:, :3] <= delta-.8).all()
              and (pixel[:, 3:] >= delta+.8).all(), "unresolved_taps")

    f = _tangent(_challenge(a, x, va))
    g = _tangent(_challenge(b, x+du, vb))
    outer, inner, deep = (slice(k, k+3) for k in (0, 3, 6))
    for sl, name in ((inner, "inner"), (outer, "outer"), (deep, "deep")):
        check(min(f[:, sl].std(), g[:, sl].std()) >= 2.5, "flat_" + name)
    near = _cc(f[:, inner], g[:, inner])
    loss = near - _cc(f[:, outer], g[:, outer])
    wrong = _cc(f[:, inner], g[::-1, inner])
    # A fictitious cut 4.4 pitch units inside uses "inner" as its outside.
    control = _cc(f[:, deep], g[:, deep]) - near
    metrics["tangent_cc"].append(near)
    metrics["cc_drop"].append(loss)
    metrics["interior_control_drop"].append(control)
    blocks = np.array_split(np.arange(len(f)), 3)
    check(near >= .45 and sum(_cc(f[k, inner], g[k, inner]) >= .3 for k in blocks) >= 2,
          "no_inner_texture_match")
    check(near - wrong >= .2, "endpoint_ambiguous")
    check(loss >= .25, "print_continues")
    check(loss - max(0., control) >= .15, "interior_control")


class Audit:
    def __init__(self):
        self.tracks, self.profiles, self.pairs = Counter(), Counter(), Counter()
        self.metrics = defaultdict(list)

    def add(self, roles, exclusive, strips):
        need(set(roles) == {"fold", "outline"} and len(roles) == 3 and len(strips) == 6,
             "incomplete_switch")
        peaks, stereo, resolved = {}, set(), set()
        count = self.tracks
        count["candidates"] += 1
        count["exclusive_candidates"] += int(exclusive)
        for key, strip in strips.items():
            try:
                p = locate(strip.profiles)
            except Veto as exc:
                self.profiles[str(exc)] += 1
                continue
            peaks[key] = p
            self.profiles["localized"] += 1
            self.metrics["resolution_radius_px"].append(p.radius)
            self.metrics["absolute_offset_px"].append(abs(p.offset))
            self.metrics["one_pixel_contrast"].append(p.contrast)
        for i in range(3):
            if (i, 0) in peaks and (i, 1) in peaks:
                gap = abs(peaks[i, 0].offset - peaks[i, 1].offset)
                self.metrics["binocular_disagreement_px"].append(gap)
                if gap <= 1.:
                    stereo.add(i)
                    left, right = peaks[i, 0], peaks[i, 1]
                    if (left.offset*right.offset > 0 and abs(left.offset) > left.radius
                            and abs(right.offset) > right.radius):
                        resolved.add(i)
        count["all_six_gradients"] += int(len(peaks) == 6)
        count["all_three_stereo"] += int(len(stereo) == 3)
        bilateral = 0
        for i, j in combinations(range(3), 2):
            if roles[i] == roles[j]:
                continue
            accepted = 0
            for eye in range(2):
                u, v = (i, eye), (j, eye)
                try:
                    shift = register(strips[u], strips[v])
                    check(u in peaks and v in peaks, "missing_gradient")
                    termination(strips[u], strips[v], peaks[u], peaks[v], shift, self.metrics)
                except Veto as exc:
                    self.pairs[str(exc)] += 1
                else:
                    self.pairs["supported"] += 1
                    accepted += 1
            bilateral += int(accepted == 2 and {i, j} <= stereo)
        # Two comparisons of ONE edge across the two opposite-role pairs.
        # A supported edge can still be indistinguishable from zero offset.
        count["any_bilateral_pair"] += int(bilateral > 0)
        count["both_bilateral_pairs"] += int(bilateral == 2)
        count["exclusive_both_pairs"] += int(exclusive and bilateral == 2)
        count["supported_with_resolved_offset"] += int(bilateral == 2 and bool(resolved))
        count["exclusive_resolved_offset"] += int(exclusive and bilateral == 2 and bool(resolved))

    def report(self):
        # No visit IDs, mapping indices, coordinates, individual shifts or images.
        pooled = {name: dict(n=len(values), median=round(float(np.median(values)), 3),
                             p90=round(float(np.percentile(values, 90)), 3))
                  for name, values in self.metrics.items() if len(values) >= 4}
        return dict(scope="e97_development_observability", tracks=dict(self.tracks),
                    profile_slots=dict(self.profiles), cross_pose_eye_slots=dict(self.pairs),
                    pooled=pooled, independent_slots=False, confidence_interval=False,
                    physical_identity=False, model_changed=False, published=False,
                    accuracy_verified=False, blind=False, board=False, labels=False)


def run():
    import psutil
    selection = d.replay()
    import observations as stream  # exact registration reader loaded by replay()

    def room():
        mem = psutil.Process().memory_info()
        peak = getattr(mem, "peak_wset", mem.rss)/1048576
        d.headroom(stream, peak)
        return round(peak, 2)

    room()
    first = d.cov._sealed(*d.cov.FIRST)
    d._guard(stream, first)
    plan, maps, cam = stream.tr.setup()
    need(cam == first["camera"] and plan.digest == d.cov._sealed(*d.cov.VGA)["grid_digest"],
         "wrong_e97_grid")
    requests, packets = defaultdict(list), defaultdict(dict)
    for k, track in enumerate(selection.tracks):
        charts, w, h = geometry(track, selection.views)
        for (i, eye), g in charts.items():
            requests[track.visits[i], eye].append((k, i, g, w, h))
    seen = []
    for key, frames, camera in stream.samples():
        room()
        need(stream.ungraded() and len(seen) < len(selection.keys) and key == selection.keys[len(seen)]
             and camera == cam and not maps.flags.writeable and np.array_equal(plan.plan, maps.ravel())
             and all(plan.check(f.tobytes()) == 0 for f in frames), "changed_development_roll")
        seen.append(key)
        for eye, field in enumerate(("left", "right")):
            jobs = requests.get((key, eye))
            if jobs:
                images = middle(frames, field)
                for k, i, g, w, h in jobs:
                    packets[k][i, eye] = sample(g, w, h, images)
                del images
        del frames
    need(tuple(seen) == selection.keys and len(seen) == 27, "incomplete_roll")
    d._guard(stream, first)
    audit = Audit()
    for k, track in enumerate(selection.tracks):
        room()
        audit.add(track.roles, track.exclusive_wall, packets.pop(k))
    return dict(audit.report(), checked_exposures_per_pass=216, boundary_frames_per_visit=4,
                direct_graph_reproduced=True, peak_mib=room())


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, allow_nan=False))
