"""Standalone, offline, first-observation cuboid solver.

Inputs are the rectified stereo calibration, an independently measured support
plane and one immutable Q6 burst. No prior solid, category, dimensions,
distance bucket, gravity angle, reference exposure or trajectory is consumed.
Coordinates in millimetres, disparity and edge residuals in native pixels.
"""
from dataclasses import dataclass, replace
from time import perf_counter

import cv2
import numpy as np

from geometry_v11 import burst, field_face, field_lid, field_solve, measure, panels
from geometry_v11.field_lab import top
from geometry_v11.joint import current, facets, lines, uprights
from geometry_v11.optics import native, projective as pg, support
from geometry_v11.panels import need
from geometry_v11.quality import slabs, solid_evidence, visibility
from geometry_v11.v19 import acquire, discover_planes, metric_native
from udp_contest_v9 import DTYPE


@dataclass(frozen=True)
class Edge:
    name: str
    ends: tuple
    normals: np.ndarray       # [terminal half, eye, homogeneous line]
    offset: float             # signed coordinate of the moving support
    uncertainty: float        # mm per left image pixel in this support
    score: float


@dataclass(frozen=True)
class Face:
    axes: np.ndarray          # up, right along face, into face
    signed: np.ndarray        # foot, left, front, top, right, rear
    count: int
    adjacent: tuple = ()      # only populated by cross-half fold evidence


def reason(exc):
    """Unexpected array, shape, solver or I/O errors must fail the benchmark."""
    code = str(exc)
    if not code.isascii() or not code.isidentifier() or len(code) > 72:
        raise exc
    return code


def _consensus(ray2, d, mask, rng):
    """Constrained upright in *disparity*. A horizontal line needs two rays."""
    ix = np.flatnonzero(mask)
    if ix.size < 16:
        return None
    a, b = rng.choice(ix, size=(2, 512))
    det = ray2[a, 0]*ray2[b, 1]-ray2[b, 0]*ray2[a, 1]
    ok = abs(det) > .025
    if not ok.any():
        return None
    a, b, det = a[ok], b[ok], det[ok]
    cand = np.c_[(d[a]*ray2[b, 1]-d[b]*ray2[a, 1])/det,
                 (d[b]*ray2[a, 0]-d[a]*ray2[b, 0])/det]
    # Reject near-edge-on and back-facing guesses. No category size prior.
    cand = cand[cand[:, 1] > .18*np.linalg.norm(cand, axis=1)]
    if not len(cand):
        return None
    best, weight = None, 0.
    for start in range(0, len(cand), 64):
        trial = cand[start:start+64]
        e = ray2[ix]@trial.T-d[ix, None]
        votes = np.maximum(0., 1.-(e/.28)**2).sum(0)
        k = np.argmax(votes)
        if votes[k] > weight:
            best, weight = trial[k], float(votes[k])
    if weight < 12:
        return None
    for cut in (.28, .22, .2):
        inliers = mask & (abs(ray2@best-d) < cut)
        if inliers.sum() < 16:
            return None
        best = np.linalg.lstsq(ray2[inliers], d[inliers], rcond=None)[0]
    return mask & (abs(ray2@best-d) < .23)


def _patch(chart, ev, uv, ray2, basis, d, members):
    obs = ray2[members]
    coeff, _, rank, _ = np.linalg.lstsq(obs, d[members], rcond=None)
    need(rank == 2 and np.linalg.norm(coeff) > 0., "wall_rank")
    direction = panels.unit(coeff@basis)
    width = panels.unit(np.cross(direction, chart.n))
    need(width@chart.u > .18, "back_or_grazing")
    axes = np.stack((chart.n, width, direction))
    dist = chart.F*chart.B/np.linalg.norm(coeff)
    x, y = uv[members].T
    rays = panels.rays(uv[members], chart.cam)
    cos = rays@direction
    need(cos.min() > .14 and np.ptp(x) >= 24 and np.ptp(y) >= 14, "patch_extent")
    for part in (1, 2):
        q = ev.med[part, y, x]
        ok = ev.pairs[part, y, x] & (q > 0) & (q < 6144)
        err = abs(q/64.-chart.cam["d_cx"]-obs@coeff)
        need(ok.mean() > .70 and np.median(err[ok]) < .21, "wall_half")
    xyz = rays*(dist/cos[:, None])
    across = xyz@width
    lo, hi = np.quantile(across, (.01, .99))
    cap = np.quantile(xyz@chart.n, .99)
    return Face(axes, np.array([-chart.h, lo, dist, cap, hi, np.nan]), len(x))


def _split(chart, ev, uv, ray2, members):
    """Resolve two distant walls which fall inside one disparity tolerance.

    In the measured gravity chart each upright has form d/t = A*(u/t)+B.
    Visible faces meet as the *minimum* of the two inverse-range laws. An
    ordinary least-squares line through both is a fictitious front plane.
    Hold out alternate rows AND the other exposure half, then exchange.
    No image edge, object dimensions or distance group enter the split.
    """
    if members.sum() < 32:
        return None
    ids = np.flatnonzero(members)
    x, y = uv[ids].T
    R = ray2[ids]
    if R[:, 1].min() < .15:
        return None
    bearing = chart.F*R[:, 0]/R[:, 1]
    if np.ptp(bearing) < 46.:
        return None
    raw = ev.med[1:, y, x]
    both = (ev.pairs[1:, y, x] & (raw > 0) & (raw < 6144)).all(axis=0)
    levels = raw/64.-chart.cam["d_cx"]
    band = (y//8) % 2
    # Bound work for a large wall, without changing the angular metric.
    starts = np.arange(bearing.min()+21., bearing.max()-20., 4.)
    if len(starts) > 48:
        starts = np.linspace(starts[0], starts[-1], 48)
    best = None
    for cut in starts:
        low = bearing < cut
        if min((low & both).sum(), (~low & both).sum()) < 16:
            continue
        estimates = []
        for part in (0, 1):
            train = both & (band == part)
            held = both & (band != part)
            if min((region & split).sum() for split in (train, held)
                   for region in (low, ~low)) < 6:
                break
            if min(np.ptp(bearing[train & region]) for region in (low, ~low)) < 15.:
                break
            def fit(mask):
                return np.linalg.lstsq(R[mask], levels[part, mask], rcond=None)[0]
            a, b = fit(train & low), fit(train & ~low)
            norm = np.linalg.norm(a)*np.linalg.norm(b)
            if a[0] <= b[0] or norm < 1.e-8 or min(a[1], b[1]) <= 0.:
                break
            cosine = abs(a@b)/norm
            center = chart.F*(b[1]-a[1])/(a[0]-b[0])
            if cosine > .30 or abs(center-cut) > 7.:
                break
            test = R[held]
            measured = levels[1-part, held]
            flat = abs(measured-test@fit(train))
            residual = abs(measured-np.minimum(test@a, test@b))
            gain = np.median(flat)-np.median(residual)
            if gain <= 2./64. or np.median(residual) > .55*np.median(flat):
                break
            if max(np.median(residual[mask[held]]) for mask in (low, ~low)) > .14:
                break
            estimates.append((center, gain, cosine))
        if len(estimates) != 2 or abs(estimates[0][0]-estimates[1][0]) > 4.:
            continue
        mid, gain, normal_error = np.mean(estimates, axis=0)
        score = gain/(1.+normal_error+abs(mid-cut)/8.)
        if best is None or score > best[0]:
            best = score, mid, gain
    if best is None:
        return None
    # Exclude the immediate junction from fitting either wall. Recover
    # that boundary independently using terminal radiometry in both eyes.
    groups = []
    for sign in (-1., 1.):
        region = np.zeros_like(members)
        region[ids] = (bearing-best[1])*sign > 2.
        if region.sum() < 16:
            return None
        groups.append(region)
    return groups, float(best[2])


def nominate(chart, ev, trace):
    """Peel connected components, not the entire extent of a wall in a scene."""
    uv, ray, d = discover_planes.tiles(ev, chart.cam)
    fb = chart.F*chart.B
    above = d+fb*(ray@chart.n)/chart.h
    mask = (above > .22) & (above*chart.h/chart.B > 4.)
    basis = np.stack((chart.u, chart.t))
    ray2 = ray@basis.T
    rng = np.random.default_rng(871)
    found = []
    trace["cells"] = int(mask.sum())
    x, y = (uv//8).T
    for _ in range(6):
        hits = _consensus(ray2, d, mask, rng)
        if hits is None:
            break
        grid = np.zeros((60, 80), "u1")
        grid[y[hits], x[hits]] = 1
        _, cc = cv2.connectedComponents(cv2.dilate(grid, np.ones((3, 3), "u1")))
        rid = cc[y, x]
        for index in np.unique(rid[hits]):
            group = hits & (rid == index)
            if group.sum() < 16:
                continue
            split = _split(chart, ev, uv, ray2, group)
            if split is not None:
                trace.setdefault("fold_gain_px", []).append(split[1])
            group_faces = []
            for component in (split[0] if split is not None else (group,)):
                try:
                    group_faces.append(_patch(chart, ev, uv, ray2, basis, d, component))
                except measure.NUMERIC as err:
                    trace.setdefault("patch", []).append(reason(err))
            if len(group_faces) == 2:
                for i, side in enumerate(("right", "left")):
                    other = group_faces[1-i]
                    adjacent = (side, other.axes[2], other.signed[2])
                    found.append(replace(group_faces[i], adjacent=adjacent))
            elif split is None:
                found.extend(group_faces)
        mask &= ~hits
    need(len(found) <= 8, "crowded_scene")
    need(found, "missing_upright")
    return sorted(found, key=lambda face: -face.count)


def _valid(xy, margin=1.):
    return ((xy[..., 0] > margin) & (xy[..., 0] < 639.-margin) &
            (xy[..., 1] > margin) & (xy[..., 1] < 479.-margin))


def _profile(chart, ev, xy, m, fixed, dist, bottom, part=0, adjacent=None):
    """Native, nearest-pixel, ray-plane tests. Left Q6 is not a second eye.

    Use probes beyond the matching footprint, not the first Q6 transition.
    Bottom exterior may be nearer because of the measured ground. Evidence
    in front of both the physical edge and the ground remains a veto.
    """
    # xy is [choices, bands, 2]. Positive m is away from the face.
    steps = np.array([-9., -6., -4., 5., 8., 11.])
    p = xy[:, :, None, :]+steps[:, None]*m
    x, y = np.rint(p).astype(int).transpose(3, 0, 1, 2)
    inside = _valid(p, 0.)
    x, y = np.clip(x, 0, 639), np.clip(y, 0, 479)
    codes, mask = ev.observed if part == 0 else (ev.med[part], ev.pairs[part])
    q = codes[y, x]
    ok = inside & mask[y, x] & (q > 0) & (q < 6144)
    d = q/64.-chart.cam["d_cx"]
    u = (x-chart.cam["cx"])/chart.cam["fx"]
    v = (y-chart.cam["cy"])/chart.cam["fy"]
    def predicted(n, h):
        return (chart.F*chart.B/h)*(u*n[0]+v*n[1]+n[2])
    pred = predicted(fixed, dist)
    floor = predicted(chart.n, -chart.h)
    near = np.maximum(pred, floor) if bottom else pred
    # For the roof or a side, the outward extension can pass through the
    # optical horizon. Test foreground against the rim, not negative range.
    if not bottom:
        near = np.maximum(near, .97*(chart.F*chart.B/dist)*(
            (xy[..., 0:1]-chart.cam["cx"])*fixed[0]/chart.cam["fx"]+
            (xy[..., 1:2]-chart.cam["cy"])*fixed[1]/chart.cam["fy"]+fixed[2]))
    inlier = ok & (abs(d-pred) < .56)
    same = ok & (abs(d-pred) < .34)
    if adjacent is not None:
        # At long range two *different* normals can predict Q6 codes
        # closer than the continuation test. Only the proven other plane
        # may explain a return, and it must beat this plane on this ray.
        other = predicted(*adjacent)
        nearer_other = ((pred-other > 3./64.) & (abs(d-other) < .10) &
                        (abs(d-other)+2./64. < abs(d-pred)))
        same &= ~nearer_other
    if bottom:
        # A real floor can meet the support with near-identical disparity.
        same &= abs(d-floor) > .30
    front = ok & (d > near+.8)
    hit = inlier[..., :3].sum(-1) >= 1
    extension = same[..., 3:].sum(-1) >= 2
    blocker = front.sum(-1) >= 2
    return hit, extension, blocker


def _tls(points, direction):
    use = np.ones(len(points), bool)
    for cut in (.95, .68, .58):
        need(use.sum() >= 8, "sparse_line")
        center = points[use].mean(0)
        off = points-center
        m = np.linalg.eigh(off[use].T@off[use])[1][:, 0]
        m *= 1 if m@direction >= 0 else -1
        use = abs(off@m) < cut
    need(use.mean() >= .72 and m@direction > .97, "bent_boundary")
    return np.r_[m, -center@m], use


def _refine_line(image, xy, m, sign, name):
    steps = np.linspace(-2.5, 2.5, 11)
    v = lines.sample(image, xy[:, None, :]+steps[:, None]*m)
    delta = sign[:, None]*np.diff(v, axis=1)
    w = np.maximum(0., delta-1.)
    # Opposite nearby steps flag a printed stripe or ringing.
    score = sign*(v[:, -1]-v[:, 0])
    use = (score > 5.) & (w.sum(1) > 3.) & (score > .65*w.sum(1))
    need(use.mean() >= .52, name+"_terminal_contrast")
    loc = (w[use]@(.5*(steps[1:]+steps[:-1])))/w[use].sum(1)
    line, robust = _tls(xy[use]+loc[:, None]*m, m)
    indices = np.flatnonzero(use)[robust]
    need(np.ptp(indices) > .56*len(xy) and len(np.unique(indices*4//len(xy))) >= 3,
         name+"_short_line")
    return line


def _pierce(cam, xy, eye, fixed, distance):
    """Metric intersection of an eye ray and an observed finite plane."""
    origin = np.array([eye*cam["baseline_mm"], 0., 0.])
    ray = panels.rays(np.atleast_2d(xy)+[eye*cam["d_cx"], 0.], cam)
    denom = ray@fixed
    need(abs(denom).min() > .018, "horizon_ray")
    z = (distance-origin@fixed)/denom
    need(z.min() > 0., "negative_depth")
    return origin+z[:, None]*ray


def _scan(chart, ev, axes, k, dist, j, seed, sign, interval, name, ends, radius=16.,
          adjacent=None):
    """Translate one physical 3D line, projecting each candidate in both eyes.

    A 2D extremum in one camera cannot relocate its partner independently.
    The candidate step is approximately half a left pixel at the middle.
    """
    cam = chart.cam
    i = 3-k-j
    frac = np.linspace(.13, .87, 33)
    span = interval[0]+frac*(interval[1]-interval[0])
    anchor = dist*axes[k]+seed*axes[j]+span[:, None]*axes[i]
    center = anchor[len(span)//2]
    need(anchor[:, 2].min() > 0., name+"_behind")
    uv = lines.projection(anchor, cam)
    m = (uv[:, -1]-uv[:, 0])[:, ::-1]*[-1., 1.]
    length = np.linalg.norm(m, axis=1)
    need(length.min() > 10., name+"_short")
    m /= length[:, None]
    direction = sign*axes[j]
    projected = lines.projection(center+direction, cam)-lines.projection(center, cam)
    m *= np.sign(np.sum(m*projected, axis=1))[:, None]
    speed = np.sum(m*projected, axis=1)
    need(speed.min()*center[2]/chart.F > .028, name+"_tangent")
    delta = np.arange(-radius, radius+.01, .50)
    velocity = speed[0]*(1.+direction[2]/center[2])
    den = velocity-delta*direction[2]/center[2]
    # Exact fractional-linear map along the projected normal. Do not
    # search through a horizontal vanishing point.
    cut = den > .30*velocity
    physical = delta[cut]/den[cut]
    trial = anchor[None, :, :]+physical[:, None, None]*direction
    safe = (trial[..., 2].min(1) > .30*center[2])
    p = lines.projection(trial[safe], cam)
    physical = physical[safe]
    need(len(physical) > 0, name+"_no_footprint")
    can = _valid(p, 3.).all((0, 2))
    hit, continued, blocker = _profile(chart, ev, p[0], m[0], axes[k], dist, name=="base",
                                       adjacent=adjacent)
    need(can.any(), name+"_outside")
    if adjacent is not None:
        n, height = adjacent
        a = trial[safe]
        gap = chart.F*chart.B*(a@n/height-1.)/a[..., 2]
        can &= np.max(abs(gap), axis=1) < .095
        need(can.any(), name+"_unjoined_walls")
    sides, response = [], []
    for eye, image in enumerate(ev.eyes):
        edge = p[eye]
        n = m[eye]
        diff = lines.sample(image, edge+1.35*n)-lines.sample(image, edge-1.35*n)
        # Different surfaces can reverse the sign along the silhouette.
        # Only require agreement in paired bands of the two cameras.
        sides.append(diff)
        short = lines.sample(image, edge+.65*n)-lines.sample(image, edge-.65*n)
        away = lines.sample(image, edge+3.*n)-lines.sample(image, edge-3.*n)
        response.append(np.minimum(abs(short)*1.45, abs(diff))*(diff*away > 0))
    strengths = np.minimum(*response)
    common = (sides[0]*sides[1] > 0) & (strengths > 3.8)
    can &= common.mean(1) > .52
    need(can.any(), name+"_no_step")
    can &= hit.mean(1) > .32
    need(can.any(), name+"_no_interior")
    can &= blocker.mean(1) < .18
    need(can.any(), name+"_occluded")
    can &= continued.mean(1) < .36
    need(can.any(), name+"_continues")
    score = (np.sqrt(np.minimum(strengths, 65.))*common).mean(1)
    score *= (.7+.3*hit.mean(1))*(1.-continued.mean(1))*(1.-blocker.mean(1))
    score[~can] = 0.
    best = np.argmax(score)
    far = abs(physical-physical[best])*velocity > 3.5
    need(not np.any(far & (score >= .84*score[best])), name+"_double")
    directions = np.sign(sides[0][best]+sides[1][best])
    normals, offset = [], []
    for part in (1, 2):
        half = []
        hit, continued, blocker = _profile(chart, ev, p[0, best:best+1], m[0],
                                          axes[k], dist, name=="base", part, adjacent)
        need(hit.mean() > .32 and continued.mean() < .36 and blocker.mean() < .18,
             name+"_terminal_q6")
        for eye, key in enumerate(("left", "right")):
            xy = p[eye, best]
            line = _refine_line(ev.items[part][key], xy, m[eye], directions, name)
            half.append(line)
            target = xy[::4]-(xy[::4]@line[:2]+line[2])[:, None]*line[:2]
            coord = _pierce(cam, target, eye, axes[k], dist)@axes[j]
            offset.append(np.median(coord))
        normals.append(half)
    need(np.ptp(offset)*velocity < 1.05, name+"_inconsistent_depth")
    return Edge(name, ends, np.array(normals), float(np.median(offset)), 1./velocity,
                float(score[best]))


def _crossings(chart, axes, signed, edges):
    """Four intersections in each camera and each independent time half.

    Triangulated depths of corners are only a veto. Recover metric scale
    from many independently measured interior tiles, not a single disparity.
    """
    cam = chart.cam
    coords = []
    for e in (edges["left"], edges["right"]):
        node = []
        for row in (edges["base"], edges["cap"]):
            pt = np.cross(e.normals, row.normals)
            need(np.min(abs(pt[:, :, 2])) > .25, "corner_degenerate")
            uv = pt[..., :2]/pt[..., 2:]
            need(_valid(uv, 2.).all() and abs(uv[:, 0, 1]-uv[:, 1, 1]).max() < 1.25,
                 "corner_epipolar")
            raw = uv[:, 0, 0]-uv[:, 1, 0]-cam["d_cx"]
            need(raw.min() > 0., "corner_behind")
            points = np.stack([_pierce(cam, uv[:, eye], eye, axes[2], signed[2]) for eye in range(2)])
            q = chart.F*chart.B/points[..., 2]
            need(np.max(abs(raw-q)) < 1.35, "corner_stereo")
            node.append((points@axes.T).reshape(-1, 3))
        coords.append(node)
    v = np.asarray(coords)
    floor = (v[:, 0, :, 0]+chart.h)/edges["base"].uncertainty
    need(np.median(abs(floor)) < 2.4 and np.max(abs(floor)) < 3.6, "base_above_ground")
    for n, side in enumerate(("left", "right")):
        need(np.ptp(v[n, :, :, 1]) < 2.7*edges[side].uncertainty, "tilted_upright")
    for n, side in enumerate(("base", "cap")):
        need(np.ptp(v[:, n, :, 0]) < 2.7*edges[side].uncertainty, "tilted_crossbar")
    signed[[0, 3]] = np.median(v[..., 0], axis=(0, 2))
    signed[[1, 4]] = np.median(v[..., 1], axis=(1, 2))


def _back_hint(chart, ev, axes, signed, k, dist, low, high):
    """Measure a second surface in the predicted half-space.

    Search in image arc length past the verified fold. Keep only connected
    support over multiple columns along that fold. Reject a disjoint patch
    behind a gap instead of stretching to a distant wall.
    """
    cam = chart.cam
    q, usable = ev.observed
    i = 1-k
    need(abs(dist) > 1., "grazing_secondary")
    # Reject cells in the image plane before allocating any 3D points.
    # Only a nomination. The independent fit uses *all* interior depths.
    u = (np.arange(q.shape[1])-cam["cx"])/cam["fx"]
    v = (np.arange(q.shape[0])-cam["cy"])/cam["fy"]
    cos = axes[k, 0]*u[None, :]+axes[k, 1]*v[:, None]+axes[k, 2]
    expected = 64.*(cam["d_cx"]+cos*(chart.F*chart.B/dist))
    valid = usable & (q > 64.*(cam["d_cx"]+3.)) & (q < 6144)
    y, x = np.nonzero(valid & (abs(q-expected) < 64.*.58) & (abs(cos) > .02))
    ray = np.column_stack([u[x], v[y], np.ones(len(x))])
    xyz = ray*(dist/cos[y, x])[:, None]
    d = xyz@axes[2]-signed[2]
    f = (xyz@axes[i]-low)/(high-low)
    use = (f > .10) & (f < .90) & (d > 0)
    need(use.sum() >= 24, "no_second_face")
    origin = xyz[use]-d[use, None]*axes[2]
    distance = np.linalg.norm(panels.project(xyz[use], cam)-panels.project(origin, cam), axis=1)
    # Four-pixel occupancy bins suppress isolated outliers in a coarse
    # angular sector. The metric estimate itself is not snapped to a bin.
    order = np.minimum(np.floor(distance/4.).astype(int), 200)
    slot = np.floor(f[use]*10.).astype(int)
    coverage = np.zeros((201, 10), "u1")
    coverage[order, slot] = 1
    occupied = np.flatnonzero(coverage.sum(1) >= 3)
    need(len(occupied) >= 2 and occupied[0] <= 2, "remote_patch")
    chain = np.split(occupied, np.flatnonzero(np.diff(occupied) > 2)+1)[0]
    near = (order <= chain[-1]) & (distance > 4.)
    need(near.sum() >= 16 and distance[near].max() > 6., "unresolved_secondary")
    return float(signed[2]+np.quantile(d[use][near], .93))


def _rear(chart, ev, axes, signed, trace):
    centers = np.array([[0., 0., 0.], [chart.B, 0., 0.]])@axes.T
    faces = []
    if centers[:, 0].min() > signed[3]:
        faces.append(("lid", 0, 3, (5, 7)))
    if centers[:, 1].max() < signed[1]:
        faces.append(("low", 1, 1, (4, 5)))
    if centers[:, 1].min() > signed[4]:
        faces.append(("high", 1, 4, (6, 7)))
    confirmed = []
    for name, k, index, ends in faces:
        lo, hi = signed[1-k], signed[4-k]
        try:
            rough = _back_hint(chart, ev, axes, signed, k, signed[index], lo, hi)
            rim = _scan(chart, ev, axes, k, signed[index], 2, rough,
                        +1, (lo, hi), name, ends, radius=22.)
            gap = (rim.offset-signed[2])/rim.uncertainty
            need(gap > 7.5, name+"_unresolved")
        except measure.NUMERIC as exc:
            trace[name] = reason(exc)
            # Never downgrade a contradictory depth or contour to a
            # missing view just because a different surface is detectable.
            if trace[name].endswith(("_continues", "_occluded", "_double",
                                     "_terminal_q6", "_inconsistent_depth")):
                raise
            continue
        confirmed.append(rim)
    need(confirmed, "unobserved_thickness")
    if len(confirmed) == 2:
        a, b = confirmed
        need(abs(a.offset-b.offset) < 1.7*np.hypot(a.uncertainty, b.uncertainty),
             "secondary_conflict")
    w = [1./edge.uncertainty**2 for edge in confirmed]
    signed[5] = np.average([edge.offset for edge in confirmed], weights=w)
    return confirmed


def _pose(axes, signed, cam):
    side = signed[3:]-signed[:3]
    need(np.isfinite(side).all() and (side > 0.).all(), "inverted_box")
    pose = pg.Pose((signed[:3]+.5*side)@axes, axes, side, cam)
    need(pose.points()[:, 2].min() > 0., "negative_vertex")
    return pose


def _optical(edges, part, cam):
    """Back-project observed 2D lines into plane normals through each eye."""
    points, normals, values = [], [], []
    for edge in edges:
        for h in ((0, 1) if part is None else (part-1,)):
            for i, line in enumerate(edge.normals[h]):
                a, b, c = line
                m = np.array([a*cam["fx"], b*cam["fy"],
                              a*(cam["cx"]-i*cam["d_cx"])+b*cam["cy"]+c])
                for idx in edge.ends:
                    points.append(idx)
                    normals.append(m)
                    values.append(m[0]*i*cam["baseline_mm"])
    return np.array(points), np.array(normals), np.array(values)


def _residual(chart, axes, signed, light, obs):
    """Jacobian of the common rigid model in six support offsets and yaw."""
    X = (slabs.SEL*signed)@np.vstack([axes, axes])
    need(X[:, 2].min() > 0. and np.all(signed[3:] > signed[:3]), "crossed_fit")
    up = axes[0]
    dx = np.empty((8, 3, 7))
    dx[:, :, :6] = np.tile(axes.T, (1, 2))[None, :, :]*slabs.SEL[:, None, :]
    dx[:, :, 6] = np.cross(up, X)
    p, m, offset = light
    z = X[p, 2]
    opt = (np.sum(X[p]*m, axis=1)-offset)/z
    grad = m.copy()
    grad[:, 2] -= opt
    jac = np.einsum("ij,ijk->ik", grad/z[:, None], dx[p])
    # A native tile residual is in corrected Q6 pixels, along the
    # *measured* ray. Reprojecting predicted points would lose metric scale.
    k = obs.ray[:, 3].astype(int)
    side = k+3*(obs.index[k] != 0)
    denom = signed[side]
    need(np.min(abs(denom)) > 1., "plane_at_lens")
    rays = obs.ray[:, :3]
    factor = chart.F*chart.B/denom
    pred = np.sum(rays*axes[k], axis=1)*factor
    disp = pred-obs.code
    jr = np.zeros((len(disp), 7))
    jr[np.arange(len(disp)), side] = -pred/denom
    jr[:, 6] = np.sum(rays*np.cross(up, axes[k]), axis=1)*factor
    return opt, jac, disp, jr


def _joint(chart, edges, data, axes, signed, part):
    """Independent fits to halves plus combined IRLS, no sequential carry-over."""
    light = _optical(edges, part, chart.cam)
    obs = data.subset(part)
    need(obs.counts[2] >= 4 and max(obs.counts[:2]) >= 4, "unpaired_support")
    x = signed.copy()
    basis = axes.copy()
    floor_sigma = max(.6, np.linalg.norm(x[:3])/chart.F)
    opt0, _, d0, _ = _residual(chart, axes, x, light, obs)
    half_scale = np.sqrt(2.) if part is None else 1.
    for _ in range(7):
        opt, jac, disp, jr = _residual(chart, basis, x, light, obs)
        # Huber loss in each native unit. Do not create extra weight by
        # duplicating a measured edge at both ends or over both halves.
        w1 = np.sqrt(np.minimum(1., .65/np.maximum(abs(opt), 1.e-9)))/(.44*half_scale)
        w2 = obs.inverse_sigma*np.sqrt(np.minimum(1., .21/np.maximum(abs(disp), 1.e-9)))
        A = np.vstack([jac*w1[:, None], jr*w2[:, None], np.eye(1, 7)/floor_sigma])
        b = np.r_[opt*w1, disp*w2, (x[0]+chart.h)/floor_sigma]
        scale = np.linalg.norm(A, axis=0)
        need(np.all(scale > 0.) and np.linalg.cond(A/scale) < 1500., "rank_deficient")
        step = np.linalg.lstsq(A/scale, -b, rcond=None)[0]/scale
        need(abs(step[6]) < .09, "orientation_jump")
        x += step[:6]
        basis = basis@cv2.Rodrigues(chart.n*step[6])[0].T
        if np.linalg.norm(A@step) < .002:
            break
    opt, _, d, _ = _residual(chart, basis, x, light, obs)
    need(np.median(abs(d)) < min(.28, np.median(abs(d0))+.045), "native_fit")
    need(np.median(abs(opt)) < min(.72, np.median(abs(opt0))+.20)
         and np.quantile(abs(opt), .93) < 1.15, "contour_fit")
    for k, count in enumerate(obs.counts):
        if count >= 4:
            need(np.median(abs(d[obs.ray[:, 3] == k])) < .48, "single_face_conflict")
    pose = _pose(basis, x, chart.cam)
    initial = _pose(axes, signed, chart.cam)
    shift = lines.projection(pose.points(), chart.cam)-lines.projection(initial.points(), chart.cam)
    need(np.max(np.linalg.norm(shift, axis=-1)) < 4. and
         np.max(abs(pose.side/initial.side-1.)) < .08, "displaced_solution")
    need(abs(x[0]+chart.h) < 2.4*floor_sigma, "detached_fit")
    return pose, dict(optical=float(np.median(abs(opt))), native=float(np.median(abs(d))),
                     counts=tuple(map(int, obs.counts)))


def _align(chart, ev, axes, signed, edges, trace):
    initial = _pose(axes, signed, chart.cam)
    data = metric_native.samples(ev, initial)
    fits = [_joint(chart, edges, data, axes, signed, part) for part in (1, 2, None)]
    before, after, joint = (v[0] for v in fits)
    uv0, uv1 = [lines.projection(f.points(), chart.cam) for f in (before, after)]
    need(np.max(np.linalg.norm(uv0-uv1, axis=2)) < 1.35 and
         np.max(abs(before.side/after.side-1.)) < .045, "independent_fits")
    trace.update(native=fits[2][1]["native"], optical=fits[2][1]["optical"],
                 counts=fits[2][1]["counts"])
    return joint


def _lid_witness(chart, ev, box, pose):
    """Challenge the independent seed with the existing support and extent tests."""
    from geometry_v11 import field_corner
    q, usable = ev.observed
    v, u = np.nonzero(usable)
    x, y, a = chart.chart(np.column_stack((u, v)), q[v, u]/64.)
    rise = chart.h*a/chart.B-y
    cloud = field_corner.Cloud(x, y, a, rise).select((rise > 7.) & (y > 0.) & (a > 0.))
    wall = pose.axes[2]
    xyz = pose.points()
    foot = -float(xyz[0]@chart.n)
    fold = -float(xyz[1]@chart.n)
    dist = float(xyz[0]@wall)
    rear = fold*dist/(dist+pose.side[2])
    a, b = chart.F*(xyz[[0, 2]]@chart.u)/(xyz[[0, 2]]@chart.t)
    plane = field_face.Plane(chart.B*(wall@chart.u)/dist, chart.F*chart.B*(wall@chart.t)/dist,
                             a, b, pose.side[0], 0.)
    model = field_lid.Model(plane, foot, fold, rear)
    field_lid.support(chart, cloud, model)
    field_lid.overrun(chart, cloud, model)
    top.extent(chart, cloud, model)
    top.terminated(chart, ev.eyes, model)
    top.roof_patch(chart, ev.observed, box)


def _witness(chart, ev, pose, frames, rear, trace):
    """Native support must exist for every named surface, including the rear cue."""
    cam = chart.cam
    lid = any(edge.name == "lid" for edge in rear)
    side = next((edge.name for edge in rear if edge.name != "lid"), None)
    xyz = pose.points()
    if side:
        # Match the common vertical corner convention of the facet witnesses.
        c = xyz[[2, 3, 0, 1, 6, 7, 4, 5]] if side == "high" else xyz[[0, 1, 4, 5, 2, 3, 6, 7]]
        h = np.linalg.norm(c[[2, 4, 1]]-c[0], axis=1)
        facets_box = dict(measure.geometry(h, c, cam), method="facets")
        field_solve.witness(c, frames, cam)
        outline = facets.outlines(chart, ev.eyes, facets_box)
        need(outline["boundary"] > .28 and outline["corner"] > .25 and
             outline["short_arc"] > .15 and outline["fold"] > .12, "broken_outline")
        columns = uprights.accumulate(chart, *ev.observed)
        need(max(facets.continuation(chart, columns, c)) <= 4, "wall_continues")
        flat = facets.flat_challenge(cam, c, *ev.observed)
        need(flat["gain_px"] > 2./64., "flat_wall")
    if lid:
        box = dict(measure.geometry(pose.side[[1, 2, 0]], xyz, cam), method="top")
        field_solve.witness(xyz, frames, cam, ("left", "top"))
        _lid_witness(chart, ev, box, pose)
    else:
        need(side, "missing_secondary")
        box = facets_box
    trace["witnesses"] = [e.name for e in rear]
    return box


def reconstruct(chart, ev, face, trace):
    """Return a geometric hypothesis only. Release also needs _witness and cold."""
    axes = face.axes
    s = face.signed.copy()
    edges = {}
    for name, k, sign, ij in (("base", 0, -1, (0, 2)), ("cap", 3, 1, (1, 3)),
                              ("left", 1, -1, (0, 1)), ("right", 4, 1, (2, 3))):
        dim = k % 3
        other = 1-dim
        interval = s[[other, other+3]]
        adjacent = face.adjacent[1:] if face.adjacent and face.adjacent[0] == name else None
        edge = _scan(chart, ev, axes, 2, s[2], dim, s[k], sign, interval, name, ij,
                     adjacent=adjacent)
        edges[name] = edge
        s[k] = edge.offset
    _crossings(chart, axes, s, edges)
    trace["front_verified"] = True
    rear = _rear(chart, ev, axes, s, trace)
    if face.adjacent:
        side = "low" if face.adjacent[0] == "left" else "high"
        need(side in [e.name for e in rear], "split_without_terminal_side")
    pose = _align(chart, ev, axes, s, [*edges.values(), *rear], trace)
    return pose, rear


def find(chart, ev, frames, trace=None):
    trace = {} if trace is None else trace
    answers = []
    trace["candidates"] = []
    for face in nominate(chart, ev, trace):
        item = dict(cells=face.count)
        trace["candidates"].append(item)
        try:
            pose, rear = reconstruct(chart, ev, face, item)
            box = _witness(chart, ev, pose, frames, rear, item)
        except measure.NUMERIC as exc:
            item["reason"] = reason(exc)
            continue
        answers.append((box, item))
    need(answers, "no_certified_boundary")
    # Multiple perspectives of a single object may nominate the same solid.
    # Never arbitrate different objects or materially different rear extents.
    for idx, (a, _) in enumerate(answers):
        for b, _ in answers[idx+1:]:
            x, y = [np.asarray(q["corners"], float) for q in (a, b)]
            distances = np.linalg.norm(x[:, None]-y, axis=-1)
            need(np.max(abs(np.array(a["dims"])/b["dims"]-1.)) < .055 and
                 max(distances.min(0).max(), distances.min(1).max()) <
                 .015*min(x[:, 2].mean(), y[:, 2].mean()), "multiple_cuboids")
    answer, diag = min(answers, key=lambda pair: pair[1]["native"]+.3*pair[1]["optical"])
    trace["accepted"] = diag
    return answer


def cold(frames, cam, trace=None):
    """Independent first burst. Reject motion, unavailable floor or unstable data."""
    trace = {} if trace is None else trace
    start = perf_counter()
    need(len(frames) == 8 and all(not f.flags.writeable and f.dtype == DTYPE and
         f.shape == (480, 640) for f in frames), "read_only_burst")
    motion = burst.check([(f["raw_left"].copy(), f["raw_right"].copy()) for f in frames])
    trace["motion"] = float(motion)
    need(motion <= 1., "moved_surface")
    ev = native.Evidence(frames)
    chart, report = support.fit(ev, cam, motion)
    trace.update(floor=report, floor_observed=True, source="boundary")
    proposal = find(chart, ev, frames, trace)
    engine = current.Refit(chart, ev.eyes, *ev.observed, proposal)
    acquire.half_check(trace, ev, engine)
    visibility.check(frames, cam, proposal)
    solid_evidence.check(proposal, cam, ev.eyes, ev.observed, refit=engine)
    trace["ms"] = 1000.*(perf_counter()-start)
    return acquire.Initial(chart, ev, proposal, engine, trace)
