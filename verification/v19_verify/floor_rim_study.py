"""Offline contact-line and rim experiment. No file or device access.

    initial = acquire.cold(frames, cam, trace={}, uprights=False)
    model = predict(initial, frames, cam, trace={})

The eight immutable (480, 640) udp_contest_v9.DTYPE records contain the
original rectified pair and FPGA Q6. cam is measure.camera(geom). Geometry
is in left-camera millimetres (+x right, +y down, +z forward). A support
plane, a vertical wall AND a visible roof are necessary. A missing cold
nomination, an unobserved edge, or a failed installation is a refusal.
There is no fallback, sample identifier, object dimension or distance tier.

Only the cold nomination selects the wall, its interior and search regions.
Inside each temporal half we fit two independent disparity slopes on alternate
spatial cells. Their intersection defines the floor contact without picking
a dark seam. Oriented cuts on that wall yield the roof height and end lines.
The rear is measured on that roof, never by extending a hidden side.
"""
from dataclasses import dataclass
from time import perf_counter

import cv2
import numpy as np

from udp_contest_v9 import DTYPE
from geometry_v11 import measure, panels
from geometry_v11.joint import current, lines
from geometry_v11.panels import need
from geometry_v11.quality import solid_evidence, visibility
from geometry_v11.v19 import discover_compact


# All image tolerances below are in rectified pixels. Use one grid cell
# per ZNCC footprint, not one independent sample per pixel.
CELL = 11
NATIVE = .30


def _nominate(initial, frames, cam):
    need(initial is not None, "no_cold_nomination")
    need(len(frames) == 8 and all(isinstance(f, np.ndarray) and f.shape == (480, 640)
         and f.dtype == DTYPE and f.flags.c_contiguous and not f.flags.writeable
         for f in frames), "read_only_vga_burst")
    need(all(np.isfinite(cam[k]) and cam[k] == initial.chart.cam[k]
             for k in measure.PARAMS) and min(cam[k] for k in ("fx", "fy", "baseline_mm")) > 0.,
         "unrelated_camera")
    need(initial.trace.get("floor_observed") is True, "no_observed_ground")
    need(initial.zones is None and "zones" not in initial.trace, "static_burst_required")
    need(not initial.proposal.get("review", {}).get("applied"), "require_unreviewed_seed")
    need(initial.proposal.get("method") in ("top", "walls", "facets"), "bad_family")
    ev = initial.evidence
    need(len(ev.items) == 3 and all(np.shares_memory(ev.items[k], frames[j])
         for k, j in enumerate((7, 3, 7))), "unrelated_evidence")
    seed = np.asarray(initial.proposal["corners"], float)
    need(seed.shape == (8, 3) and np.isfinite(seed).all() and np.min(seed[:, 2]) > 0.
         and np.array_equal(initial.engine.start, seed), "unrelated_seed")
    facing = lines.facing(seed, cam)
    need(facing[1, 0], "roof_not_visible")
    uv = panels.project(seed, cam)
    options = []
    for k in (1, 2):
        if not facing[:, k].any():
            continue
        bit = 1 << k
        root = bit if facing[1, k] else 0
        poly = uv[root+np.array([0, 1, 1+(6^bit), 6^bit])]
        options.append((cv2.contourArea(poly.astype("f")), bit, root, poly))
    need(options, "no_vertical_wall")
    _, bit, root, poly = max(options, key=lambda x: x[0])
    # No pixels from the uncertain outline in either regression.
    mask = np.zeros((480, 640), "u1")
    cv2.fillConvexPoly(mask, np.rint(poly).astype("i"), 1)
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 3)
    wall = dist > max(CELL/2., .30*dist.max())
    mask.fill(0)
    cv2.fillConvexPoly(mask, cv2.convexHull(np.rint(uv).astype("i")), 1)
    ground = cv2.dilate(mask, np.ones((2*CELL+1,)*2, "u1")) == 0
    return seed[root ^ np.array([0, 1, 6^bit, (6^bit)+1, bit])], ground, wall


@dataclass
class _Plane:
    # d - d_cx = normalized_ray dot coeff. Covariance is in px^2.
    coeff: np.ndarray
    cov: np.ndarray


def _plane(shot, mask, name, *, ground_hint=None, up=None):
    """Robust affine disparity regression, with untouched spatial witnesses."""
    floor = up is None
    skip = 3 if floor else 1
    y, x = np.nonzero((mask & shot.valid)[::skip, ::skip])
    x, y = x*skip, y*skip
    rays = panels.rays(np.c_[x, y], shot.cam)
    d = shot.d[y, x]
    if floor:
        # Only nominate likely ground. The coefficients below are not tied
        # to the camera height or tilt from the initial fit.
        use = np.abs(d-rays@ground_hint) < .75
        x, y, rays, d = x[use], y[use], rays[use], d[use]
    basis = np.eye(3) if floor else panels.tangent(up)
    cells = y//CELL*64 + x//CELL
    learn = (y//CELL + x//CELL) % 2 == shot.parity
    n = 20 if floor else 5
    need(all(len(np.unique(cells[k])) >= n for k in (learn, ~learn)), name+"_coverage")
    if floor:
        for k in (learn, ~learn):
            need(np.ptp(x[k]) > .42*640 and np.ptp(y[k]) > .19*480, "ground_span")
    r, z = rays[learn]@basis, d[learn]
    index = cells[learn]
    weights = 1./np.bincount(index)[index]
    w = weights
    for _ in range(6):
        normal = (r.T*w)@r
        need(np.linalg.cond(normal) < 1.e5, name+"_singular")
        p = np.linalg.solve(normal, (r.T*w)@z)
        error = r@p-z
        noise = max(1./64., 1.4826*float(np.median(abs(error))))
        w = weights/(1.+(error/(2.5*noise))**2)**2
    coeff = basis@p
    err = abs(rays@coeff-d)
    held = (~learn) & (err <= NATIVE)
    need(w.sum() >= .6*n and noise < NATIVE and np.median(err[~learn]) < NATIVE
         and len(np.unique(cells[held])) >= n, name+"_heldout")
    if floor:
        need(x[held].min() < shot.wall_left and x[held].max() > shot.wall_right, "one_sided_floor")
    shot.info[name] = dict(held_cells=len(np.unique(cells[held])),
                           mad_px=noise, held_px=float(np.median(err[~learn])))
    return _Plane(coeff, noise**2*basis@np.linalg.inv(normal)@basis.T)


@dataclass
class _Half:
    cam: dict
    eyes: tuple
    d: np.ndarray
    valid: np.ndarray
    parity: int
    wall_left: float
    wall_right: float
    info: dict


def _half(initial, frames, cam, parity, wall, info):
    """Use each temporal half's own masks, including on discordant pixels."""
    ev = initial.evidence
    batch = frames[4*parity:4*parity+4]
    eyes = tuple(sum(f[k].astype("f") for f in batch)*.25 for k in ("left", "right"))
    q = ev.med[parity+1]
    valid = ev.pairs[parity+1] & (q > 0) & (q < 6144) & (q > cam["d_cx"]*64.)
    # Require two actual, matching strong FPGA samples from these frames.
    votes = np.zeros_like(q, "u1")
    for f in batch:
        code = f["disp_q"]
        votes += (((f["conf"] & 0xd2) == 0xc2) & (code > 0) & (code < 6144)
                  & (np.abs(code.astype("i")-q) <= 16))
    valid &= votes >= 2
    x = np.nonzero(wall)[1]
    need(len(x) > 0, "wall_too_narrow")
    return _Half(cam, eyes, q.astype("f")/64.-cam["d_cx"], valid, parity,
                 float(np.min(x)), float(np.max(x)), info)


def _normal(points, outward, cam):
    """Signed *normal* image speed in px/mm. Foreshortening matters."""
    uv = panels.project(points, cam)
    tangent = panels.unit(uv[-1]-uv[0])
    normal = tangent[[1, 0]]*[1., -1.]
    velocity = (np.array([cam["fx"], cam["fy"]])*outward[:2] -
                (uv-[cam["cx"], cam["cy"]])*outward[2])/points[:, 2:]
    speed = velocity@normal
    if np.median(speed) < 0.:
        normal, speed = -normal, -speed
    need(speed.min() > 0. and np.linalg.norm(uv[-1]-uv[0]) >= 2*CELL, "unresolved_line")
    return uv, normal, float(np.median(speed))


def _transfer(shot, uv, own, other, use):
    """Veto when a textured strip actually transfers as the wrong surface.

    Only the two physically fixed homographies are evaluated. No horizontal
    matching search. Untextured strips cannot supply an optical vote.
    """
    if use.sum() < 8:
        return 0
    xy = uv[use, None, :] + np.arange(-2., 3.)[:, None]*[1., 0.]
    rays = panels.rays(xy.reshape(-1, 2), shot.cam).reshape(*xy.shape[:2], 3)
    left = lines.sample(shot.eyes[0], xy)
    left -= left.mean(axis=1, keepdims=True)
    errors = []
    for plane in (own, other):
        right_xy = xy.copy()
        right_xy[..., 0] -= rays@plane + shot.cam["d_cx"]
        right = lines.sample(shot.eyes[1], right_xy)
        right -= right.mean(axis=1, keepdims=True)
        errors.append(np.mean(abs(left-right), axis=1))
    active = np.ptp(left, axis=1) >= 12.
    need(active.sum() < 8 or np.median((errors[0]-errors[1])[active]) <= 3.,
         "wrong_surface_transfer")
    return int(active.sum())


def _crossing(shot, points, outward, inside, outside=None, optical=False):
    """Independent ray checks on both sides. Never vote using interpolated Q6."""
    cam = shot.cam
    uv, normal, _ = _normal(points, outward, cam)
    ok = np.ones(len(uv), bool)
    textured = 0
    for sign, plane, rival in ((-1, inside, outside), (1, outside, inside)):
        probes = uv[:, None, :] + sign*normal*np.array([6., 9., 12., 15.])[:, None]
        x, y = np.rint(probes).astype(int).transpose(2, 0, 1)
        view = (x > 3) & (x < 636) & (y > 3) & (y < 476)
        x, y = x.clip(0, 639), y.clip(0, 479)
        ray = panels.rays(np.c_[x.ravel(), y.ravel()], cam).reshape(*x.shape, 3)
        d = shot.d[y, x]
        valid = view & shot.valid[y, x] & (x-d-cam["d_cx"] > 3.)
        if plane is None:
            # Outside a convex surface the return must be farther than
            # the continuation of that plane. Unknown does not mean empty.
            vote = valid & (d < ray@rival-NATIVE)
        else:
            delta = abs(d-ray@plane)
            vote = valid & (delta < NATIVE)
            if rival is not None:
                vote &= (delta + .10 < abs(d-ray@rival))
                if optical:
                    textured += _transfer(shot, np.stack((x,y), axis=2), plane, rival, vote)
        ok &= vote.any(axis=1)
    need(ok.sum() >= .35*len(uv) and np.ptp(np.flatnonzero(ok)) >= .5*(len(uv)-1),
         "no_two_sided_support")
    return int(ok.sum()), textured


def _rim(shot, name, origins, direction, nominal, span, donor, other=None):
    """Measure a metric support coordinate from a family of projected lines.

    The sweep has a pixel sampling step, a physical axis, and no preference
    for the original distance. Reject competing edges with native support.
    """
    nominal_points = origins+nominal*direction
    _, _, speed = _normal(nominal_points, direction, shot.cam)
    need(span*speed > CELL, name+"_foreshortened")
    step = .40/speed
    half = min(160, int(np.ceil(max(CELL, .45*span*speed)/.40)))
    values = nominal+np.arange(-half, half+1)*step
    scan = origins[None, :, :]+values[:, None, None]*direction
    inside = (scan[..., 2] > 0.).all(axis=1)
    need(inside[half], name+"_behind")
    scan[~inside] = nominal_points
    responses = []
    for eye, image in enumerate(shot.eyes):
        xy = panels.project(scan, shot.cam, eye)
        along = xy[:, -1]-xy[:, 0]
        n = along[:, [1, 0]]*[1., -1.]
        n /= np.maximum(1.e-9, np.linalg.norm(n, axis=1, keepdims=True))
        left = lines.sample(image, xy-1.25*n[:, None])
        right = lines.sample(image, xy+1.25*n[:, None])
        active = ((xy[..., 0] >= 3) & (xy[..., 0] < 637)
                  & (xy[..., 1] >= 3) & (xy[..., 1] < 477))
        responses.append(np.where(active & inside[:, None], right-left, 0.))
    # Both eyes must see a persistent, like-polarity transition at the same
    # physical location. A solitary bright print does not supply the edge.
    curves = np.stack(responses)
    pos = np.median(np.min(curves, axis=0), axis=1)
    neg = np.median(np.min(-curves, axis=0), axis=1)
    score = np.maximum(pos, neg)
    peaks = 1+np.flatnonzero((score[1:-1] >= 6.) & (score[1:-1] > score[:-2])
                             & (score[1:-1] >= score[2:]))
    need(len(peaks), name+"_no_optical_edge")
    candidates = []
    for k in peaks[np.argsort(-score[peaks])]:
        if candidates and score[k] < .60*candidates[0][0]:
            break
        if k < 5 or k >= len(values)-5:
            continue
        polarity = 1 if pos[k] >= neg[k] else -1
        individual = np.median(polarity*curves[:, k-5:k+6], axis=2)
        eye_delta = float(np.ptp(np.argmax(individual, axis=1))*.40)
        if eye_delta > 1.21:
            continue
        a, b, c = score[k-1:k+2]
        coordinate = float(values[k]+step*.5*(a-c)/(a-2*b+c))
        proposed = origins+coordinate*direction
        if other is not None and other(coordinate) is None:
            continue
        adjacent = other(coordinate) if other is not None else None
        try:
            votes, _ = _crossing(shot, proposed, direction, donor, adjacent)
        except panels.Rejected:
            continue
        if candidates:
            need(abs(candidates[0][1]-coordinate)*speed < 2., name+"_ambiguous")
        candidates.append((float(b), coordinate, eye_delta, votes))
    need(candidates, name+"_no_crossing")
    contrast, value, difference, support = candidates[0]
    shot.info[name] = dict(contrast_dn=contrast, eye_delta_px=difference, samples=support,
                           px_per_mm=speed)
    return value


def _positions(lo, hi):
    need(hi > lo, "empty_span")
    return np.linspace(lo+.18*(hi-lo), hi-.18*(hi-lo), 31)[:, None]


def _interior(shot, corners):
    """Disjoint surface occupancy veto, including textureless occlusions.

    A robust wall fit can hide a nearer, spatially coherent layer as mere
    outliers. Challenge every visible face on full-footprint pixels, using
    the current half's native returns, including ones not used by the fit.
    """
    cam = shot.cam
    uv = panels.project(corners, cam)
    axes, _ = lines.basis(corners)
    visit = []
    shot.info["interior"] = visit
    for endpoint, k in np.argwhere(lines.facing(corners, cam)):
        bit = lines.BITS[k]
        a, b = lines.BITS[lines.BITS != bit]
        root = endpoint*bit
        poly = uv[root+np.array([0, a, a+b, b])]
        mask = np.zeros_like(shot.valid, "u1")
        cv2.fillConvexPoly(mask, np.rint(poly*32.).astype("i"), 1, shift=5)
        mask = cv2.erode(mask, np.ones((CELL, CELL), "u1"), borderValue=0)
        y, x = np.nonzero(shot.valid & (mask > 0))
        coeff = cam["fx"]*cam["baseline_mm"]*axes[k]/(corners[root]@axes[k])
        residual = shot.d[y, x]-panels.rays(np.c_[x, y], cam)@coeff
        index = (y//CELL)*64+x//CELL
        counts = np.bincount(index, minlength=64*44)
        for sign, reason in ((1, "nearer_layer"), (-1, "continued_background")):
            wrong = np.bincount(index[sign*residual > 2.*NATIVE], minlength=len(counts))
            # A single correlated 11x11 support footprint is not a layer.
            disagree = ((2*wrong > counts) & (wrong >= CELL)).reshape(44, 64)
            _, _, sizes, _ = cv2.connectedComponentsWithStats(disagree.astype("u1"), connectivity=4)
            largest = int(sizes[1:, cv2.CC_STAT_AREA].max(initial=0))
            visit.append(dict(axis=int(k), check=reason, connected_cells=largest))
            need(largest < 4, reason)


def _solve(shot, chart, seed, ground, wall):
    cam = shot.cam
    fb = cam["fx"]*cam["baseline_mm"]
    floor = _plane(shot, ground, "floor", ground_hint=-fb*chart.n/chart.h)
    up = -panels.unit(floor.coeff)
    height = fb/np.linalg.norm(floor.coeff)
    need(up[1] < -.45 and up[2] < 0., "ground_flipped")
    face = _plane(shot, wall, "wall", up=up)
    normal = panels.unit(face.coeff)
    need((seed[4]-seed[0])@normal > 0., "inverted_wall")
    tangent = panels.unit(np.cross(normal, up))
    if (seed[2]-seed[0])@tangent < 0.:
        tangent = -tangent
    # For normalized image rays r, the contact satisfies
    # r.(wall.coeff - floor.coeff) = 0. In space it is base + t*tangent.
    base = -height*up+(fb/np.linalg.norm(face.coeff))*normal
    # Angular nomination only. Transfer it to the newly observed wall.
    rays = seed[:4]/seed[:4, 2:]
    need(np.min(rays@face.coeff) > 0., "unstable_wall")
    proposal = rays*(fb/(rays@face.coeff))[:, None]
    lo, hi = (proposal@tangent).reshape(2, 2).mean(axis=1)
    line = base+_positions(lo, hi)*tangent
    uv = panels.project(line, cam)
    r = panels.rays(uv, cam)
    # The algebraic residual is disparity px. Divide by the actual spatial
    # gradient (disparity px / image px) to bound optical line uncertainty.
    contrast = face.coeff-floor.coeff
    slope = np.linalg.norm(contrast[:2]/[cam["fx"], cam["fy"]])
    cov = face.cov+floor.cov
    variance = np.max(np.sum((r@cov)*r, axis=1))
    need(slope > 0. and variance >= 0., "parallel_disparities")
    sigma = np.sqrt(variance)/slope
    shot.info["contact_sigma_px"] = float(sigma)
    need(sigma < CELL/4., "uncertain_contact")
    counts, textures = _crossing(shot, line, -up, face.coeff, floor.coeff, optical=True)
    shot.info.update(contact_count=counts, textured=textures)

    # Resolve the visible front seam on the wall. A proposed top changes
    # only the virtual roof and must pass its independent native half-window.
    def roof(h):
        return -fb*up/(height-h) if 0. < h < height else None

    guess = float(np.mean((proposal[[1, 3]]-base)@up))
    h = _rim(shot, "lid", line, up, guess, guess, face.coeff, roof)
    column = base+_positions(0., h)*up
    left = -_rim(shot, "side_a", column, -tangent, -lo, hi-lo, face.coeff)
    right = _rim(shot, "side_b", column, tangent, hi, hi-lo, face.coeff)
    front = base+_positions(left, right)*tangent+h*up
    depth_guess = float((seed[4]-seed[0])@normal)
    depth = _rim(shot, "rear", front, normal, depth_guess, depth_guess, roof(h))
    need(depth > 0., "inverted_rear")
    axes = np.array([up, tangent, normal])
    extent = np.array([h, right-left, depth])
    corners = base+left*tangent+(lines.COEFFICIENTS*extent)@axes
    measure.geometry(extent[[1, 2, 0]], corners, cam)
    _interior(shot, corners)
    return corners


def _combine(parts, cam, trace):
    a, b = parts
    pixel = np.linalg.norm(lines.projection(a, cam)-lines.projection(b, cam), axis=2)
    disparity = cam["fx"]*cam["baseline_mm"]*abs(1./a[:, 2]-1./b[:, 2])
    trace.update(half_shift_px=float(pixel.max()), half_disparity_px=float(disparity.max()))
    need(pixel.max() < 1.5 and disparity.max() < NATIVE, "temporal_disagreement")
    # Re-orthogonalize the two measured frames, never return the arithmetic
    # mean of eight independently moved vertices as a rigid object.
    mean = .5*(a+b)
    axes, lengths = lines.basis(mean)
    u, _, vt = np.linalg.svd(axes)
    points = mean.mean(axis=0)+((lines.COEFFICIENTS-.5)*lengths)@(u@vt)
    result = measure.geometry(lengths[[1, 2, 0]], points, cam)
    return dict(result, method="top", experiment="floor_rim")


def predict(initial, frames, cam, trace):
    """Return the independently installed candidate, or {'reason': ...} only."""
    if initial is not None:
        need(trace is not initial.trace, "use_private_diagnostics")
    start = perf_counter()
    try:
        seed, ground, wall = _nominate(initial, frames, cam)
        halves = []
        trace["halves"] = []
        for parity in range(2):
            trace["halves"].append({})
            shot = _half(initial, frames, cam, parity, wall, trace["halves"][-1])
            halves.append(_solve(shot, initial.chart, seed, ground, wall))
        model = _combine(halves, cam, trace)
        trace["geometry_ms"] = 1.e3*(perf_counter()-start)
        # All normal installation vetoes remain binding. Nothing here
        # updates the original state/engine or installs into a live session.
        ev = initial.evidence
        engine = current.Refit(initial.chart, ev.eyes, *ev.observed, model)
        discover_compact.temporal_conflict(ev, engine)
        visibility.check(frames, cam, model)
        solid_evidence.check(model, cam, ev.eyes, ev.observed, refit=engine)
        if initial.trace.get("source") == "measured_compact":
            discover_compact.recheck(model, initial.chart, ev, frames)
        trace["accepted"] = True
        return model
    except measure.NUMERIC as exc:
        trace.update(accepted=False, reason=str(exc)[:72])
        return dict(reason=trace["reason"])
    finally:
        trace["elapsed_ms"] = 1.e3*(perf_counter()-start)
