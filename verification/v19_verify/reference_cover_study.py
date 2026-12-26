"""An offline *contact interval*, never a recovered box or usable dimension.

Called after acquire.cold(frames, cam, trace={}, uprights=False). Use
make_reference(empty_frames, cam) for each empty exposure. Keep identities
and the leave-one-out split in the driver. Pass predict the resulting list,
not a map indexed by item names. Arrays are eight immutable rectified VGA
DTYPE records per exposure. No truth, pose metadata or other capture inputs.

The result describes how far the observed edge may be above (+) or below
(-) the nominated lower edge, in mm along its vertical axis. The current
wall depth and attitude are conditional assumptions. The bounds include
observed transfer dispersion and optical footprint, not a statistical
confidence interval or a substitute for the normal installation checks.
"""
from dataclasses import dataclass
from time import perf_counter

import cv2
import numpy as np

from geometry_v11 import measure, panels
from geometry_v11.joint import lines
from geometry_v11.panels import need
import reference_cover_match as registration
from reference_cover_match import CELL, NATIVE, inside, make_reference, native, transfer


@dataclass(frozen=True)
class _Wall:
    base: np.ndarray          # interior stations on the nominated bottom
    axis: np.ndarray          # vertical, pointing toward roof
    normal: np.ndarray
    t: np.ndarray             # scan stations, mm
    speed: float              # conservative normal velocity px/mm
    end: tuple                # nominated lower vertices


def _nomination(initial, frames, cam):
    need(initial is not None, "no_cold_nomination")
    need(registration.camera(cam) == registration.camera(initial.chart.cam), "other_calibration")
    registration.identity(frames)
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
    axes, sizes = lines.basis(seed)
    need(axes[0]@initial.chart.n > .99, "nonvertical_seed")
    both = lines.projection(seed, cam)
    # Pick the best projected wall before looking at any reference.
    choices = []
    for bound, k in np.argwhere(lines.facing(seed, cam)):
        if k == 0:
            continue
        a = int(bound) << int(k)
        b = a ^ (6 ^ (1 << int(k)))
        area = min(cv2.contourArea(p[[a, a+1, b+1, b]].astype("f")) for p in both)
        choices.append((area, a, b, k))
    need(choices, "no_visible_wall")
    _, a, b, k = max(choices)
    width = min(np.linalg.norm(p[b]-p[a]) for p in both)
    count = min(20, int(width//(CELL+6))-1)
    need(count >= 3, "short_contact")
    # Equal angular spacing in the left view.
    fraction = np.arange(1, count+1)[:, None]/(count+1)
    w = fraction/seed[b, 2]
    alpha = w/(w+(1.-fraction)/seed[a, 2])
    base = seed[a]+alpha*(seed[b]-seed[a])
    axis = axes[0]
    speed = []
    for eye in (0, 1):
        pts = panels.project(base, cam, eye)
        v = panels.project(base+axis, cam, eye)-pts
        n = panels.unit(pts[-1]-pts[0])[[1, 0]]*[-1., 1.]
        speed.extend(abs(v@n))
    low, high = min(speed), max(speed)
    need(low > 0. and low*sizes[0] > 2*CELL, "foreshortened_contact")
    # Neither an 8% regularizer nor a privileged zero-displacement bin.
    width = int(min(60., max(2*CELL, .40*sizes[0]*high)))
    t = np.arange(-width, width+1)/high
    grid = base[:, None, :]+t[:, None]*axis
    need(np.min(grid[..., 2]) > 0., "behind_camera")
    # Projection normal speed scales as Z^-2 for a fixed tangent.
    low *= min(1., float(np.min(base[:, 2:]/grid[..., 2]))**2)
    return _Wall(base, axis, axes[k], t, low, (a, b)), both


def _profile(image, xy):
    """Remove a gain, DC and an illumination ramp along each tangent."""
    p = lines.sample(image, xy)
    mean = np.mean(p, axis=-1)
    t = np.arange(p.shape[-1])-(p.shape[-1]-1)/2
    z = p-mean[..., None]
    z -= (z@t)[..., None]*t/(t@t)
    power = np.linalg.norm(z, axis=-1)
    valid = (np.min(p, axis=-1) > 2.) & (np.max(p, axis=-1) < 253.)
    return mean, power/np.sqrt(len(t)), z/np.maximum(power[..., None], 1.e-6), valid


def _support(xy, match, eye):
    # Confirm that the supposedly empty texture is on the *old floor*.
    # A patch from a distant wall or already occluded floor cannot testify.
    p = transfer(np.linalg.inv(match.old_stereo), xy) if eye else xy
    pos = np.rint(p)
    d = pos[..., 0]-transfer(match.old_stereo, pos)[..., 0]
    q = native(match.reference.q, p)
    valid = inside(p, 2) & (q > 0) & (abs(q/64.-d) < NATIVE)
    return valid.mean(axis=-1) >= .65


def _visibility(image, xy, match, eye):
    """Three states. Missing texture, saturation or ambiguity means unknown."""
    old = match.reference.images[eye]
    past = transfer(match.maps[eye], xy)
    m0, s0, a, v0 = _profile(old, past)
    m1, s1, b, v1 = _profile(image, xy)
    ok = (v0 & v1 & (s0 >= 4.) & inside(past, 4).all(-1)
          & inside(xy, 3).all(-1) & _support(past, match, eye))
    rho = (a*b).sum(-1)
    # A forbidden foreground vote if *any* plausible residual displacement
    # carries the empty texture. Only the unshifted map can prove visibility.
    best = rho.copy()
    for delta in ((0., 1.), (0., -1.), (1., 0.), (-1., 0.)):
        _, _, trial, _ = _profile(old, past+match.uncertainty*np.array(delta))
        best = np.maximum(best, (b*trial).sum(-1))
    seen = ok & (rho >= .80) & (s1 >= 2.)
    # Either distinct measurable current texture, or a bright diffuse patch
    # replacing a formerly textured patch. A dark, clipped, flat region never
    # supplies optical evidence of erasure, even if its depth looks plausible.
    bright = (m1 >= m0) & (s1 < .25*s0)
    erased = ok & (((best < .35) & (s1 >= 3.)) | bright)
    shadow = seen & (m1 < .75*m0)
    return seen, erased & ~seen, shadow


def _layers(cam, chart, wall, grid, q):
    # Discrete left sensor sites only. Q6 must independently establish a
    # floor at one end and a nearer plausible wall at the other end.
    xy = np.rint(panels.project(grid, cam))
    code = native(q, xy)
    valid = inside(xy, CELL) & (code > 0) & (xy[..., 0]-code/64. > CELL)
    rays = panels.rays(xy.reshape(-1, 2), cam).reshape(grid.shape)
    fb = cam["fx"]*cam["baseline_mm"]
    d = code/64.-cam["d_cx"]
    floor = -fb*(rays@chart.n)/chart.h
    dist = wall.normal@wall.base[0]
    need(abs(dist) > 0., "wall_singular")
    face = fb*(rays@wall.normal)/dist
    outside = valid & (abs(d-floor) < NATIVE) & (face < floor-NATIVE)
    inside_wall = valid & (abs(d-face) < 2*NATIVE) & (d > floor+2*NATIVE)
    return outside, inside_wall


def _interval(t, seen, erased, ground, front, margin):
    """One bracket, using transitions supported on adjacent scan lines.

    Require sustained erasure on the wall side and preserved texture on
    the floor side. Unknown lines widen a bracket. Neither dark shadows
    nor the disappearance of Q6 constitutes evidence of an opaque box.
    """
    visible = np.flatnonzero(seen[:-1] & seen[1:])+1
    changes = np.flatnonzero(erased[:-1] & erased[1:])
    if not len(visible) or not len(changes):
        return None
    start = visible[-1]
    candidates = changes[changes > start]
    if not len(candidates):
        return None
    stop = candidates[0]
    if not (ground[:start+1].sum() >= 2 and front[stop:].sum() >= 2):
        return None
    return float(t[start]-margin), float(t[stop]+margin)


def _bracket(wall, cam, match, grid, images, layers, trace):
    margin = (1.5+match.uncertainty)/wall.speed
    views = []
    for eye in (0, 1):
        p = panels.project(grid, cam, eye)
        d = p[-1]-p[0]
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        xy = p[:, :, None, :]+np.arange(-7, 8)[:, None]*d[:, None, :]
        seen, gone, shadow = _visibility(images[eye], xy, match, eye)
        # A short printed stroke may accidentally correlate on two adjacent
        # (PSF-overlapping) scan lines. The independently sampled foreground
        # and floor veto the impossible optical ownership, never add votes.
        seen &= ~layers[1]
        gone &= ~layers[0]
        views.append((seen, gone))
        trace.append(dict(retained=int(seen.sum()), shadow_preserved=int((shadow & seen).sum()),
                          erased=int(gone.sum()), unknown=int((~(seen | gone)).sum())))
    # Each wall station must carry its own bilateral evidence. Disjoint
    # left-only and right-only sightings never combine into one vote.
    rows = []
    for i in range(len(grid)):
        intervals = [_interval(wall.t, a[i], b[i], layers[0][i], layers[1][i], margin)
                     for a, b in views]
        if any(v is None for v in intervals):
            continue
        lo, hi = max(v[0] for v in intervals), min(v[1] for v in intervals)
        if lo >= hi:
            trace[0].update(disagreement_mm=intervals)
        need(lo < hi, "binocular_contact_disagreement")
        rows.append((i, lo, hi))
    return rows


def _combine(parts, wall, trace):
    rows = [{i: (lo, hi) for i, lo, hi in part} for part in parts]
    common = sorted(set(rows[0]) & set(rows[1]))
    trace.update(paired_stations=[len(r) for r in rows], common_stations=len(common))
    need(len(common) >= 3 and np.ptp(common) >= .5*(len(wall.base)-1),
         "insufficient_bilateral_cover")
    intervals = [r[i] for i in common for r in rows]
    low = max(p[0] for p in intervals)
    high = min(p[1] for p in intervals)
    need(low < high, "inconsistent_contact")
    return low, high


def predict(initial, frames, cam, references, trace):
    """Diagnostic only, no dimensions, pose, score, review or publication."""
    if initial is not None:
        need(trace is not initial.trace, "use_private_diagnostics")
    start = perf_counter()
    try:
        wall, footprint = _nomination(initial, frames, cam)
        chart = initial.chart
        foot = [panels.project(wall.base, cam, e) for e in (0, 1)]
        trace.update(registration={}, halves=[])
        match = registration.select(frames, cam, references, chart, footprint, foot,
                                    trace["registration"])
        grid = wall.base[:, None, :]+wall.t[:, None]*wall.axis
        parts = []
        for half in (frames[:4], frames[4:]):
            trace["halves"].append([])
            layers = _layers(cam, chart, wall, grid, registration.codes(half))
            parts.append(_bracket(wall, cam, match, grid, registration.eyes(half),
                                  layers, trace["halves"][-1]))
        low, high = _combine(parts, wall, trace)
        floor = -(chart.h+wall.base@chart.n)/(wall.axis@chart.n)
        # Do not prefer an answer that agrees with the nominated floor.
        return dict(experiment="reference_cover", diagnostic_only=True, edge=list(wall.end),
                    contact_offset_mm=[low, high],
                    floor_offset_mm=[float(floor.min()), float(floor.max())],
                    floor_conflict=bool(low > floor.max() or high < floor.min()),
                    excludes_seed=bool(low > 0. or high < 0.),
                    stations=trace["common_stations"])
    except measure.NUMERIC as exc:
        trace["reason"] = str(exc)[:72]
        return dict(reason=trace["reason"])
    finally:
        trace["elapsed_ms"] = 1.e3*(perf_counter()-start)
