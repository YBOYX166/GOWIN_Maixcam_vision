"""External image gravity for an already measured, isolated cuboid.

Unlike optics.vanishing (all nearly vertical lines) or horizon_fit (box
rims in an existing gravity chart), both eyes estimate a *room* orientation
from rays outside a dilated exclusion region. Either a well-constrained
vertical bundle or two independent orthogonal directions can constrain up.
One horizontal family is insufficient. The layout is only an observation,
never a required Manhattan prior for the box yaw, position, or size.
"""
from dataclasses import dataclass, replace
from itertools import combinations
from types import SimpleNamespace

import cv2
import numpy as np

from geometry_v11 import measure
from geometry_v11.joint import current, lines
from geometry_v11.optics import projective as pg
from geometry_v11.panels import need
from geometry_v11.quality import slabs, visibility, solid_evidence
from geometry_v11.v19 import acquire, refine


def _unit(x):
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return x/np.maximum(n, 1.e-12)


def _angle(a, b):
    return float(np.degrees(np.arccos(np.clip(abs(a@b), 0., 1.))))


def _up(v):
    axis = v if v[1] < 0. else -v
    # The apparatus is mounted roughly level across the baseline, looking
    # forward or downward. Do not choose a horizontal vanishing ray as up.
    if abs(axis[0]) < .23 and axis[1] < -.65 and -.76 < axis[2] < .14:
        return axis
    return None


def _segments(frames, cam, eye, uv, valid):
    """Long straight transitions with a guarded footprint outside the hull."""
    image = sum((frame[("left", "right")[eye]].astype("f") for frame in frames))
    image = np.uint8(np.rint(image/len(frames)))
    ok = np.uint8(valid)
    cv2.fillConvexPoly(ok, cv2.convexHull(np.rint(uv).astype(np.int32)), 0)
    # Hide the box even from CLAHE statistics. Exclude a wider area from
    # accepted segments so no artificial boundary created here gets a vote.
    outside = cv2.erode(ok, np.ones((7, 7), np.uint8))
    need(outside.any(), "no_visible_scene")
    clean = image.copy()
    clean[outside == 0] = int(np.median(image[outside != 0]))
    ok = cv2.erode(ok, np.ones((29, 29), np.uint8), borderType=cv2.BORDER_CONSTANT,
                   borderValue=0)
    # A monotonic local stretch helps pale grouting. Re-measure on original
    # luminance, never on the detector's contrast-enhanced image.
    enhanced = cv2.createCLAHE(clipLimit=2., tileGridSize=(6, 5)).apply(clean)
    detector = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
    detected = detector.detect(enhanced)[0]
    need(detected is not None, "no_scene_lines")
    segments = detected[:, 0].reshape(-1, 2, 2).astype(float)
    length = np.linalg.norm(segments[:, 0]-segments[:, 1], axis=1)
    ids = np.argsort(-length, kind="stable")
    segments = segments[ids[length[ids] >= 34.][:180]]
    need(len(segments) >= 2, "few_scene_lines")
    t = np.linspace(.02, .98, 47)
    pts = segments[:, 0, None]*(1.-t[:, None])+segments[:, 1, None]*t[:, None]
    i, j = np.rint(pts).astype(int).transpose(2, 0, 1)
    # One interior crossing invalidates the entire segment.
    use = (ok[j.clip(0, 479), i.clip(0, 639)] > 0).all(axis=1)
    segments, pts = segments[use], pts[use]
    need(len(segments) >= 2, "no_exterior_lines")
    v = segments[:, 1]-segments[:, 0]
    n = _unit(v[:, ::-1]*[-1., 1.])
    s = np.linspace(-3., 3., 13)
    xy = pts[:, :, None]+n[:, None, None]*s[:, None]
    gray = lines.sample(image.astype("f"), xy)
    contrast = gray[:, :, 4:]-gray[:, :, :-4]
    polarity = np.sign(np.median(contrast[:, :, 4], axis=1))
    response = np.maximum(0., polarity[:, None, None]*contrast)
    valid = response.max(axis=2) > 3.
    center = (response**2@s[2:-2])/np.maximum(.001, np.sum(response**2, axis=2))
    design = np.c_[np.ones(len(t)), t-.5]
    intercept = np.column_stack([np.median(center, axis=1), np.zeros(len(v))])
    for _ in range(4):
        err = center-intercept@design.T
        strength = np.minimum(1., response.max(axis=2)/9.)
        w = strength*valid/np.hypot(1., err/.35)
        jtw = design.T*w[:, None]
        intercept = np.linalg.solve(jtw@design+1.e-7*np.eye(2), jtw@center[..., None])[..., 0]
    rms = np.sqrt(np.sum(w*err**2, axis=1)/np.maximum(1.e-5, w.sum(axis=1)))
    active = (valid.mean(axis=1) >= .65) & (rms <= .6)
    need(active.sum() >= 2, "unconfirmed_scene_lines")
    delta = intercept[:, :1]+intercept[:, 1:]*np.array([-.5, .5])
    return (segments+delta[:, :, None]*n[:, None])[active]


@dataclass(frozen=True)
class _Family:
    v: np.ndarray
    n: int
    support: float
    error_deg: float
    span: float
    score: float
    members: np.ndarray


def _rays(seg, cam, eye):
    principal = np.array([cam["cx"]-eye*cam["d_cx"], cam["cy"]])
    plane = (seg-principal)/np.array([cam["fx"], cam["fy"]])
    rays = np.concatenate([plane, np.ones(plane.shape[:2]+(1,))], axis=2)
    normals = _unit(np.cross(rays[:, 0], rays[:, 1]))
    center = _unit(rays.mean(axis=1))
    length = np.linalg.norm(seg[:, 0]-seg[:, 1], axis=1)
    # A seam with two polarity edges is still one physical line. Remove
    # collinear fragments and near-duplicates before estimating precision.
    order = np.argsort(-length, kind="stable")
    selected = []
    for i in order:
        if not selected or abs(normals[selected]@normals[i]).max() < np.cos(.009):
            selected.append(i)
        if len(selected) == 72:
            break
    return normals[selected], center[selected], length[selected]


def _support(v, n, rays, length):
    # Projective angular residual converted to endpoint pixel error. Directions
    # pointing along the camera ray do not have a well-defined image slope.
    denom = np.sqrt(np.maximum(0., 1.-(rays@v)**2))
    precision = length/np.hypot(.65, .003*length)/np.maximum(.10, denom)
    r = (n@v)*precision
    w = 1./(1.+(r/1.8)**2)**2
    take = (abs(r) < 2.6) & (denom > .055)
    return r, precision, w, take


def _refit(v, n, rays, length):
    for _ in range(5):
        r, inv, w, take = _support(v, n, rays, length)
        if take.sum() < 2:
            return None
        gram = (n.T*(w*inv**2*take))@n
        vals, vec = np.linalg.eigh(gram)
        if vals[1] < 1.:
            return None
        v = vec[:, 0]
    r, inv, w, take = _support(v, n, rays, length)
    if take.sum() < 2 or length[take].sum() < 114.:
        return None
    normal = n[take]
    span = np.sqrt(max(0., 1.-np.min(abs(normal@normal.T))**2))
    if span < .048:
        return None
    gram = (n.T*(w*inv**2*take))@n
    vals = np.linalg.eigvalsh(gram)
    sigma = np.degrees(np.sqrt(max(1., np.mean(r[take]**2))/max(.0001, vals[1])))
    if sigma > 2.:
        return None
    strength = np.minimum(length, 170.)@((take*w)**.5)
    return _Family(v, int(take.sum()), float(length[take].sum()), float(sigma),
                   float(span), float(strength), take)


def _families(seg, cam, eye, info):
    n, rays, length = _rays(seg, cam, eye)
    info["unique"] = len(n)
    need(len(n) >= 3, "few_unique_lines")
    i, j = np.triu_indices(len(n), 1)
    trial = np.cross(n[i], n[j])
    valid = np.linalg.norm(trial, axis=1) >= .048
    trial = _unit(trial[valid])
    need(len(trial), "degenerate_directions")
    # Pre-rank bounded directional hypotheses, not a grid in camera pitch.
    norm = np.sqrt(np.maximum(.01, 1.-(trial@rays.T)**2))
    ratio = trial@n.T*(length/np.hypot(.65, .003*length))/norm
    support = np.maximum(0., 1.-(ratio/2.6)**2)
    score = support @ np.minimum(length, 170.)
    candidates = []
    for k in np.argsort(-score, kind="stable")[:192]:
        if score[k] < 95.:
            break
        if any(abs(trial[k]@q.v) > np.cos(np.radians(.85)) for q in candidates):
            continue
        out = _refit(trial[k], n, rays, length)
        if out is not None and all(_angle(q.v, out.v) > .85 for q in candidates):
            candidates.append(out)
            if len(candidates) >= 22:
                break
    candidates.sort(key=lambda q: q.score, reverse=True)
    info["families"] = len(candidates)
    info["uprights"] = sum(_up(q.v) is not None for q in candidates)
    return candidates


@dataclass(frozen=True)
class Gravity:
    unit: np.ndarray
    sigma_deg: float
    score: float
    kind: str


def _hypotheses(families):
    """Do not infer gravity from arbitrary parallel stripes in the image."""
    for f in families:
        axis = _up(f.v)
        if (axis is not None and f.n >= 4 and f.support >= 280. and f.span >= .20
                and f.error_deg <= 1.):
            yield Gravity(axis, f.error_deg, f.score, "vertical")
    for f, g in combinations(families, 2):
        # A coincidental line through two vanishing points must not be counted
        # toward both independent bundles.
        if min(np.sum(f.members & ~g.members), np.sum(g.members & ~f.members)) < 2:
            continue
        if f.n+g.n < 5 or f.support+g.support < 300.:
            continue
        angle = abs(_angle(f.v, g.v)-90.)
        sigma = np.hypot(f.error_deg, g.error_deg)
        if angle > min(4., 2.5*np.hypot(sigma, .2)):
            continue
        strength = (f.score+g.score)/np.hypot(1., angle/max(.5, 2.*sigma))
        high, other = (_up(f.v), g) if _up(f.v) is not None else (_up(g.v), f)
        if high is None:
            normal = _up(_unit(np.cross(f.v, g.v)))
            if normal is not None:
                yield Gravity(normal, sigma, strength, "horizon")
        else:
            vertical = f if other is g else g
            # Orthogonality corrects one directional component of up, with
            # the correction bounded by the calibrated vertical variance.
            fraction = (vertical.error_deg/sigma)**2
            normal = _unit(high-fraction*(high@other.v)*other.v)
            yield Gravity(normal, vertical.error_deg, strength, "mixed")


def gravity(seg, cam, eye, info):
    families = _families(seg, cam, eye, info)
    votes = sorted(_hypotheses(families), key=lambda vote: vote.score, reverse=True)
    need(votes, "no_room_orientation")
    best = votes[0]
    rival = next((v for v in votes if _angle(v.unit, best.unit) > 2.), None)
    info.update(kind=best.kind, sigma_deg=best.sigma_deg, votes=len(votes))
    if rival:
        info["rival_ratio"] = rival.score/best.score
        need(rival.score < .85*best.score, "competing_room_axes")
    return best


def estimate(frames, cam, maps, base, info):
    """Excluding the entire object is the only dependence on its projection."""
    need(len(frames) == 8 and maps.shape == (480, 640, 2), "sensor_burst")
    values = []
    for eye, (name, subset) in enumerate((("left", frames[:4]), ("right", frames[4:]))):
        report = {}
        info[name] = report
        try:
            seg = _segments(subset, cam, eye, np.asarray(base[name]), maps[:, :, eye] != 0xffffffff)
            report["lines"] = len(seg)
            values.append(gravity(seg, cam, eye, report))
        except measure.NUMERIC as error:
            report["reason"] = str(error)[:70]
    need(len(values) == 2, "no_dual_gravity")
    left, right = values
    delta = _angle(left.unit, right.unit)
    info["angular_split_deg"] = delta
    noise = np.hypot(left.sigma_deg, right.sigma_deg)
    need(delta <= min(1.5, 2.*np.hypot(noise, .2)), "inconsistent_gravity")
    sigma = max(.20, delta*.5, noise*.5)
    info["gravity_uncertainty_deg"] = sigma
    need(sigma <= 1., "imprecise_gravity")
    g = _unit(left.unit+right.unit)
    info["pitch_deg"] = float(np.degrees(np.arcsin(-g[2])))
    return g, sigma


def _apply(frames, cam, base, up, sigma_deg, info):
    # Rebuild evidence only for a genuine exterior direction. The measured
    # floor offset is kept, never inferred from architectural parallelism.
    anchor = acquire.cold(frames, dict(cam), trace={}, uprights=True, temporal_guard=True)
    checked = acquire.reviewed(replace(anchor, trace=dict(anchor.trace)), frames, "refine")
    need(anchor.trace.get("floor_observed", False), "no_metric_support")
    need(np.allclose(checked.proposal["corners"], base["corners"], atol=1.e-7, rtol=0.),
         "different_anchor")
    seed = pg.Pose.read(base["corners"], cam)
    chart, ev = anchor.chart, anchor.evidence
    gap = _angle(up, seed.axes[0])
    info.update(upright_gap_deg=gap, support_gap_deg=_angle(up, chart.n))
    need(gap <= 3. and info["support_gap_deg"] <= 3., "incompatible_support")
    # Retain the independent vertical precision of the original support
    # model. No per-object angle, optical centre, or distance corrections.
    sigma = np.radians(sigma_deg)
    old_sigma = .008
    mix = old_sigma**2/(old_sigma**2+sigma**2)
    fused = _unit((1.-mix)*seed.axes[0]+mix*up)
    updated = pg.Pose(seed.center, slabs.level(seed.axes, fused), seed.side, cam)
    guard = slabs.preparation(chart, ev.eyes, *ev.observed, anchor.proposal, photometry=False)
    system = SimpleNamespace(chart=chart, seed=updated, data=guard.data, before=guard.before)
    # Leave box yaw free. Floor tile direction is never the box direction.
    pose, _ = refine._fit(system, ev.eyes)
    old = [refine._cost(guard, p) for p in (guard.seed, seed)]
    info["objective"] = [*old, refine._cost(guard, pose)]
    info["after_gap_deg"] = _angle(pose.axes[0], up)
    info["turn_deg"] = _angle(seed.axes[1], pose.axes[1])
    info["relative_span_change_pct"] = (100.*(pose.side/seed.side-1.)).tolist()
    need(info["after_gap_deg"] < gap, "no_gravity_gain")
    need(np.array_equal(lines.facing(seed.points(), cam), lines.facing(pose.points(), cam)),
         "newly_hidden_face")
    before = float(np.median(abs(guard.data.error(guard.seed.points(), cam))))
    model, _ = refine._admit(guard, pose, checked.proposal, dict(before=before, objective=old))
    if checked.zones is not None:
        checked.zones.disjoint(model)
    engine = current.Refit(chart, ev.eyes, *ev.observed, model)
    visibility.check(frames, cam, model)
    solid_evidence.check(model, cam, ev.eyes, ev.observed, refit=engine)
    acquire.half_check({}, ev, engine, review=True)
    return measure.geometry(model["dims"], model["corners"], cam, model["xyz"])


def solve(frames, cam, maps, base):
    info = {}
    try:
        need("dims" in base, "no_box_exclusion")
        up, sigma = estimate(frames, cam, maps, base, info)
        return _apply(frames, cam, base, up, sigma, info), info
    except measure.NUMERIC as error:
        return {"reason": str(error)[:88] or "gravity_rejected"}, info
