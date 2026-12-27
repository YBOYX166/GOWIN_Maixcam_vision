"""Experimental partial-view multi-pose metrology, with no filename or label input.

Acquire at least two complete poses that observe an adjacent wall. The next
pose can have only one face with usable Q6 if the other outline is still
optically supported. Appearance does not distinguish identical printed SKUs.
An unattended workspace must not publish without continuity of the same item.
"""
from collections import Counter
from dataclasses import replace
from dataclasses import dataclass
from itertools import combinations
from time import perf_counter
import zlib

import numpy as np

from udp_contest_v9 import DTYPE
from .. import burst, measure, panels
from ..joint import lines
from ..optics import support
from ..panels import need
from ..quality import solid_evidence, visibility
from ..v19 import burst_fast, refine
from . import hd_evidence, hd_probe, partial_fit as fit, partial_match as match


@dataclass(frozen=True, repr=False)
class Anchor(match.Private):
    eyes: frozenset
    views: tuple


def _observe(frames, camera):
    need(len(frames) == 8 and all(type(f) is np.ndarray and f.dtype == DTYPE and
         f.shape == frames[0].shape and f.flags.c_contiguous and not f.flags.writeable
         for f in frames), "invalid_exposures")
    h, w = frames[0].shape
    if (h, w) == hd_probe.VGA and "width" not in camera and "height" not in camera:
        camera = dict(camera, width=w, height=h)
    cam = hd_probe.camera(camera)
    need((cam["width"], cam["height"]) == (w, h), "calibration_mismatch")
    keys = frozenset((side, zlib.crc32(f[side].tobytes()))
                     for f in frames for side in ("raw_left", "raw_right"))
    need(len(keys) == 16, "repeated_eye")
    if (h, w) == hd_probe.HD:
        hd_evidence.validate(frames)
        ev = hd_evidence.evidence(frames, {})
        chart, _ = hd_evidence.floor(ev, cam)
    else:
        moving = burst.check([(f["raw_left"].copy(), f["raw_right"].copy()) for f in frames])
        need(moving <= 1., "moving_target")
        ev = burst_fast.evidence(frames)
        chart, _ = support.fit(ev, cam, moving)
    return keys, ev, chart


def enroll(frames, camera, model):
    """Build an opaque RAM-only set of physical observations, not a size table."""
    keys, ev, chart = _observe(frames, camera)
    cam = chart.cam
    shape = hd_probe.geometry(model, cam)
    visibility.check(frames, cam, shape)
    solid_evidence.outside(shape, cam, ev.observed)
    images = match.eyes(frames)
    views = []
    for mark, corners in match.canonical(images, np.asarray(shape["corners"]), cam):
        try:
            evidence = fit.observe(chart, ev, corners, query=False)
            fit.check(evidence, corners)
            views.append((mark, evidence))
        except measure.NUMERIC:
            continue
    return Anchor(keys, tuple(views))


def _compatible(existing, other, cam):
    # Each registration has to nominate the same visible patch. We cannot
    # accept the closest-looking object to resolve a physically different one.
    a, b = (row[1].points for row in (existing, other))
    ca, cb = (lines.projection(v[:4], cam) for v in (a, b))
    size = np.linalg.norm(np.ptp(ca, axis=1), axis=1).mean()
    centre = np.linalg.norm(ca.mean(1) - cb.mean(1), axis=1).max()
    need(centre <= max(4., .08 * size) and abs(a[:4, 2].mean() / b[:4, 2].mean() - 1.) < .06,
         "competing_observations")
    # Two visually identical products with different physical sizes should
    # veto one another, never be selected using the requested dimensions.
    need(max(abs(np.log(existing[3].init / other[3].init))) < np.log(1.12),
         "inconsistent_gallery_scale")


def _matches(gallery, query_keys, chart, ev, images, audit):
    anchors = list(match.surfaces(ev, chart))
    audit.update(planes=len(anchors), checks=0, rejections={})
    rejected = Counter()
    choices = []
    for slot, enrollment in enumerate(gallery):
        need(isinstance(enrollment, Anchor), "invalid_gallery")
        need(enrollment.eyes.isdisjoint(query_keys), "replayed_query")
        accepted = []
        for plane in anchors:
            for mark, evidence in enrollment.views:
                audit["checks"] += 1
                try:
                    hit = match.align(mark, plane, images, chart.cam)
                    accepted.append((slot, hit, mark, evidence))
                except measure.NUMERIC as exc:
                    rejected[str(exc)[:72]] += 1
        if accepted:
            selected = max(accepted, key=lambda r: r[1].score)
            for alt in accepted:
                _compatible(selected, alt, chart.cam)
            choices.append(selected)
    audit["rejections"] = dict(rejected)
    audit["matches"] = len(choices)
    need(len(choices) >= 2, "insufficient_reciprocal_views")
    for a, b in combinations(choices, 2):
        need(gallery[a[0]].eyes.isdisjoint(gallery[b[0]].eyes), "duplicated_witness")
        _compatible(a, b, chart.cam)
        for field_a, field_b in zip(a[2].fields, b[2].fields, strict=True):
            need(match.ncc(field_a[match.INNER], field_b[match.INNER]) > .5,
                 "contradictory_artwork")
    return sorted(choices, key=lambda r: -r[1].score)


def _held_rim(eyes, points, cam):
    """A third-span optical challenge omitted from the current-view fit."""
    projection = lines.projection(points, cam)
    candidates = []
    for method, args in ((lines.extract, (4.,)), (refine._ridges, ())):
        try:
            group = method(eyes, points, cam, *args)
        except measure.NUMERIC:
            continue
        delta = group.distance(projection)
        for a, b in np.unique(group.edges, axis=0):
            if a < 4 or b < 4:
                continue
            # The same blurred transition cannot serve as both a front
            # fold and the independent far rim.
            step = projection[:, b] - projection[:, a]
            normal = step[:, [1, 0]] * [-1., 1.]
            normal /= np.maximum(np.linalg.norm(step, axis=1, keepdims=True), 1.e-6)
            separation = np.einsum("ijk,ik->ij", projection[:, [a ^ 4, b ^ 4]]
                                   - projection[:, a, None], normal)
            if min(abs(separation.ravel())) < 4. or separation.min() * separation.max() <= 0.:
                continue
            use = (group.edges[:, 0] == a) & (group.edges[:, 1] == b)
            if use.sum() < 8:
                continue
            p, step = projection[:, a], projection[:, b] - projection[:, a]
            frac = np.einsum("ijk,ik->ij", group.target[:, use] - p[:, None], step)
            frac /= np.maximum(1., np.einsum("ij,ij->i", step, step)[:, None])
            residual = float(np.median(abs(delta[:, use]), axis=1).max())
            if np.ptp(frac, axis=1).min() >= .4 and residual < 1.5:
                candidates.append(dict(edge=[int(a), int(b)], samples=int(use.sum()), error_px=residual))
    need(candidates, "no_independent_rear_rim")
    return min(candidates, key=lambda r: r["error_px"])


def _directions(points, cam):
    """A face of the same angular width may recede to the left OR right.

    Reflect the starting normal around the sightline, matching the mean
    front projection. Current Q6 and the unused rear edge must disambiguate.
    """
    yield "direct", points
    axes, size = lines.basis(points)
    up = axes[0]
    foot = points[[0, 2]].mean(0)
    sight = panels.unit(foot - up * (foot @ up))
    inward = 2. * (axes[2] @ sight) * sight - axes[2]
    if inward @ axes[2] > np.cos(np.deg2rad(6.)):
        return
    alternative = np.stack([up, np.cross(inward, up), inward])
    other = foot + (fit.COEFF * size) @ alternative
    uv = lines.projection(points[:4], cam) - lines.projection(other[:4], cam)
    other[:, :2] += uv.mean((0, 1)) * foot[2] / [cam["fx"], cam["fy"]]
    yield "reflected", other


def _rim_trial(frames, ev, views, points, first_rim):
    """Offline ablation only. Fit the measured rear edge on one half and
    test its optical prediction on the other, without selecting by labels.
    """
    cam = views[0].chart.cam
    def mean(group):
        return tuple(np.rint(np.mean([f[name] for f in group], axis=0)).astype("u1")
                     for name in ("left", "right"))
    training, challenge = mean(frames[:4]), mean(frames[4:])
    need(_held_rim(training, points[0], cam)["edge"] == first_rim["edge"],
         "unstable_rim")
    bands = fit._optics(training, points[0], cam, query=False)
    axes, size = lines.basis(points[0])
    obs = replace(views[0], axes=axes, init=size, origin=points[0][[0, 2]].mean(0),
                  edges=bands, measured_rim=True)
    items = [obs, *views[1:]]
    adjusted, details = fit.solve(items)
    opposed, _ = fit.solve(items, perturb=1.04)
    sensitivity = float(max(abs(lines.basis(adjusted[0])[1] / lines.basis(opposed[0])[1] - 1.)))
    need(sensitivity <= .002, "unstable_rim_extent")
    checks = [fit.check(v, p) for v, p in zip(items, adjusted, strict=True)]
    answer = checks[0][0]
    moved = lines.projection(adjusted[0], cam) - lines.projection(points[0], cam)
    need(np.linalg.norm(moved, axis=2).max() <= 3., "unstable_rim_update")
    need(details["hidden_information_fraction"][0] > 0., "no_rim_leverage")
    held = _held_rim(challenge, adjusted[0], cam)
    need(held["edge"] == first_rim["edge"], "unverified_rim")
    hd_probe.geometry(answer, cam)
    visibility.check(frames, cam, answer)
    solid_evidence.outside(answer, cam, ev.observed)
    return dict(box=answer, fit=details, held=held, sensitivity=sensitivity, publishable=False)


def _solve(frames, chart, ev, images, candidates, seed, ablation):
    query = fit.observe(chart, ev, seed, query=True)
    views = [query] + [c[3] for c in candidates]
    active = list(candidates)
    trace = {}
    points, trace["fit"] = fit.solve(views)
    # Reject temporal disagreement outright. A *single* source whose
    # optical window lost the object may be retired before retrying the
    # physical solve, without a search over subsets or using any label.
    fit.check(query, points[0])
    failed = []
    for i in range(1, len(views)):
        try:
            fit.check(views[i], points[i])
        except measure.NUMERIC as exc:
            if str(exc) not in ("outside_capture_basin", "new_edges_unexplained"):
                raise
            failed.append((i, str(exc)))
    if failed:
        need(len(views) >= 4 and len(failed) == 1 and failed[0][0] != 1, "conflicting_witnesses")
        i, reason = failed[0]
        del views[i]
        slot = active.pop(i - 1)[0]
        trace["retired"] = dict(slot=slot, reason=reason)
        points, trace["fit"] = fit.solve(views)
    need(any(abs(a[3].axes[2] @ b[3].axes[2]) < np.cos(np.deg2rad(8.)) or
             abs(np.log(a[3].origin[2] / b[3].origin[2])) > np.log(1.15)
             for a, b in combinations(active, 2)), "repeated_viewpoint")
    other, _ = fit.solve(views, perturb=1.04)
    sensitivity = float(max(abs(lines.basis(points[0])[1] / lines.basis(other[0])[1] - 1.)))
    trace["initial_depth_sensitivity"] = sensitivity
    need(sensitivity <= .002, "initial_depth_dependence")
    checks = [fit.check(v, p) for v, p in zip(views, points, strict=True)]
    answer = checks[0][0]
    trace["views"] = [detail for _, detail in checks]
    trace["support"] = [slot for slot, *_ in active]
    trace["reciprocal"] = [dict(left=m.left, right=m.right, reverse=m.reciprocal)
                           for _, m, _, _ in active]
    hd_probe.geometry(answer, chart.cam)
    visibility.check(frames, chart.cam, answer)
    solid_evidence.outside(answer, chart.cam, ev.observed)
    trace["held_rim"] = _held_rim(ev.eyes, points[0], chart.cam)
    uv = lines.projection(points[0][[1, 3, 2, 0]], chart.cam)
    fields = [match._field(image, quad, np.array([0, 0]))[match.INNER]
              for image, quad in zip(images, uv, strict=True)]
    quality = [match.ncc(out, template[match.INNER]) for _, _, mark, _ in active
               for out, template in zip(fields, mark.fields, strict=True)]
    need(min(quality) > .55, "unconfirmed_final_print")
    trace["final_texture_min"] = min(quality)
    if ablation:
        try:
            trace["rim_trial"] = _rim_trial(frames, ev, views, points, trace["held_rim"])
        except measure.NUMERIC as exc:
            trace["rim_trial"] = dict(reason=str(exc)[:72], publishable=False)
    return answer, trace


def reconstruct(frames, camera, gallery, *, same_item=False, ablation=False):
    """Return a multi-pose *candidate* and its evidence for an unresolved pose.

    Set same_item=True only when the caller independently binds a continuous
    session. In offline research, keep this False and treat a returned model
    as a non-publishable association hypothesis.
    """
    start = perf_counter()
    audit = dict(solver="partial_v20", publishable=False, accuracy_verified=False,
                 identity_confirmed=same_item is True)
    try:
        keys, ev, chart = _observe(frames, camera)
        images = match.eyes(frames)
        candidates = _matches(gallery, keys, chart, ev, images, audit)
        results = []
        audit["directions"] = {}
        for name, seed in _directions(candidates[0][1].points, chart.cam):
            try:
                model, trace = _solve(frames, chart, ev, images, candidates, seed, ablation)
                results.append((model, trace))
                audit["directions"][name] = "ok"
            except measure.NUMERIC as exc:
                audit["directions"][name] = str(exc)[:72]
        need(results, "no_supported_direction")
        need(len(results) == 1, "ambiguous_wall_direction")
        answer, trace = results[0]
        audit.update(trace, reason="ok", publishable=same_item is True)
        return dict(answer, method="partial_bundle", publishable=same_item is True), audit
    except measure.NUMERIC as exc:
        audit["reason"] = str(exc)[:96] or "no_observation"
        return None, audit
    finally:
        audit["elapsed_ms"] = 1000. * (perf_counter() - start)
