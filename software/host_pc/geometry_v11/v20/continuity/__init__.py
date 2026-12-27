"""Offline negative check for faceprint output. Never an identity credential."""
from itertools import combinations
from collections import Counter

import cv2
import numpy as np

from . import borders, dual, phase
from .borders import need


def _status(state, reason, **checks):
    return dict(status=state, reason=reason, additional_veto=state != "compatible",
                identity_verified=False, requires_external_witness=True,
                diagnostic_only=True, accuracy_verified=False, **checks)


def _input(cam, eyes):
    w, h = cam["width"], cam["height"]
    need((w, h) == (1280, 720), "native_hd_only")
    fx, fy, b, x, y, dx = [float(cam[k]) for k in
        ("fx", "fy", "baseline_mm", "cx", "cy", "d_cx")]
    need(np.isfinite([fx, fy, b, x, y, dx]).all() and min(fx, fy, b) > 0. and
         0. <= x < w and 0. <= x-dx < w and 0. <= y < h, "invalid_camera")
    need(eyes is not None and len(eyes) == 3, "three_checks_required")
    flat = [img for pair in eyes for img in pair]
    need(all(len(pair) == 2 for pair in eyes) and all(
        isinstance(k, np.ndarray) and k.shape == (h, w) and k.dtype == np.uint8
        for k in flat), "expected_check_eyes")
    need(not any(np.shares_memory(a, b) or np.array_equal(a, b)
                 for a, b in combinations(flat, 2)), "aliased_checks")


def check(seeds, cam, eyes):
    """Local geometry veto. seeds are independent models, not merged vertices."""
    _input(cam, eyes)
    need(len(seeds) == 3, "missing_independent_seeds")
    views, refusals = {}, []
    for i, box in enumerate(seeds):
        try:
            views[i] = borders.estimate(box, cam, eyes[i])
        except borders.Unobservable as exc:
            refusals.append(str(exc))
    summary = dict(observable=len(views), refusals=dict(Counter(refusals)))
    if len(views) < 2:
        return _status("unresolved", "insufficient_borders", **summary)
    value = np.stack([item.value for item in views.values()])
    guard = np.stack([item.guard for item in views.values()])
    summary.update(min_stereo_edges=min(item.supported for item in views.values()),
                   worst_residual_px=round(max(item.residual for item in views.values()), 4),
                   log_guard_max={k: round(float(r), 6) for k, r in
                                  zip(borders.TESTS, guard.max(0), strict=True)})
    if np.min(value[:, 3]-guard[:, 3]) <= 0.:
        return _status("unresolved", "axis_ambiguity", **summary)
    gap = (value-guard).max(0)-(value+guard).min(0)
    conflicts = {k: round(float(v), 6) for k, v in zip(borders.TESTS, gap, strict=True) if v > 0.}
    if conflicts:
        return _status("conflict", "metric_disagreement", log_gap=conflicts, **summary)
    if len(views) < 3:
        return _status("unresolved", "incomplete_borders", **summary)
    # Even a factor of two could fit within a single visit's interval.
    if np.max(guard) >= .5*np.log(2.):
        return _status("unresolved", "unobserved_scale", **summary)
    try:
        ratio = dual.challenge(list(views.values()), cam)
    except borders.Unobservable as exc:
        return _status("unresolved", str(exc), **summary)
    summary["dual_witness"] = {k: round(x, 5) for k, x in ratio.items()}
    if max(ratio.values()) > 1.25:
        return _status("conflict", "shape_disagreement", **summary)
    # Fixed-pivot incompatibility alone cannot establish a changed item.
    fixed = dual.challenge(list(views.values()), cam, fixed=True)
    summary["pivot_witness"] = {k: round(x, 5) for k, x in fixed.items()}
    if max(fixed.values()) > 1.25:
        return _status("unresolved", "pivot_or_shape_disagreement", **summary)
    contacts, spanning = phase.links(views, cam, eyes)
    counts = Counter(k[-1] for k in contacts)
    summary.update(appearance=dict(counts))
    if counts["repeat"]:
        return _status("unresolved", "repeated_pattern", **summary)
    if counts["unlinked"]:
        return _status("unresolved", "contradictory_print", **summary)
    if not spanning:
        return _status("unresolved", "unobserved_print", **summary)
    return _status("compatible", "visible_faces_consistent_only", **summary)


def inspect(result, cam, *, eyes=None):
    """Additional veto only. Caller must preserve all existing identity gates.

    Pass the original faceprint.estimate result and the three check halves
    from faceprint.average([s[4:8] for s in shots]). These checks share data
    with the original experiment. The function neither acquires nor stores
    any image and does not consume fitted multi-view dimensions.
    """
    try:
        if result.get("accepted") is not True:
            return _status("unresolved", "upstream_refused")
        need(isinstance(result.get("detail"), dict) and "seeds" not in result["detail"],
             "ambiguous_seed_source")
        raw = result["seeds"]
        need(len(raw) == len(result["views"]) == 3 and
             all(item["reason"] == "ok" and item["model"] is not None for item in raw),
             "missing_independent_seeds")
        return check([item["model"] for item in raw], cam, eyes)
    except borders.Unobservable as exc:
        return _status("unresolved", str(exc))
    except (AttributeError, ValueError, IndexError, KeyError, TypeError, cv2.error,
            np.linalg.LinAlgError, FloatingPointError, OverflowError):
        return _status("unresolved", "invalid_check_input")
