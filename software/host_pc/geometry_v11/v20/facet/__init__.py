"""Offline autonomous planar-facet starts from eight HD Q6 exposures."""
from collections import Counter
from itertools import combinations
import re

import numpy as np

from ... import measure
from ...panels import need
from .. import hd_probe, wire
from ..perimeter import scene, solve

from . import surface, corners, hinge, vertical


def failure(exc):
    reason = str(exc)
    return reason if re.fullmatch("[a-z][a-z0-9_]{1,64}", reason) else "numeric_failure"


def nominate(frames, cam, detail):
    cam = hd_probe.camera(cam, require_hd=True)
    need(len(frames) == 11 and all(f.dtype == wire.DTYPE and
         f.shape == hd_probe.HD and not f.flags.writeable for f in frames), "need_8_plus_3")
    need(not any(np.shares_memory(a, b) for a, b in combinations(frames, 2)), "aliased_frames")
    view = surface.View(frames[:8], cam)
    large = []
    patches = surface.planes(view, large)
    folded = list(hinge.candidates(view, large))
    detail.update(planes=len(patches), hinges=len(folded))
    proposals, rejected = corners.collect(view, patches, folded)
    guided = []
    try:
        normal = vertical.orientation(large)
        for ids in hinge.isolated(view, large):
            try:
                guided.append(vertical.solve(view, ids, normal))
            except measure.NUMERIC as exc:
                rejected.append(failure(exc))
    except measure.NUMERIC as exc:
        rejected.append(failure(exc))
    detail["directed"] = len(guided)
    proposals = sorted(proposals+guided, key=lambda p: -p.score)
    detail.update(candidates=len(proposals), proposal_refusals=dict(Counter(rejected)))
    need(proposals, "no_physical_corner")
    winners = []
    for original in proposals:
        item = corners.roof(view, original)
        model = dict(corners=item.pose.points(), method=item.method)
        valid = hd_probe.check_q6(view.raw, view.valid, cam, model)
        if valid["ok"]:
            winners.append((original, item))
    detail["supported"] = len(winners)
    need(winners, "no_supported_solid")
    original, first = winners[0]
    for _, other in winners[1:]:
        if other.score < .8*first.score:
            break
        one, two = first.pose, other.pose
        sizes = abs(np.log(np.sort(one.side)/np.sort(two.side)))
        need(max(sizes) < .1 and np.linalg.norm(one.center-two.center) < .03*one.center[2],
             "multiple_solids")
    detail.update(method=first.method, plane_median_px=first.residual,
                  directed_selected=any(item is original for item in guided))
    return view, first


def release(view, start, frames, polished):
    pose = start.pose
    if polished:
        view.eyes = tuple(scene.mean(frames[:8], name) for name in ("left", "right"))
        pose, _ = solve.refine(view, pose, "free")
        pose = corners.roof(view, corners.Candidate(pose, start.method,
                                                    start.score, start.residual)).pose
    # The final three frames are vetoes, never proposal ranking evidence.
    model = dict(corners=pose.points(), method=start.method)
    status = hd_probe.check_q6(view.raw, view.valid, view.cam, model)
    need(status["ok"], status["reason"])
    return solve.checked(pose, frames[8:], start.method)


def _run(frames, cam, arms):
    detail = {}
    try:
        view, first = nominate(frames, cam, detail)
    except measure.NUMERIC as exc:
        return {k: dict(model=None, reason=failure(exc), detail=detail) for k in arms}
    output = {}
    for k in arms:
        try:
            model = release(view, first, frames, k == "polish")
            output[k] = dict(model=model, reason="ok", detail=detail)
        except measure.NUMERIC as exc:
            output[k] = dict(model=None, reason=failure(exc), detail=detail)
    return output


def acquire(frames, cam):
    """Q6-only. The caller authenticates the camera and exposure chronology."""
    return _run(frames, cam, ("native",))["native"]


def evaluate(frames, cam):
    """Additional optical contour comparison. No fallback between arms."""
    return _run(frames, cam, ("native", "polish"))
