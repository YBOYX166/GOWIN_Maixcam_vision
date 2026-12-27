"""Raw-sensor edge photometry for diagnostic HD acquisitions.

Callers bind the grid digest, camera and session before entering this module.
Use only sealed synthetic or operator-confirmed development evidence.
"""
from collections import Counter
from itertools import combinations
import numpy as np

from ... import measure
from ...joint import lines
from ...panels import need
from .. import continuity, faceprint, hd_evidence, hd_probe, translation, turnset, upright
from . import model, optical, strips, vertical
from .warp import Map


class Bound:
    """Adapter for the existing upright and translation evaluators."""
    def __init__(self, grid):
        need(isinstance(grid, Map), "bound_warp32_required")
        self.grid = grid

    def acquire(self, visit, cam):
        return acquire(visit, cam, grid=self.grid)

    def estimate(self, shots, cam, *, confirmed, fixed=False, same_support=False):
        return estimate(shots, cam, grid=self.grid, confirmed=confirmed, fixed=fixed,
                        same_support=same_support)


def reason(e):
    return str(e)[:80] or "refused"


def solve(visit, cam, seed, grid, detail):
    need(isinstance(grid, Map), "bound_warp32_required")
    frames = visit[:8]
    points = np.asarray(seed["corners"])
    geom = model.Ground(seed, cam)
    walls = model.interior(frames, seed, cam)
    kept = []
    failed = Counter()
    for e in strips.segments(points, cam):
        try:
            detect = vertical.trace if e.a ^ e.b == 1 else optical.locate
            kept.append(detect(frames, grid, e))
        except measure.NUMERIC as ex:
            failed[reason(ex)] += 1
    detail["veto"] = dict(failed)
    detail["edges"] = [[int(k.edge.a), int(k.edge.b), len(k.blend), int(k.blend.sum())]
                       for k in kept]
    upright_edges = sum(k.edge.a ^ k.edge.b == 1 for k in kept)
    need(upright_edges >= 2 and len(kept)-upright_edges >= 1, "insufficient_edge_directions")
    pose = model.fit(geom, walls, kept, detail)
    proposal = pose.points()
    need(np.array_equal(lines.facing(points, cam), lines.facing(proposal, cam)), "changed_face")
    shift = np.linalg.norm(lines.projection(points, cam)-lines.projection(proposal, cam), axis=2)
    detail["shift_px"] = float(shift.max())
    need(shift.max() <= faceprint.LIMIT, "projection_disagrees")
    return dict(hd_probe.geometry(dict(corners=proposal), cam), method="walls")


def refine(visit, cam, initial, *, grid):
    """An attempted improvement is a separate result, never a silent fallback."""
    detail = {}
    out = dict(model=None, reason="unverified", initial=initial, detail=detail,
               legacy_ok=False, diagnostic_only=True, accuracy_verified=False)
    try:
        cam = hd_probe.camera(cam, require_hd=True)
        need(len(visit) == 11 and not any(np.shares_memory(a, b) for a, b in combinations(visit, 2)),
             "independent_8_plus_3")
        if initial.get("model") is None:
            raise ValueError(initial.get("reason") if initial.get("reason") not in (None, "ok")
                             else "no_initial")
        hd_evidence.validate(visit[:8])
        before = initial["model"]
        need(before.get("method") == "walls", "need_observed_walls")
        model0 = dict(hd_probe.geometry(before, cam), method="walls")
        # The audit remains a veto on the original proposal. It never
        # provides a new point location or a fitting weight.
        check = upright.verify(model0, cam, visit)
        need(check == initial.get("window"), "initial_window_changed")
        trial = solve(visit, cam, model0, grid, detail)
        verify = upright.verify(trial, cam, visit)
        out.update(model=trial, reason="ok", window=verify, wall_px=initial.get("wall_px"),
                   legacy_ok=bool(verify["legacy_ok"] and check["legacy_ok"]))
    except measure.NUMERIC as e:
        out["reason"] = reason(e)
    return out


def acquire(visit, cam, *, grid):
    return refine(visit, cam, upright.acquire(visit, cam), grid=grid)


def estimate(shots, cam, *, grid, confirmed, fixed=False, same_support=False):
    """Pass candidate seeds through the unchanged selected registration path."""
    need(confirmed is True and (fixed is True) != (same_support is True), "contract_required")
    cam = hd_probe.camera(cam, require_hd=True)
    turnset.bind(shots, [{} for _ in shots], cam)
    tr = {}
    out = dict(accepted=False, diagnostic_only=True, accuracy_verified=False,
               identity_verified=False, repeat_only=True, detail=tr,
               legacy_ok=False, shared_center=fixed)
    try:
        seeds = [acquire(s, cam, grid=grid) for s in shots]
        out["seeds"] = seeds
        boxes = [o["model"] for o in seeds]
        need(all(boxes), "missing_view")
        register = upright.register if fixed else translation.joint
        values = register(shots, cam, boxes, tr)
        legacy = all(item["legacy_ok"] for item in seeds) and all(
            w["legacy_ok"] for w in tr["windows"])
        out.update(accepted=True, views=values, reason="ok", legacy_ok=legacy)
    except measure.NUMERIC as ex:
        out["reason"] = reason(ex)
    out["continuity"] = continuity.inspect(
        out, cam, eyes=faceprint.average([s[4:8] for s in shots]) if out["accepted"] else None
    )
    return out
