"""Validate the ordinary three-stop median in the last exposure.

The controller owns the ordered, disjoint eight-exposure visits. A proposal
cannot become a live measurement, historical point source or alert input.
Only numerical summaries survive the frame callback. No image is written.
"""
from dataclasses import dataclass
from math import isfinite
from time import perf_counter
from zlib import crc32

import numpy as np

from ... import measure
from ...panels import need
from ...quality import repeat_projection
from ...studio import cadence, inspection, repeated

SAFE_ERRORS = measure.NUMERIC + (KeyError, TypeError, AttributeError, IndexError,
                                 OverflowError, RuntimeError, OSError, BufferError)


@dataclass(frozen=True)
class Evidence:
    visit: repeated.Visit
    model: dict
    descriptor: object
    information: object


@dataclass(frozen=True)
class Review:
    observations: tuple
    decision: dict
    target: object = None


def same_panels(observed, cam):
    """Prefer a feasible itinerary that keeps BOTH physical walls facing us.

    Using only folded bearings, e.g. 54 versus 126 degrees, can turn the
    printed face away. Arc already checks actual binocular visibility; the
    signs distinguish opposing walls with the same apparent bearing.
    """
    from .. import aimed, tour
    visits = [o.visit for o in observed]
    arc = tour.Arc(visits[-1].corners, cam, [v.shape for v in visits])
    pose = tour.Pose.read(visits[-1].corners, cam)
    view = pose.center - np.array([.5*cam["baseline_mm"], 0., 0.])
    side = tour._rotation(pose)[:, 1:, :] @ view
    arc.witness &= np.all(side*side[tour.ZERO] > 0., axis=1)
    # choose uses these witnesses for every landing within hand tolerance
    # AND for the set of legal commands from each possible second stop.
    return aimed.choose(arc)


def notice(kind, n, edges=0, **fields):
    return dict(kind=kind, count=n, links=edges, method="median", diagnostic_only=True,
                metric_authorized=False, accuracy_verified=False, **fields)


def pixels(frames, report, geom):
    """View the exact eight immutable packets already checked by high_exposure."""
    need(len(frames) == len(report["frames"]) == 8 and cadence.speed(geom) == 42,
         "wrong_exposure_count")
    out = []
    for f, stamp in zip(frames, report["frames"]):
        b = f["raw"]
        need(type(b) is bytes and len(b) == 640*480*inspection.DTYPE.itemsize and
             cadence.stamp(f, geom) == stamp and crc32(b) == stamp["crc"], "exposure_mismatch")
        out.append(np.frombuffer(b, inspection.DTYPE).reshape(480, 640))
    return tuple(out)


def estimate(prior, current, raw, cam, *, anchor=None):
    """Require direct print links, a current validation and all-pose reprojection."""
    from . import identity, fit
    from ..triad import triangles
    observed = (*prior, current)
    models = tuple(o.model for o in observed)
    graph, n = identity.link(tuple(o.descriptor for o in observed), models, cam)
    need(type(n) is int and 0 <= n <= 3, "link_count")
    if n < 3 or triangles(2, graph) != [(0, 1)]:
        return notice("no_cycle", 3, n)
    try:
        proposed, shift = fit.solve(raw, models, tuple(o.information for o in observed),
                                    cam, graph, anchor=anchor, method="median")
        need(isfinite(shift) and 0 <= shift <= 4., "projection_guard")
        checked = measure.geometry(proposed["dims"], proposed["corners"], cam, proposed["xyz"])
        movement = repeat_projection.check([o.visit.corners for o in observed],
                                           checked["dims"], cam)
        if not movement["compatible"]:
            return notice("different_projection", 3, n)
        values = tuple(map(float, movement["movement_px"]))
        need(len(values) == 3 and all(isfinite(d) and 0 <= d <= 4. for d in values),
             "other_projection")
    except SAFE_ERRORS:
        return notice("depth_conflict", 3, n)
    return notice("compared", 3, n, mm=checked["dims"], volume_cm3=checked["volume_cm3"],
                  shift_px=float(shift), view_shift_px=list(values))


def evaluate(prior, frames, report, geom, gen, *, handoff):
    """Called only on the bounded stationary worker, never by the UDP reader."""
    start = perf_counter()
    n = len(prior)+1
    need(1 <= n <= 3, "invalid_visit_count")
    reason = "unverified"
    try:
        visit = repeated.Visit.from_report(report, gen)
        status = report["evidence"]
        need(visit.corners and status.get("combined") == "ok" and
             status.get("floor_observed") is True, "unsupported_visit")
        cam = measure.camera(geom)
        need(all(cam[k] == report["cam"][k] for k in cam), "different_camera")
        for other in prior:
            visit.after(other.visit)
        raw = pixels(frames, report, geom)
        from . import identity, fit
        model = report["box"]
        reason = "weak_print"
        # Keep the expensive floor and two-eye evidence from this exact
        # stationary request until its independent comparison completes.
        need(len(handoff) == 1, "missing_handoff")
        captured, anchor = handoff.pop()
        need(len(captured) == 8 and all(a.shape == b.shape and a.dtype == b.dtype and
             a.ctypes.data == b.ctypes.data and not a.flags.writeable and a.flags.c_contiguous
             for a, b in zip(captured, raw)), "different_exposure")
        fit.checked_anchor(anchor, model, cam)
        descriptor = identity.extract(raw, model, cam, evidence=anchor.evidence)
        reason = "weak_depth"
        information = fit.observe(raw, model, cam, evidence=anchor.evidence)
        current = Evidence(visit, model, descriptor, information)
        if n < 3:
            decision = notice("collecting", n)
        else:
            reason = "no_cycle"
            decision = estimate(prior, current, raw, cam, anchor=anchor)
        retained = (*prior, current) if n < 3 else ()
    except SAFE_ERRORS:
        retained = ()
        decision = notice(reason, n)
    target = None
    if retained:
        try:
            target = same_panels(retained, cam)
        except SAFE_ERRORS:
            # The established planner remains available to the base series.
            pass
    decision["work_ms"] = round((perf_counter()-start)*1000, 2)
    return Review(retained, decision, target)
