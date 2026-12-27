"""Opt-in 720p D96/Q6 geometry. No transport, frame retention or calibration scaling.

The caller certifies continuity, distinct timestamps and a single calibration
epoch. This API reads only pixels and calibrated intrinsics. It never opens a
file, an acquisition device or a reference/label store.
"""
from time import perf_counter

import numpy as np

from udp_contest_v9 import reliable
from .. import measure
from ..field_lab import solve
from ..joint import current, inference
from ..optics import bootstrap
from ..panels import need
from ..quality import solid_evidence, visibility
from ..v19 import acquire, discover_compact, track_seed
from . import hd_evidence, hd_walls
from .hd_probe import camera, check_q6, geometry, prepare_q6

__all__ = ["reconstruct", "prepare_q6", "check_q6"]


def _nominate(ev, frames, cam, trace):
    start = perf_counter()
    try:
        chart, trace["floor"] = hd_evidence.floor(ev, cam)
    except measure.NUMERIC as exc:
        # Only a lack of floor coverage may be resolved by independent
        # upright observations. An inconsistent floor rejects the burst.
        trace["floor_observed"] = False
        trace["floor_error"] = str(exc)
        if str(exc) not in acquire.NO_FLOOR:
            raise
        chart, box, trace["walls"] = hd_walls.find(ev, cam, frames)
        trace["source"] = trace["walls"]["source"]
        return chart, box
    trace.update(floor_observed=True, source="measured_floor",
                 floor_ms=(perf_counter() - start) * 1000.)
    # Both nominations operate on original HD addresses. No resize of
    # confidence, binocular edges or D96 codewords precedes either test.
    lid = solve.shot(lambda: bootstrap.lid(chart, ev))
    sides = solve.shot(lambda: track_seed.pairs(chart, ev, frames))
    for name, row in (("lid", lid), ("sides", sides)):
        trace[name] = row.get("reason", "ok")
        trace[name + "_ms"] = row["ms"]
    box = inference.select(solve.combine(dict(reason="no_reference"), lid), sides)
    if box.get("reason") == "missing_views":
        try:
            box = discover_compact.find(chart, ev, frames, trace)
            trace["source"] = "measured_compact"
        except measure.NUMERIC as exc:
            trace["compact_error"] = str(exc)[:72]
    need("dims" in box, box.get("reason", "missing_views"))
    return chart, box


def _initial(ev, frames, cam, trace):
    chart, proposal = _nominate(ev, frames, cam, trace)
    geometry(proposal, cam)
    engine = current.Refit(chart, ev.eyes, *ev.observed, proposal)
    acquire.half_check(trace, ev, engine)
    visibility.check(frames, cam, proposal)
    solid_evidence.check(proposal, cam, ev.eyes, ev.observed, refit=engine)
    return acquire.Initial(chart, ev, proposal, engine, trace)


def _plain(value):
    """Keep audit facts portable over JSON; never expose arrays of pixels."""
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def reconstruct(frames, cam):
    """An immutable burst of eight (720,1280) UDP DTYPE arrays, in time order.

    Returns (box or None, audit). An accepted result remains a measurement,
    never an accuracy certificate. No carry-over across frames or epochs.
    """
    started = perf_counter()
    trace = {}
    audit = dict(route="review", solver="v20_hd_refine", adjusted=False,
                 used_reference=False, visibility="not_confirmed", accuracy_verified=False)
    try:
        cam = camera(cam, require_hd=True)
        trace["motion"] = hd_evidence.validate(frames)
        trace["validate_ms"] = (perf_counter() - started) * 1000.
        ev = hd_evidence.evidence(frames, trace)
        trace["evidence_ms"] = (perf_counter() - started) * 1000. - trace["validate_ms"]
        first = _initial(ev, frames, cam, trace)
        final = acquire.reviewed(first, frames, "refine")
        candidate = final.proposal
        shape = geometry(candidate, cam)
        review = candidate.get("review", dict(applied=False, reason=trace.get("review", "seed")))
        # A window that was strong only at the beginning may not publish
        # a stale result. Use the actual endpoint code and mask, no median.
        q, conf = frames[-1]["disp_q"], frames[-1]["conf"]
        audit["endpoint"] = check_q6(q, reliable(q, conf), cam, candidate)
        need(audit["endpoint"]["ok"], audit["endpoint"]["reason"])
        audit.update(combined="ok", reason="ok", boundary=_plain(review), visibility="checked",
                     adjusted=bool(review["applied"]), solution=trace.get("review", "seed"))
        return dict(shape, method=candidate["method"], adjusted=audit["adjusted"],
                    dual_support=bool(candidate.get("dual_support", False))), audit
    except measure.NUMERIC as exc:
        reason = str(exc)[:96] or "no_measurement"
        audit.update(combined=reason, reason=reason)
        return None, audit
    finally:
        audit.update(source=trace.get("source", "unconfirmed"),
                     floor_observed=bool(trace.get("floor_observed")),
                     floor=trace.get("floor_error", trace.get("floor", "unavailable")),
                     top=trace.get("lid", "unavailable"), facets=trace.get("sides", "unavailable"),
                     compact=trace.get("compact_error"), motion=trace.get("motion"),
                     evidence_backend=trace.get("evidence_backend"),
                     timing_ms={k[:-3]: float(v) for k, v in trace.items() if k.endswith("_ms")},
                     elapsed_ms=(perf_counter() - started) * 1000.)
