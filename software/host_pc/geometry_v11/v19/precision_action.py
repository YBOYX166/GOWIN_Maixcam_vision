"""Explicit eight-exposure measurement on the registered 42 Hz station.

Rebuild from the incoming exposures only. Single-face pairing, blank
references and historical 30 Hz measurements retain their own interfaces.
"""
from time import perf_counter
import zlib

from .. import measure
from ..panels import need
from ..quality import contact_check, solid_evidence
from . import acquire


def reconstruct(raw, cam):
    """Return the inspection report format with a distinct solver identity."""
    start = perf_counter()
    trace = {}
    status = dict(route="review", solver="v19_refine", used_reference=False,
                  adjusted=False, accelerated=True, walls="no_reference")
    try:
        need(len(raw) == 8, "vga_burst")
        # A changing disparity field must not hide a frozen camera stream.
        for key in ("raw_left", "raw_right"):
            need(len({zlib.crc32(f[key].tobytes()) for f in raw}) == 8, "repeated_eye")
        first = acquire.cold(raw, cam, trace=trace, uprights=True, temporal_guard=True)
        final = acquire.reviewed(first, raw, "refine")
        candidate = final.proposal
        ev = final.evidence
        boundary = candidate.get("review", dict(applied=False, reason=trace.get("review", "seed")))
        # A declined numerical update may retain the verified initial model.
        # A failed visibility check or temporal veto still refuses the result.
        status.update(combined="ok", visibility="checked", boundary=boundary,
                      adjusted=bool(boundary["applied"]), solution=trace.get("review", "seed"),
                      perimeter=solid_evidence.check(candidate, cam, ev.eyes,
                                                     ev.observed, refit=final.engine))
        shape = measure.geometry(candidate["dims"], candidate["corners"], cam, candidate["xyz"])
        model = dict(shape, method=candidate["method"], dual_support=candidate.get("dual_support", False),
                     adjusted=status["adjusted"])
        if trace["floor_observed"]:
            status["contact"] = comparison(raw, cam, trace["floor"], first.proposal,
                                           candidate, ev.observed)
        else:
            # Independent walls establish only a local frame. Never use its
            # implied base as a measured support for the contact solver.
            status["walls"] = trace["source"]
        return model, status
    except measure.NUMERIC as exc:
        status.update(combined=str(exc)[:72] or "no_measurement", visibility="not_confirmed",
                      adjusted=False)
        return None, status
    finally:
        status.update(floor_observed=bool(trace.get("floor_observed")),
                      source=trace.get("source","unconfirmed"),
                      floor="ok" if trace.get("floor_observed") else "unavailable",
                      top=trace.get("lid", "unavailable"), facets=trace.get("sides", "unavailable"),
                      elapsed_ms=(perf_counter()-start)*1000.)


def comparison(raw, cam, floor, initial, refined, data):
    """Retain the existing optional comparison without replacing the main box."""
    try:
        other, detail = contact_check.check(raw, cam, floor, initial, refined)
        if detail["applied"]:
            solid_evidence.outside(other, cam, data)
            shape = measure.geometry(other["dims"], other["corners"], cam, other["xyz"])
            detail["model"] = dict(shape, method=other["method"])
        return detail
    except measure.NUMERIC as exc:
        return dict(kind="contact", applied=False, reason=str(exc)[:72])
