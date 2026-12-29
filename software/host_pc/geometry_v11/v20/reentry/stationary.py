"""Share E99 numerical kernels and immutable evidence in a single static shot.

The separate E97 reference action remains available for literal comparisons.
No open-surface result can become an inspection result. The outer trigger
owns certification, acquisition, motion restarts and response safety.
"""

from time import perf_counter
import zlib

import numpy as np

from udp_contest_v9 import DTYPE
from ... import measure
from ...optics import native
from ...panels import need
from ...quality import contact, slabs, solid_evidence, visibility
from ...v19 import acquire


def _comparison(raw, cam, first, final):
    """Same secondary contact diagnostic on the already computed burst.

    Recreate only the chart from the measured floor. Never use a plane
    inferred from a side as an independently observed floor.
    """
    initial, reviewed = first.proposal, final.proposal
    method = initial["method"]
    if method not in ("facets", "top"):
        return dict(applied=False, kind="none", reason="different_geometry")
    kind = "two_walls" if method == "facets" else "contact"
    floor = first.trace["floor"]
    ev = final.evidence
    try:
        chart = native.Chart((floor["normal"], floor["height_mm"]), cam)
        base = slabs.preparation(chart, ev.eyes, *ev.observed, initial, photometry=False)
        if method == "facets":
            updated = contact.wall_pair(base)
            detail = dict(turn=updated["angle_fit"]["turn"])
        else:
            pose = contact.pg.Pose.read(reviewed["corners"], cam)
            support = contact.inspect(base, pose, *ev.observed)
            updated = contact.refit(base, reviewed, support, "support")
            detail = dict(delta_mm=updated["height_adjustment_mm"], support=updated["contact"])
        visibility.check(raw, cam, updated)
        shape = measure.geometry(updated["dims"], updated["corners"], cam, updated["xyz"])
    except measure.NUMERIC as exc:
        return dict(applied=False, kind=kind, reason=str(exc)[:72])
    try:
        solid_evidence.outside(updated, cam, ev.observed)
        return dict(applied=True, kind=kind, **detail, model=dict(shape, method=updated["method"]))
    except measure.NUMERIC as exc:
        return dict(applied=False, kind="contact", reason=str(exc)[:72])


class _PreviewOnly(Exception):
    """Reached only AFTER a closed candidate has already been refused."""


def _closed(stage):
    if stage == "facets":
        raise _PreviewOnly


def _search(raw, cam, trace, *, compact=False, rays=None):
    # A facet slot selects the existing packed motion, evidence, floor,
    # grouped probes and wall kernels. Do not spend time building an open
    # tracking preview. Preserve the original closed-box refusal on that path.
    options = {}
    if rays is not None:
        from . import local
        options.update(rays=rays, local=local)
    try:
        result = acquire.cold(
            raw, cam, trace=trace, uprights=rays is None, temporal_guard=True, checkpoint=_closed,
            facet_slot=[], compact=compact, **options
        )
    except _PreviewOnly as exc:
        need(
            trace.get("walls_error") == "unresolved_uprights"
            and trace.get("floor_error") in acquire.NO_FLOOR,
            "invalid_preview_boundary",
        )
        raise ValueError(trace["floor_error"]) from exc
    need(result.zones is None or rays is not None, "moved_surface")
    if rays is not None:
        need(trace["floor_observed"] and trace.get("sides") == "ok" and
             (result.proposal["method"] == "facets" or result.proposal.get("unassisted_check")),
             "local_support_required")
    return result


def measure_scope(raw):
    """Choose by motion alone before inspecting any dimensions or fit scores.

    A clean eight-exposure burst can use an observed lid. When the scene
    moves, only the guarded two-wall path is eligible. Never downgrade a
    veto on either path to a retry with the other estimator.
    """
    from ...v19 import cold_extra
    score = float(cold_extra.motion(raw).score)
    need(np.isfinite(score) and score >= 0., "invalid_motion")
    return score


def target(raw, cam, rays):
    """One immutable burst, one solver. Reject missing floor or open poses."""
    from ...quality.scoped_motion import Rays
    need(type(rays) is Rays, "local_measure_only")
    score = measure_scope(raw)
    local_only = score > 1.
    box, report = reconstruct(raw, cam, rays=rays if local_only else None)
    report.update(support_policy="two_walls" if local_only else "whole_frame",
                  motion=score)
    if box is not None and (not report["floor_observed"] or
                            (report["facets"] != "ok" and report["top"] != "ok")):
        report.update(combined="unobserved_support", visibility="not_confirmed")
        return None, report
    return box, report


def reconstruct(raw, cam, *, compact=False, handoff=None, rays=None):
    """An eight-pair request. All optical and half-burst vetoes are mandatory."""
    start = perf_counter()
    trace = {}
    status = dict(
        route="review",
        solver="v19_refine",
        used_reference=False,
        adjusted=False,
        accelerated=True,
        walls="no_reference",
    )
    try:
        need(
            len(raw) == 8
            and all(
                type(f) is np.ndarray
                and f.dtype == DTYPE
                and f.shape == (480, 640)
                and f.flags.c_contiguous
                and not f.flags.writeable
                for f in raw
            ),
            "vga_burst",
        )
        for key in ("raw_left", "raw_right"):
            need(len({zlib.crc32(f[key].tobytes()) for f in raw}) == 8, "repeated_eye")
        # The extra measured-floor nomination runs only after missing_views.
        # It cannot retry a failed review, unsupported plane or motion veto.
        if rays is not None:
            from ...quality.scoped_motion import Rays
            need(isinstance(rays, Rays) and not compact and handoff is None, "local_measure_only")
        options = {} if rays is None else dict(rays=rays)
        first = _search(raw, cam, trace, compact=compact, **options)
        final = acquire.reviewed(first, raw, "refine")
        ev, box = final.evidence, final.proposal
        need(ev is first.evidence and final.zones is first.zones, "unbound_evidence")
        if final.zones is not None:
            need(rays is not None, "unbound_evidence")
            final.zones.disjoint(box)
        boundary = box.get("review", dict(applied=False, reason=trace.get("review", "seed")))
        status.update(
            combined="ok",
            visibility="checked",
            boundary=boundary,
            adjusted=bool(boundary["applied"]),
            solution=trace.get("review", "seed"),
            perimeter=solid_evidence.check(box, cam, ev.eyes, ev.observed, refit=final.engine),
        )
        shape = measure.geometry(box["dims"], box["corners"], cam, box["xyz"])
        model = dict(
            shape,
            method=box["method"],
            dual_support=box.get("dual_support", False),
            adjusted=status["adjusted"],
        )
        if rays is not None:
            from . import local
            status.update(local.certify(first, final))
        elif trace["floor_observed"]:
            status["contact"] = _comparison(raw, cam, first, final)
        else:
            status["walls"] = trace["source"]
        if handoff is not None:
            # Worker-local only. Never put this object in a report, history
            # or queue. Share immutable exposure buffers, not another fit.
            need(compact and type(handoff) is list and not handoff, "invalid_handoff")
            handoff.append((tuple(raw), final))
        return model, status
    except measure.NUMERIC as exc:
        status.update(
            combined=str(exc)[:72] or "no_measurement", visibility="not_confirmed", adjusted=False
        )
        return None, status
    finally:
        if rays is not None:
            status.update(scope="local" if trace.get("zones") else "whole",
                          motion=trace.get("motion"), exclusion=trace.get("zones"),
                          light_rows=trace.get("light_rows"),
                          static_fits=trace.get("static_fits"), moving_fits=trace.get("moving_fits"))
        status.update(
            floor_observed=bool(trace.get("floor_observed")),
            source=trace.get("source", "unconfirmed"),
            floor="ok" if trace.get("floor_observed") else "unavailable",
            top=trace.get("lid", "unavailable"),
            facets=trace.get("sides", "unavailable"),
            elapsed_ms=(perf_counter() - start) * 1000.0,
        )
