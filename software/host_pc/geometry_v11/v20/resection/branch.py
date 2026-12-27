"""Check a competing silhouette before publication, never on a displayed box."""

from time import perf_counter

from ... import measure
from ...panels import need
from .. import joint_turns, hd_evidence, hd_probe
from . import ends


def candidates(frames, cam):
    base, trace, options = joint_turns.surface_candidates(frames, cam)
    if not options:
        return base, trace, options
    start = perf_counter()
    ev = hd_evidence.evidence(frames, {})
    audit = {}
    verified = []
    chosen = None
    for obs in options:
        log = {}
        try:
            revised = ends.switch(cam, ev, frames, obs.box, log)
            probe = hd_probe.prepare_q6(cam, revised)
            item = joint_turns.Candidate(obs.name, revised, probe)
            reason = "verified_boundary"
        except measure.NUMERIC as exc:
            item = obs
            reason = str(exc)[:72]
        if obs.box is base:
            chosen = item
        verified.append(item)
        audit[obs.name] = dict(
            reason=reason,
            accepted=item is not obs,
            shift_px=log.get("shift_px"),
            extension_mm=log.get("extension_mm"),
            half_px=log.get("half_px"),
            other=log.get("kept", []),
        )
    need(chosen is not None, "lost_primary")
    extra = (perf_counter() - start) * 1000.0
    # Preserve the previous trace but do not advertise its old endpoint
    # or its visibility proof as confirmation of the new proposal.
    if chosen.box is not base:
        trace = dict(
            solver="v20_panel",
            prior_solver=trace.get("solver"),
            reason="ok",
            visibility="checked",
            floor_observed=True,
            used_reference=False,
            hypotheses=[o.name for o in verified],
            accuracy_verified=False,
            experimental=True,
            source="measured_floor",
            diagnostic_only=True,
        )
    return chosen.box, dict(trace, panel_ms=extra, panel=audit), tuple(verified)
