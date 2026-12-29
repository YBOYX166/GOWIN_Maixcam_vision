"""Offline proposal. Keep the existing seed, native admission and review tests."""
from time import perf_counter

import numpy as np
from ... import measure
from ...optics.projective import Pose
from ...panels import need
from ...quality import slabs
from ...v19 import refine
from . import gather, weighted, WIDTH

ARMS = ("time","space")


def systems(initial):
    need(initial.trace.get("floor_observed",True),"unobserved_floor")
    ev = initial.evidence
    s = slabs.preparation(initial.chart,ev.eyes,*ev.observed,initial.proposal,photometry=False)
    a = gather(s.data,ev,initial.chart.cam)
    return s,a


def propose(system,audit,eyes,method):
    data = weighted(system.data,audit,method)
    shadow = slabs.System(system.chart,system.seed,data,system.groups,
                          system.delta,system.report,system.method)
    proposal,checks = refine._candidate(shadow,eyes)
    proposal,checks = refine._correct(shadow,eyes,proposal,checks)

    # Never let reduced depth weights authorize their own correction.
    # Re-evaluate with the original unweighted-by-audit objective and
    # the *initial* hull, not the adjusted corner locations.
    seed,cam = system.seed,system.seed.cam
    before = refine._cost(system,seed)
    native = float(np.median(abs(system.data.error(seed.points(),cam))))
    need(np.isfinite([before,native]).all(),"invalid_anchor")
    pose = Pose.read(proposal["corners"],cam)
    proof = dict(checks,before=native,objective=[before,before])
    model,_ = refine._admit(system,pose,proposal,proof)
    return model


def trials(initial,baseline,validate):
    """Return proposals separately from the frozen baseline. No truth inputs."""
    start = perf_counter()
    info = {}
    candidates = {}
    try:
        need(initial is not None and baseline is not None,"no_initial")
        s,audit = systems(initial)
    except measure.NUMERIC as exc:
        return candidates, dict(reason=str(exc)[:80])
    info["support"] = dict(tiles=int(len(s.data.code)), checked=int(audit.checked.sum()),
                           persistent=int((audit.persistent>=WIDTH).sum()),
                           temporal=int((audit.half>=WIDTH).sum()))
    info["setup_ms"] = 1000.*(perf_counter()-start)
    for method in ARMS:
        trial = perf_counter()
        try:
            model = propose(s,audit,initial.evidence.eyes,method)
            if initial.zones is not None:
                initial.zones.disjoint(model)
            candidates[method] = validate(model)
            reason = "used"
        except measure.NUMERIC as exc:
            reason = str(exc)[:80]
        info[method] = dict(decision=reason,ms=1000.*(perf_counter()-trial))
    return candidates,info
