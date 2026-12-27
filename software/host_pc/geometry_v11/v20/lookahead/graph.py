"""One-burst, measured-floor execution graph for the existing panel solver.

This module never decodes a frame, reads a label, retains an old plane or
publishes a measurement. All images are the same eight native STILL frames
as resection.branch.candidates. A LIVE preview is not a substitute for them.
"""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from time import perf_counter as clock

from udp_contest_v9 import reliable
from ... import measure
from ...field_lab import solve
from ...joint import current, facets, inference, uprights
from ...optics import bootstrap
from ...panels import need
from ...quality import solid_evidence, visibility
from ...v19 import acquire, discover_compact, track_seed
from .. import airspace, cascade, continuous, envelope, hd, hd_evidence
from .. import joint_turns, roof, surface_policy
from ..resection import branch, ends


@dataclass(frozen=True)
class Prepared:
    frames: tuple
    cam: dict
    ev: object
    chart: object
    trace: dict

    @classmethod
    def read(cls, frames, cam):
        t = clock()
        cam = hd.camera(cam, require_hd=True)
        motion = hd_evidence.validate(frames)
        trace = dict(motion=motion, validate_ms=(clock()-t)*1000.)
        t = clock()
        ev = hd_evidence.evidence(frames, trace)
        trace["evidence_ms"] = (clock()-t)*1000.
        t = clock()
        chart, trace["floor"] = hd_evidence.floor(ev, cam)
        trace.update(floor_observed=True, source="measured_floor", floor_ms=(clock()-t)*1000.)
        for array in (ev.med, ev.pool, ev.pairs, *ev.eyes, *ev.observed):
            array.flags.writeable = False
        return cls(tuple(frames), cam, ev, chart, trace)


class _Columns:
    """An ordered geometric vote is independent of lid, fold and wall scoring."""
    hypotheses = staticmethod(facets.hypotheses)

    def __init__(self, prepared):
        self.source = prepared
        self.value = None

    def accumulate(self, chart, q, mask):
        p = self.source
        if chart is not p.chart or q is not p.ev.observed[0] or mask is not p.ev.observed[1]:
            raise RuntimeError("unrelated_grid")
        if self.value is None:
            self.value = uprights.accumulate(chart, q, mask)
            for a in vars(self.value).values():
                a.flags.writeable = False
        return self.value


def _primary(p, columns, pool):
    """hd._nominate + hd.reconstruct for a successfully observed floor only."""
    started = clock()
    trace = dict(p.trace)
    frames, cam, chart, ev = p.frames, p.cam, p.chart, p.ev
    audit = dict(route="review", solver="v20_hd_refine", adjusted=False,
                 used_reference=False, visibility="not_confirmed", accuracy_verified=False)
    try:
        # Run the two original no-reference nominations independently.
        def top():
            return solve.shot(lambda: bootstrap.lid(chart, ev))
        lid = pool.submit(top) if pool else top()
        sides = solve.shot(lambda: track_seed.pairs(chart, ev, frames, probes=columns))
        if pool:
            lid = lid.result()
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
        hd.geometry(box, cam)
        engine = current.Refit(chart, ev.eyes, *ev.observed, box)
        acquire.half_check(trace, ev, engine)
        visibility.check(frames, cam, box)
        solid_evidence.check(box, cam, ev.eyes, ev.observed, refit=engine)
        first = acquire.Initial(chart, ev, box, engine, trace)
        candidate = acquire.reviewed(first, frames, "refine").proposal
        shape = hd.geometry(candidate, cam)
        review = candidate.get("review", dict(applied=False, reason=trace.get("review", "seed")))
        q, c = frames[-1]["disp_q"], frames[-1]["conf"]
        audit["endpoint"] = hd.check_q6(q, reliable(q, c), cam, candidate)
        need(audit["endpoint"]["ok"], audit["endpoint"]["reason"])
        audit.update(combined="ok", reason="ok", boundary=hd._plain(review), visibility="checked",
                     adjusted=bool(review["applied"]), solution=trace.get("review", "seed"))
        return dict(shape, method=candidate["method"], adjusted=audit["adjusted"],
                    dual_support=bool(candidate.get("dual_support", False))), audit
    except measure.NUMERIC as exc:
        audit["combined"] = audit["reason"] = str(exc)[:96] or "no_measurement"
        return None, audit
    finally:
        audit.update(source=trace["source"], floor_observed=True, floor=trace["floor"],
                     top=trace.get("lid", "unavailable"), facets=trace.get("sides", "unavailable"),
                     compact=trace.get("compact_error"), motion=trace["motion"],
                     evidence_backend=trace.get("evidence_backend"),
                     timing_ms={k[:-3]: float(v) for k,v in trace.items() if k.endswith("_ms")},
                     elapsed_ms=(clock()-started)*1000.)


def _independent(p, columns):
    """envelope.find, sharing only the exact per-burst upright accumulation."""
    chart, ev, frames = p.chart, p.ev, p.frames
    trace = dict(solver="v20_envelope", used_reference=False, visibility="not_confirmed",
                 accuracy_verified=False, **p.trace)
    try:
        q, valid = ev.observed
        cols = columns.accumulate(chart, q, valid)
        hits, failures = [], []
        for row in envelope.propose(chart, ev, cols, trace):
            try:
                box, proof = bootstrap.evaluate(chart, q, valid, ev.eyes, cols, row)
                need(max(continuous.continues(box["corners"], chart.cam, ev)) <= .5,
                     "wall_continues")
                hits.append((box, proof))
            except measure.NUMERIC as exc:
                failures.append(str(exc)[:60])
        trace.update(discarded=failures, surviving=len(hits))
        box, proof, work = track_seed.adjudicate(hits, frames, chart.cam)
        trace.update(work, flat_gain=float(proof["flat_test"]["gain_px"]))
        box = envelope.reviewed(chart, ev, frames, box, trace)
        trace.update(reason="ok", combined="ok", visibility="checked")
        return box, trace
    except measure.NUMERIC:
        return None, None


def _surface(p):
    trace = dict(solver="v20_roof", used_reference=False, visibility="not_confirmed",
                 accuracy_verified=False, experimental=True, **p.trace)
    try:
        box = roof.fit(p.chart, p.ev, p.frames, trace)
        trace.update(reason="ok", combined="ok", visibility="checked")
        return box, trace
    except measure.NUMERIC as exc:
        trace["reason"] = trace["combined"] = str(exc)[:96] or "unconfirmed"
        return None, trace


def _select(p, pool, *, remote=None):
    # Preserve all conditional vetoes and the insertion order in joint_turns.
    columns = _Columns(p)
    first, trace = _primary(p, columns, pool)
    if first is None and continuous.eligible(trace):
        trace["primary_reason"] = trace["reason"]
        try:
            first, proof = continuous.rescue(p.frames, p.cam)
            trace.update(proof, solver="v20_continuous", combined="ok",
                         reason="ok", visibility="checked")
        except measure.NUMERIC as exc:
            trace["continuous_reason"] = str(exc)[:96]
    options = {} if first is None else {"primary": first}
    original, audit = first, trace
    # Always drain speculative work for this burst, including compact-only
    # and rejected poses. The mailbox cannot be reused while a reader runs.
    secondary = remote() if remote else None
    if trace["source"] == "measured_floor" and trace["floor_observed"]:
        applicable = (trace["reason"] in ("ok", "missing_views")
                      and trace["facets"] != "single_plane_explains_corner")
        task = pool.submit(_surface, p) if not secondary and pool and applicable else None
        if applicable:
            other, info = secondary[0] if secondary else _independent(p, columns)
            if other is not None:
                options["independent"] = other
                if cascade.eligible(first, trace):
                    original, audit = other, info
        candidate, note = secondary[1] if secondary else task.result() if task else _surface(p)
        status = note["reason"]
        if surface_policy.eligible(trace, candidate):
            try:
                airspace.credible(candidate, note, original)
                check = airspace.verify(p.cam, candidate, p.ev)
                options["surface"] = candidate
                original, audit = candidate, dict(note, clearance=check)
            except measure.NUMERIC as exc:
                status = str(exc)[:80]
        elif candidate is not None:
            status = "not_eligible"
        audit = dict(audit, surface_reason=status, initial_reason=trace["reason"])
    if original is None:
        return original, audit, ()
    verified = tuple(joint_turns.Candidate(name, box, hd.prepare_q6(p.cam, box))
                     for name, box in options.items())
    return original, dict(audit, experimental=True, hypotheses=list(options)), verified


def _boundary(p, base, trace, options):
    # Same branch selector as resection.branch, using the already-verified ev.
    if not options:
        return base, trace, options
    start = clock()
    audit, verified, chosen = {}, [], None
    for obs in options:
        log = {}
        try:
            revised = ends.switch(p.cam, p.ev, p.frames, obs.box, log)
            item = joint_turns.Candidate(obs.name, revised, hd.prepare_q6(p.cam, revised))
            reason = "verified_boundary"
        except measure.NUMERIC as exc:
            item, reason = obs, str(exc)[:72]
        if obs.box is base:
            chosen = item
        verified.append(item)
        audit[obs.name] = dict(
            reason=reason, accepted=item is not obs, shift_px=log.get("shift_px"),
            extension_mm=log.get("extension_mm"), half_px=log.get("half_px"),
            other=log.get("kept", []))
    need(chosen is not None, "lost_primary")
    if chosen.box is not base:
        trace = dict(solver="v20_panel", prior_solver=trace.get("solver"), reason="ok",
                     visibility="checked", floor_observed=True, used_reference=False,
                     hypotheses=[o.name for o in verified], accuracy_verified=False,
                     experimental=True, source="measured_floor", diagnostic_only=True)
    return chosen.box, dict(trace, panel_ms=(clock()-start)*1000., panel=audit), tuple(verified)


def candidates(frames, cam, *, parallel=True):
    """Keeps all hypotheses. Revert to the canonical solver on a missing floor."""
    start = clock()
    try:
        p = Prepared.read(frames, cam)
    except measure.NUMERIC:
        return branch.candidates(frames, cam)
    if parallel:
        with ThreadPoolExecutor(1, thread_name_prefix="panel-optics") as pool:
            selected = _select(p, pool)
    else:
        selected = _select(p, None)
    model, audit, options = _boundary(p, *selected)
    return model, dict(audit, elapsed_ms=(clock()-start)*1000.), options
