"""One immutable burst, one evidence pass, independent proposal and release checks."""
from dataclasses import dataclass
from time import perf_counter
import zlib

import numpy as np
from udp_contest_v9 import DTYPE

from .. import burst, measure
from ..field_lab import solve
from ..joint import current, inference
from ..optics import bootstrap, native, support
from ..panels import need
from ..quality import scoped_motion, slabs, solid_evidence, static_review, visibility
from ..studio import cadence
from . import cold_seed, track_seed
from .lock import Lock
from .tracked_motion import Guard
from .work_cut import Retired, uninterrupted


# Missing spatial coverage can be addressed by an independent pair of
# intersecting walls. Disagreement between exposures or a violated motion
# check is a veto, never a request to try a less constrained estimator.
NO_FLOOR = frozenset(("weak_floor_consensus", "no_lower_span", "no_horizontal_span",
                      "poor_sample_span", "sparse_confirmed_floor", "no_ground_direction",
                      "partial_floor", "too_few_floor_returns"))
MODES = ("seed", "six", "refine")


def eye_keys(frame):
    """On a certified packed frame, detect replay of either independent sensor.

    The terminal packet checksum covers seven bytes per pixel. A changed Q6
    (or just one moving camera) must not advance a frozen raw observation.
    These short-lived checksums never leave the process.
    """
    return tuple(zlib.crc32(frame["raw"][i::DTYPE.itemsize]) for i in (0, 1))


@dataclass
class Initial:
    chart: object
    evidence: object
    proposal: dict
    engine: object
    trace: dict
    zones: object = None

    def review(self, frames):
        """Equivalent six-plane check sharing the original native observations."""
        ev, cam, seed = self.evidence, self.chart.cam, self.proposal
        if not self.trace.get("floor_observed", True):
            return dict(seed, review=dict(applied=False, reason="unobserved_floor"))
        try:
            system = slabs.preparation(self.chart, ev.eyes, *ev.observed, seed, photometry=False)
            refined, checks = static_review.evaluate(system)
        except measure.NUMERIC as reason:
            return dict(seed, review=dict(applied=False, reason=str(reason)[:72]))
        visibility.check(frames, cam, refined)
        solid_evidence.outside(refined, cam, ev.observed)
        if self.zones is not None:
            self.zones.disjoint(refined)
        return dict(refined, review=dict(applied=True, checks=checks))


def half_check(trace, ev, engine, *, review=False):
    """Safety check independent of optional small-object nomination."""
    from . import discover_compact
    key = "review_half_check" if review else "half_check"
    before = perf_counter()
    try:
        trace[key] = discover_compact.temporal_conflict(ev, engine)
    finally:
        trace[key+"_ms"] = (perf_counter()-before)*1000.


def cold(frames, cam, *, rays=None, trace=None, uprights=False, compact=False,
         temporal_guard=False, checkpoint=uninterrupted, facet_slot=None, local=None):
    """The input is exclusively 8 unaltered stereo exposures and the calibration."""
    need(len(frames) == 8 and all(not f.flags.writeable and f.dtype == DTYPE and
         f.shape == (480, 640) for f in frames), "read_only_burst")
    trace = {} if trace is None else trace
    before = perf_counter()
    # Only the opt-in E99 split lane has an audited packed motion kernel.
    # Keep the original offline, replay and single-lane call graph untouched.
    scan = None
    if facet_slot is not None:
        from . import cold_extra
        scan = cold_extra.motion(frames)
        moving = scan.score
        trace["motion_backend"] = scan.backend
    else:
        moving = burst.check([(f["raw_left"].copy(), f["raw_right"].copy()) for f in frames])
    zones = None
    trace["motion"] = float(moving)
    checkpoint("motion")
    if moving > 1.:
        need(rays is not None, "moved_surface")
        if local is not None and scan is not None:
            zones = local.line_light.cold(scan, frames, rays, trace)
        else:
            zones = scan.inspect(rays) if scan is not None else scoped_motion.inspect(frames, rays)
        trace["zones"] = zones.trace()
    if facet_slot is not None:
        # Only the explicitly enabled, verified E99 path uses the optional
        # vector reduction. Masks and split-half evidence are unchanged.
        from . import burst_fast
        ev = burst_fast.evidence(frames, zones, trace=trace)
    else:
        ev = zones.evidence(frames) if zones is not None else native.Evidence(frames)
    trace["evidence_ms"] = 1000.*(perf_counter()-before)
    checkpoint("evidence")
    floor_args = {}
    if facet_slot is not None:
        # The E99 worker still fits and verifies the floor before considering
        # a wall. Only native cell selection and residual storage differ.
        from . import support_cold_fast
        floor_args["numeric"] = support_cold_fast
    try:
        stable = moving if zones is None else zones.retained
        if local is None:
            chart, plane = support.fit(ev, cam, stable, **floor_args)
        else:
            chart, plane = local.ground.fit(ev, cam, stable)
        trace.update(floor=plane, floor_observed=True)
    except measure.NUMERIC as exc:
        if not uprights or str(exc) not in NO_FLOOR:
            raise
        trace.update(floor_error=str(exc), floor_observed=False)
    trace["floor_ms"] = 1000.*(perf_counter()-before)-trace["evidence_ms"]
    trace["setup_ms"] = 1000.*(perf_counter()-before)
    checkpoint("floor")
    if trace["floor_observed"]:
        trace["source"] = "measured_floor"
        # Share the accelerated nomination cache only for this measured floor.
        # Compact proposals, refinement, release checks and tracking retain chart.
        nominee = cold_seed.prepare(chart, ev.eyes)
        # The E99 open-face slot is possible only after header verification.
        # Only change how the measured-floor search batches identical votes.
        if facet_slot is None:
            lid_probes, side_probes = cold_seed.probes(nominee)
        else:
            lid_probes, side_probes = cold_seed.probes(nominee, grouped=True)
        lid = solve.shot(lambda: bootstrap.lid(nominee, ev, probes=lid_probes))
        checkpoint("lid")
        options = {}
        if local is not None:
            from functools import partial
            options["extra"] = partial(local.fast_rim.candidates, checkpoint=checkpoint)
            options["full_face"] = lambda box: local.fold.confirm(box, cam, ev)
            if zones is not None:
                options["partition"] = lambda hits: local.isolation.stationary_hits(hits, zones, trace)
        sides = solve.shot(lambda: track_seed.pairs(nominee, ev, frames, probes=side_probes,
                                                    checkpoint=checkpoint, **options))
        checkpoint("sides")
        if local is not None and "dims" in sides:
            lid = local.inspect_lid(lid, chart, ev, frames)
            if "dense_fold" in sides["evidence"]:
                trace["dense_fold"] = sides["evidence"]["dense_fold"]
        for k, result in (("lid", lid), ("sides", sides)):
            trace[k] = result.get("reason", "ok")
            trace[k+"_ms"] = result["ms"]
        if options:
            # A moving scene needs the independently witnessed pair, even when
            # a lid alone could produce a plausible, smaller static outline.
            need("dims" in sides, trace["sides"])
        proposal = inference.select(solve.combine(dict(reason="no_reference"), lid), sides)
        if compact and proposal.get("reason") == "missing_views":
            # The optional compact route needs an actual floor and may
            # never resolve a disagreement by picking the preferred shape.
            from . import discover_compact
            start = perf_counter()
            try:
                proposal = discover_compact.find(chart, ev, frames, trace, checkpoint=checkpoint)
                trace["source"] = "measured_compact"
            except measure.NUMERIC as exc:
                trace["compact_error"] = str(exc)[:72]
            finally:
                trace["compact_ms"] = 1000.*(perf_counter()-start)
        need("dims" in proposal, proposal.get("reason", "missing_views"))
    else:
        from . import discover_planes
        cache = [] if facet_slot is not None else None
        start = perf_counter()
        try:
            kwargs = {} if cache is None else dict(wall_cache=cache)
            chart, proposal, trace["walls"] = discover_planes.find(
                ev, cam, frames, checkpoint=checkpoint, **kwargs)
            trace["source"] = trace["walls"]["source"]
        except measure.NUMERIC as exc:
            trace["walls_error"] = str(exc)[:72]
            # Only unresolved wall extent can yield an *open* preview. A
            # rejected motion/exposure check, competing solved cuboids, or a
            # contradictory measured floor must never enter this path.
            if cache and str(exc) == "unresolved_uprights":
                from . import flank
                begin = perf_counter()
                try:
                    preview = flank.seed(ev, cam, frames, zones, rays, cache[0], checkpoint,
                                         timing=trace)
                    checkpoint("open_faces")
                    facet_slot.append(preview)
                except measure.NUMERIC as refusal:
                    trace["facets_error"] = str(refusal)[:72]
                finally:
                    trace["facets_ms"] = 1000.*(perf_counter()-begin)
            # Keep the original, closed-box rejection even with a preview.
            raise ValueError(trace["floor_error"]) from exc
        finally:
            trace["walls_ms"] = max(0., 1000.*(perf_counter()-start)-trace.get("facets_ms", 0.))
    checkpoint("proposal")
    start = perf_counter()
    if zones is not None:
        zones.disjoint(proposal)
    engine = current.Refit(chart, ev.eyes, *ev.observed, proposal)
    if temporal_guard or compact:
        half_check(trace, ev, engine)
    checkpoint("halves")
    visibility.check(frames, cam, proposal)
    solid_evidence.check(proposal, cam, ev.eyes, ev.observed, refit=engine)
    trace["confirm_ms"] = 1000.*(perf_counter()-start)
    trace["ms"] = (perf_counter()-before)*1000.
    return Initial(chart, ev, proposal, engine, trace, zones)


def reviewed(state, frames, mode):
    """Install a reviewed anchor only after the exact same native gates."""
    need(mode in MODES, "unknown_review")
    state.trace["refinement"] = mode
    if mode == "seed":
        return state
    if not state.trace.get("floor_observed", True):
        state.trace["review"] = "unobserved_floor"
        return state
    start = perf_counter()
    try:
        if mode == "six":
            proposal = state.review(frames)
        else:
            from . import refine
            proposal = refine.propose(state)
        status = proposal["review"]
        if not status["applied"]:
            state.trace["review"] = status.get("reason", "seed")[:72]
            return state
        chart, ev = state.chart, state.evidence
        if state.zones is not None:
            state.zones.disjoint(proposal)
        engine = current.Refit(chart, ev.eyes, *ev.observed, proposal)
        visibility.check(frames, chart.cam, proposal)
        solid_evidence.check(proposal, chart.cam, ev.eyes, ev.observed, refit=engine)
        if "half_check" in state.trace:
            half_check(state.trace, ev, engine, review=True)
            if state.trace.get("source") == "measured_compact":
                from . import discover_compact
                state.trace["review_held"] = discover_compact.recheck(proposal, chart, ev, frames)
        state.trace["review"] = status.get("path", "six")
        return Initial(chart, ev, proposal, engine, state.trace, state.zones)
    finally:
        state.trace["review_ms"] = 1000.*(perf_counter()-start)


class Confirm:
    """The receiving stream owns provenance, continuity and freshness checks."""
    def __init__(self, initial, anchor, rays):
        relative = initial.trace.get("refinement") == "refine"
        tracker = initial.engine
        if initial.trace.get("local_certified"):
            from ..v20.reentry.repeatable import prospective
            tracker = prospective(initial)
            initial.trace["paired_probes"] = tracker is not initial.engine
        self.lock = Lock(tracker, initial.evidence.eyes, differential=relative,
                         stable=initial.evidence.observed[1])
        self.proposal = initial.proposal
        self.source = initial.trace["source"]
        # These describe *this anchor*. A missing independent review must
        # never be converted into either positive or negative roof evidence.
        self.provenance = dict(anchor_source=self.source,
                               anchor_method=self.proposal["method"])
        review = self.proposal.get("review", {})
        if review.get("applied") is True:
            roof = review.get("checks", {}).get("roof_evidence")
            if roof in ("native", "line", "band", "unresolved"):
                self.provenance["anchor_roof"] = roof
        checked = initial.trace.get("review_half_check", initial.trace.get("half_check"))
        if checked:
            self.provenance["temporal_faces"] = len(checked)
        self.eye_keys = ()
        guard_type = Guard
        if initial.trace.get("local_certified"):
            from ..v20.reentry.line_light import Guard as guard_type
            self.provenance["two_walls_confirmed"] = True
            self.provenance["paired_probes"] = initial.trace["paired_probes"]
            self.provenance["texture_probes"] = initial.trace.get("texture_probes", False)
        self.guard = (guard_type(anchor, rays, self.proposal, initial.zones)
                      if initial.zones is not None else None)
        if self.guard is not None:
            initial.trace["scope"] = "packed" if self.guard.packed is not None else "portable"

    def challenge(self, data, frame):
        if self.guard is not None:
            # Global motion was present during the burst: never promote a
            # newly changed region of the hull to a stationary measurement.
            raw = np.frombuffer(frame["raw"], DTYPE).reshape(480, 640)
            latest = self.guard.before(raw)
        box = self.lock.update(data[:2], data[2], data[3])
        box["evidence"].update(self.provenance)
        if self.guard is not None:
            self.guard.after(box, latest)
        return box


def verified(geom, frames):
    """Capture header errors are data faults; do not swallow solver bugs."""
    try:
        cadence.order(frames, geom)
        need(len({f["crc32"] for f in frames}) == 8, "repeated_exposure")
        raw, keys = [], []
        for f in frames:
            geom.identity(f)
            keys.append(eye_keys(f))
            c = f["certificate"]
            need(abs(c["skew_lines"]) <= 1., "unsynchronized")
            need(c["loc_ok"] and not c["loc_error"], "unverified_locator")
            desc = measure.describe(f)
            need(cadence.binocular(desc), "poor_signal")
            raw.append(np.frombuffer(f["raw"], DTYPE).reshape(480, 640))
        need(all(len(set(k)) == 8 for k in zip(*keys)), "repeated_eye")
        return raw, tuple(keys)
    except (AttributeError, IndexError, KeyError, TypeError) as exc:
        raise ValueError("invalid_initial_header") from exc


def prior_eyes(frames, keys, retained):
    """Reusing an admitted frame in an overlapping window is legitimate.

    Changing *either* camera while recycling its partner in another identity
    cannot count towards a new burst, including frames the UI did not analyse.
    No camera arrays or mutable receiver state cross this boundary.
    """
    if not retained:
        return
    term = retained[-1]
    need(len(frames) == len(keys) == 8 and term.number == frames[-1]["frame_id"]
         and term.crc == frames[-1]["crc32"] and term.tick == frames[-1]["certificate"]["tick"],
         "wrong_burst_end")
    owners = [{r.eyes[i]: r for r in retained} for i in range(2)]
    for f, pair in zip(frames, keys, strict=True):
        for i in range(2):
            prior = owners[i].get(pair[i])
            if prior is not None:
                need((prior.session, prior.number, prior.tick, prior.crc, prior.eyes)
                     == (term.session, f["frame_id"], f["certificate"]["tick"], f["crc32"], pair),
                     "replayed_burst_eye")


def initialize(geom, frames, rays=None, *, trace=None, refinement="seed", uprights=True,
               compact=False, temporal_guard=False, checkpoint=uninterrupted, facet_slot=None,
               retained=(), paired_floor=False, slot=None, auto_scope=False):
    t = perf_counter()
    trace = {} if trace is None else trace
    try:
        checkpoint("queue")
        raw, keys = verified(geom, frames)
        checkpoint("verified")
        prior_eyes(frames, keys, retained)
        trace["decode_ms"] = 1000.*(perf_counter()-t)
        if facet_slot is not None:
            need(not facet_slot and refinement == "refine" and temporal_guard and
                 cadence.speed(geom) == 42 and rays is not None, "invalid_facet_slot")
        kwargs = dict(facet_slot=facet_slot) if facet_slot is not None else {}
        if auto_scope:
            from ..v20.reentry import stationary
            need(paired_floor and not compact and facet_slot is not None
                 and geom.wire.epoch == 99 and type(rays) is scoped_motion.Rays,
                 "invalid_auto_scope")
            # Commit to one route before either solver sees the object.
            paired_floor = stationary.measure_scope(raw) > 1.
            trace["support_policy"] = "two_walls" if paired_floor else "whole_frame"
            if not paired_floor:
                slot = None
        if paired_floor:
            from ..v20.reentry import local
            need(facet_slot is not None and not compact and geom.wire.epoch == 99
                 and isinstance(rays, scoped_motion.Rays), "local_measure_only")
            uprights = False
            kwargs["local"] = local
        if slot is not None:
            need(paired_floor, "local_measure_only")
            fitted = slot.fit(raw, measure.camera(geom), rays, trace, checkpoint)
        else:
            try:
                fitted = cold(raw, measure.camera(geom), rays=rays, trace=trace,
                              uprights=uprights, compact=compact, temporal_guard=temporal_guard,
                              checkpoint=checkpoint, **kwargs)
            finally:
                if facet_slot:
                    facet_slot[0].eye_keys = tuple(keys)
            checkpoint("nomination")
            initial = fitted
            fitted = reviewed(initial, raw, refinement)
            if paired_floor:
                # No manual request, reference object, retired result or previous
                # frame can become an anchor. Publish only after new challenges.
                local.certify(initial, fitted)
                trace["local_certified"] = True
        checkpoint("reviewed")
        trace["method"] = fitted.proposal.get("method", "unknown")
        result = Confirm(fitted, raw[-1], rays)
        result.eye_keys = tuple(keys)
        checkpoint("confirmed")
    except Retired:
        return None, "withdrawn", 1000.*(perf_counter()-t)
    except measure.NUMERIC as exc:
        return None, str(exc)[:72], 1000.*(perf_counter()-t)
    return result, "", 1000.*(perf_counter()-t)
