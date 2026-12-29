"""One fixed-camera capture session. No imagery reaches the status path."""

from dataclasses import replace
from copy import deepcopy
from threading import Event, Lock
from time import perf_counter
from .. import trackproof as tp, constrained, hd_probe, hd, still_fast, floor_shift
from .. import review_once
from ..auto_pose.timeline import Request
from ...panels import need


class CaptureBook:
    """Same admission checks as trackproof, with a different estimator.

    Only eight verified pictures inform each visit, including a partial
    initialization if permitted by constrained. The per-visit Q6 verdict
    never flows back into preparation or fit. No late rescue of a failed
    exposure. Declared identity and support are hypotheses for simulation.
    """

    def __init__(self, profile, camera, *, source, grid_sha, fast=False, rebin=False,
                 packed=False, isolated_identity=False):
        need(type(isolated_identity) is bool and (not isolated_identity or rebin),
             "invalid_identity_mode")
        self.isolated_identity = isolated_identity
        need(type(packed) is bool, "invalid_scan_mode")
        if packed:
            from ..trackproof.packed import connect
            connect()
        self.packed = packed
        need(type(fast) is bool and type(rebin) is bool and (not rebin or fast),
             "invalid_preparation_mode")
        self.engine = still_fast if fast else constrained
        self.detector = "edge_refit" if rebin else "constrained"
        self.rebin = rebin
        self.cam = hd_probe.camera(camera, require_hd=True)
        self.profile = profile
        self.header = tp._header(profile, self.cam, grid_sha, source)
        self.serial = Lock()
        self.guard = Lock()
        self.abort = None
        self._withdrawn = Event()
        self.visits = []
        self._originals = []
        self.outcome = None
        self.windows = []

    def lock_window(self, request, seq):
        """Latch exactly once at the last live check, long before OHX1 release.

        Keep an invalid generation for transport ordering, never as a pose.
        A later withdrawal after this cutoff revokes the live overlay only.
        """
        with self.guard:
            need(not self.abort and type(request) is Request
                 and request.generation == len(self.windows)+1 <= 3
                 and seq == request.first + 10, "wrong_window")
            self.windows.append((request.first, request.record(seq)["stationary"]))

    def _checkpoint(self):
        # Escape the solver's numeric fallback. The worker translates this
        # to a cancelled request, keeping the original withdrawal reason.
        if self._withdrawn.is_set():
            raise RuntimeError("cancelled")

    def cut(self, why):
        with self.guard:
            self.abort = self.abort or str(why)[:96] or "cut"
            self._withdrawn.set()
            self.visits.clear()
            self._originals.clear()
            self.outcome = None
            self.windows.clear()

    def _retire_arrays(self):
        """Worker only, under guard. Do not free image storage on the LIVE loop.

        The admission proof must survive to reject cross-generation repeats,
        even when movement made the three-stop hypothesis impossible.
        """
        self.visits[:] = [(receipt, None, (), stamp) for receipt, _, _, stamp in self.visits]
        self._originals.clear()

    def add(self, burst, marks, tail, *, record, native_crc, live_crc):
        with self.serial:
            with self.guard:
                need(not self.abort, "cut")
                previous = tuple(row[0] for row in self.visits)
            begin = perf_counter()
            try:
                need(len(previous) < 3, "too_many")
                visit = tp.bind(
                    self.profile, tuple(burst), tuple(marks), tuple(tail), deepcopy(record), previous,
                    packed=self.packed
                )
                self._checkpoint()
                verified = tp._reference(visit, native_crc, live_crc, True)
                stamp = tp._visit(self.header, visit, self.detector, verified)
                with self.guard:
                    idx = len(previous)
                    need(not self.abort and visit.generation == idx + 1
                         and idx < len(self.windows)
                         and self.windows[idx][0] == visit.stamps[0].seq, "unverified_window")
                    stationary = self.windows[idx][1]
                    if not stationary:
                        self._retire_arrays()
                        self.visits.append((replace(visit, images=()), None, (), stamp))
                        return dict(tp._failed("moving_stop"), stop=visit.generation,
                                    evidence=stamp, fit_ms=0.,
                                    admission_ms=1000.*(perf_counter()-begin))
                admitted = perf_counter()
                if self.rebin:
                    from .regions import refit
                    prepared = refit(visit.images[:8], self.cam, checkpoint=self._checkpoint)
                else:
                    prepared = self.engine.prepare(visit.images[:8], self.cam)
                self._checkpoint()
                final = visit.images[8:]
                original = None
                if self.rebin:
                    original = review_once.Original(prepared.initial, self.cam, final)
                    independent = original.proof()
                elif self.engine is still_fast:
                    independent = review_once.one(prepared.initial, self.cam, review_once.planes(final))
                else:
                    independent = constrained._one(prepared.initial, self.cam, list(final))
                visible = prepared.ordinary and independent["strict"]
                reason = independent["reason"] if prepared.ordinary else prepared.reason
                # Prior checks need stamps, eye hashes and times, not the raw burst.
                entry = (replace(visit, images=()), prepared, final, stamp)
                response = dict(
                    tp._FLAGS,
                    stop=visit.generation,
                    evidence=stamp,
                    eligible=bool(visible),
                    model=prepared.initial if visible else None,
                    reason=reason,
                    window=independent.get("original"),
                    admission_ms=(admitted - begin) * 1000.0,
                    fit_ms=(perf_counter() - admitted) * 1000.0,
                )
            except tp._REJECT as e:
                self.cut(e)
                raise ValueError(str(e)) from e
            with self.guard:
                need(not self.abort, "cancelled")
                self.visits.append(entry)
                if original is not None:
                    self._originals.append(original)
                # A later stop may have moved while this fit was in flight.
                # Its failure doesn't revoke this single independent result.
                if any(not ok for _, ok in self.windows):
                    self._retire_arrays()
            return deepcopy(response)

    def solve(self, mode, *, confirmed=False, same_support=False):
        with self.serial:
            with self.guard:
                need(
                    not self.abort
                    and mode == "extent"
                    and confirmed is True
                    and same_support is True,
                    "explicit_diagnostic_required",
                )
                need(len(self.visits) == 3, "three_stops")
                if self.outcome is not None:
                    return deepcopy(self.outcome)
                visits = list(self.visits)
                originals = tuple(self._originals)
                if any(e[1] is None for e in visits):
                    self._retire_arrays()
                    return tp._refusal("moving_stop")
            begin = perf_counter()
            try:
                solver, options = self.engine, {}
                if self.rebin:
                    from .. import differential
                    solver = differential
                    options["parallel_check"] = True
                    options["batched"] = True
                    options["quick_print"] = True
                    options["checkpoint"] = self._checkpoint
                    if self.isolated_identity:
                        options["isolated_usage"] = {}
                plan = solver.freeze([e[1] for e in visits], confirmed=True, same_support=True, **options)
                self._checkpoint()
                identity_usage = options.get("isolated_usage")
                diagnostic = (floor_shift.before_release(plan, [e[1] for e in visits])
                              if self.engine is still_fast else None)
                sealed = perf_counter()
                held = [[(f["disp_q"], f["conf"]) for f in e[2]] for e in visits]
                stamps = [e[3]["visit_sha"] for e in visits]
                with self.guard:
                    need(not self.abort, "cancelled")
                    self._retire_arrays()
                del visits
                reviewer = review_once if self.engine is still_fast else constrained
                options = dict(originals=originals) if self.rebin else {}
                result = reviewer.review(plan, held, independent=True, **options)
                del held
                self._checkpoint()
                hint = floor_shift.guidance(diagnostic, result)
                if hint is not None:
                    result["retake"] = hint
                proof = dict(
                    self.header,
                    visit_sha=stamps,
                    plan=plan.digest,
                    solver=self.detector,
                    linearization="fixed_pairs_13" if self.rebin else "finite_difference",
                    packed=self.packed,
                    parallel_identity=self.rebin,
                    batched_difference=self.rebin,
                    ordered_seed_rows=self.rebin,
                    reviewer=reviewer.__name__.rsplit(".",1)[-1],
                    hypothesis_only=True,
                )
                if self.isolated_identity:
                    proof["isolated_identity"] = True
                    result["identity_usage"] = identity_usage
                result.update(
                    evidence=dict(proof, series_sha=tp.digest(proof)),
                    current=False,
                    eligible=bool(result["accepted"]),
                    eligibility_reason=result["reason"],
                    prepare_joint_ms=1000.0 * (sealed - begin),
                    check_joint_ms=1000.0 * (perf_counter() - sealed),
                    solve_ms=1000.0 * (perf_counter() - begin),
                )
                result = hd._plain(result)
            except tp._REJECT as e:
                self.cut(e)
                raise ValueError(str(e)) from e
            with self.guard:
                need(not self.abort, "cancelled")
                self.outcome = result
            return deepcopy(result)
