"""LIVE-only motion authorization and OHX1 geometry in separate workers.

This controller is an isolated localhost diagnostic. It has no interface to
hardware control or the production measurement state.
"""

from collections import deque
from concurrent.futures import ThreadPoolExecutor, TimeoutError
from time import perf_counter
from ...panels import need
from .. import hd
from ..multi_chain import Angles
from ..auto_pose.timeline import Timeline
from ..turn_witness import Track
from .book import CaptureBook


class Motion:
    def __init__(self, camera):
        self.queue = deque()
        self.worker = ThreadPoolExecutor(1, thread_name_prefix="continuity")
        self.tracker = Track(camera)
        self._review = ThreadPoolExecutor(1, thread_name_prefix="turn-review")
        self._requested = False
        self._proof = None
        self.evidence = None
        self.path = []
        self.finished = []
        self.permits = []
        self.failure = None
        self.max_pending = 0
        self.report_ms = None
        self.ready = None

    def _report(self, spans, start):
        # Track.report snapshots the ledger under its guard. The expensive
        # bridge and print checks can run while later LIVE frames arrive.
        result = self.tracker.report(spans)
        ready = perf_counter()
        return result, (ready - start) * 1000., ready

    def _poll(self):
        task = self._proof
        if task is not None and task.done():
            self._proof = None
            self.evidence, self.report_ms, self.ready = task.result()

    def _work(self, f, spans):
        t = perf_counter()
        status = self.tracker.observe(f)
        t2 = perf_counter()
        result = None
        if spans:
            result = self._review.submit(self._report, spans, t2)
        return (
            f.seq,
            status["chain"],
            status["tracks"],
            status["stereo_links"],
            status["reason"],
            1000 * (t2 - t),
            status["terminal"],
            result,
            t2,
            perf_counter(),
        )

    def _pop(self):
        seq, chain, tracks, links, reason, ms, terminal, proof, t, done = (
            self.queue.popleft().result()
        )
        self.path.append((seq, chain, tracks, links, reason, ms))
        self.finished.append((seq, done))
        if terminal:
            self.failure = self.failure or reason
        if proof is not None:
            self._proof = proof

    def push(self, f, intervals):
        if self.tracker is None:
            return
        while self.queue and self.queue[0].done():
            self._pop()
        self._poll()
        if intervals:
            if self._requested:
                self.failure = self.failure or "duplicate_motion_review"
            self._requested = True
        if len(self.queue) >= 12:
            self.failure = self.failure or "motion_backlog"
        if self.failure:
            return
        self.queue.append(self.worker.submit(self._work, f, intervals))
        self.max_pending = max(self.max_pending, len(self.queue))

    def passed(self, seq, deadline):
        """Only a candidate joint can use the remaining receive budget.

        A late classification is useful in the offline trajectory but must
        never turn a previous frame into a positive observation.
        """
        self._poll()
        if (self.tracker is None or self.failure or self.evidence is None or self.ready is None
                or not self.evidence["compatible"]):
            return False
        while self.queue:
            if not self.queue[0].done():
                remaining = deadline - perf_counter()
                if remaining <= 0:
                    return False
                try:
                    self.queue[0].result(timeout=remaining)
                except TimeoutError:
                    return False
            self._pop()
        # A subsequent box retains the source frame numbers. A stop ID
        # must identify a row in *this* uninterrupted local track.
        if not self.path:
            return False
        seal = self.evidence["request"][-1][1]
        index = seal - self.path[0][0]
        eligible = bool(
            not self.failure
            and self.evidence["chain_still_observed"]
            and self.path
            and seq == self.path[-1][0] == self.finished[-1][0]
            and self.ready <= self.finished[-1][1] <= deadline
            and 0 <= index < len(self.path) and self.path[index][0] == seal
            and self.path[-1][1] is not None
            and self.path[-1][1] == self.path[index][1]
        )
        if eligible:
            self.permits.append((seq, self.path[-1][1], self.finished[-1][1], deadline))
        return eligible

    def close(self):
        self.worker.shutdown(wait=True)
        self._review.shutdown(wait=True)
        try:
            while self.queue:
                self._pop()
            self._poll()
        finally:
            # The motion proof and per-frame rows are independent of the
            # private optical patches and the live support-plane images.
            self.tracker = None
            self.queue.clear()


class Session(Angles):
    # The 90 + 7 packet schedule still gates the next generation in Timeline.
    # Only computation after a fully joined history may overlap collection.
    _pipeline_history = True

    def __init__(self, profile, camera, *, authorize, fast_still=True, rebin=False,
                 packed=False, isolated_identity=False, first_seq=1, **kw):
        need(type(first_seq) is int and 0 < first_seq <= 0xffffffff, "invalid_first_seq")
        self.first_seq = first_seq
        need(type(packed) is bool, "invalid_scan_mode")
        need(type(isolated_identity) is bool and (not isolated_identity or rebin),
             "invalid_identity_mode")
        need(type(fast_still) is bool and type(rebin) is bool and (not rebin or fast_still),
             "invalid_preparation_mode")
        need(kw["mode"] == "extent" and kw["fixed"] is False, "moving_diagnostic_only")
        super().__init__(profile, camera, **kw)
        self.actor = CaptureBook(profile, camera, source=kw["source"], grid_sha=kw["grid_sha"],
                                 fast=fast_still, rebin=rebin, packed=packed,
                                 isolated_identity=isolated_identity)
        self.fast_still = fast_still
        self.rebin = rebin
        self.packed = packed
        self.timeline = Timeline(camera)
        self.post = authorize
        self.track = Motion(camera)
        self.log = []
        self._closed = False

    def cut(self, reason):
        if self.actor is None:
            return
        super().cut(reason)
        self.timeline.cut(reason)
        self.track.failure = self.track.failure or str(reason)

    def _take(self, f, record):
        seq = f.seq
        need((self.log and seq == self.log[-1][0] + 1) or
             (not self.log and seq == self.first_seq), "sequence")
        t = perf_counter()
        # The final exposure window is sealed. No later frame can start
        # another one, so independent tracking need not wait for selection.
        earlier = self.timeline.entries
        parallel = len(earlier) == 3 and seq > earlier[-1].first + 10
        if parallel:
            self.track.push(f, None)
        status = self.timeline.live(f)
        seq, step, current = status
        self.log.append((*status, 1000 * (perf_counter() - t)))
        if step == "request":
            need(current == len(self.timeline.entries), "generation")
            self.post(current, seq)
        spans = None
        entries = self.timeline.entries
        if entries and seq == entries[-1].first + 10:
            self.actor.lock_window(entries[-1], seq)
            if len(entries) == 3:
                spans = tuple((k.first, k.first + 10) for k in entries)
        if not parallel:
            self.track.push(f, spans)
        if record and seq == record["fence"] + 1:
            need(
                0 < record["generation"] <= len(entries)
                and seq == entries[record["generation"] - 1].first,
                "unexpected_receipt",
            )
        valid, joint, old, why = super().live(f, record)
        if not valid:
            return valid, joint, old, why
        if not current or not self.audit or self.audit[-1]["visit"] != current:
            self.retired.append(dict(seq=seq, reason="no_longer_held", visit=self.count))
            self.screen = None
            return False, False, False, "no_longer_held"
        # A compatible contour can still fail the independent legacy gate.
        # Keep the diagnostic, but no motion permit or joint status.
        if not self.publishable(valid, old):
            return valid, False, old, "historical_veto" if not old else "ineligible_visit"
        # Do not wait on an older frame's work beyond the per-frame budget.
        # With no joint result there is no extra blocking on the preview path.
        if joint and not self.track.passed(seq, min(t + .014, f.complete_s + .020)):
            return False, False, False, "motion_witness_missing"
        return valid, joint, old, why

    def still(self, f, receipt):
        if not self._closed:
            super().still(f, receipt)

    def live(self, f, record):
        if self._closed:
            return False, False, False, "session_closed"
        if not self.failure:
            try:
                return self._take(f, record)
            except (KeyError, ValueError, RuntimeError) as e:
                self.cut(e)
        return False, False, False, self.failure

    def close(self):
        if self._closed:
            return
        self._closed = True
        try:
            self.pool.shutdown(wait=True)
            if self.future is not None and not self.failure:
                self._harvest()
        except (KeyError, ValueError, RuntimeError) as e:
            self.cut(e)
        finally:
            try:
                self.track.close()
            finally:
                # snapshot() only reads the ledger. The selector still
                # owns the last LIVE frame and two pose reference images.
                self.timeline.selector = None
                self.post = None
                super().close()

    def append_evidence(self, result, trace):
        need(self._closed, "workers_running")
        result["hands_free"] = dict(
            fast_still=self.fast_still,
            rebin=self.rebin,
            single_pass_review=self.fast_still,
            packed=self.packed,
            session=self.timeline.snapshot() if self.log else None,
            tracking=hd._plain(self.track.evidence),
            tracking_error=self.track.failure,
            peak_queued=self.track.max_pending,
            report_ms=self.track.report_ms,
            proof_ready=self.track.ready,
            solved_after_end=any(r["ready"] > result["source"]["stop"] for r in self.audit),
            authorized=False,
        )
        trace["observer"] = self.log
        trace["track"] = self.track.path
        trace["track_done"] = self.track.finished
        trace["track_permits"] = self.track.permits
