"""One optional single-face search alongside the registered cuboid controller.

The input, cuboid solver, validated FPGA point cloud and alert path remain
current-frame operations. Only the secondary chart/point search may abstain
on a missed deadline. A late job is never a response to another exposure.
"""
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor, wait
from time import perf_counter

from . import survey, tracking, surface_slot
from .observability import view as assess_view
from .. import measure
from ..panels import need


class SideLane:
    # Bound search waiting from the start of the panel iteration. Includes
    # metadata, copies and the always-on registered geometry update.
    budget_s = .012

    def __init__(self, tracker, marker, *, adaptive=False):
        self.tracker, self.marker = tracker, marker
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="current-surface")
        self.job = None
        self.seq = 0
        self.token = self.applied = 0
        self.adaptive = adaptive
        self.last_signal = None
        self.counts = Counter()
        self.sources = Counter()
        self.waits = deque(maxlen=18000)
        self.elapsed = deque(maxlen=18000)
        self.closed = False

    def reset(self):
        # Only the single worker writes tracker and marker state. Invalidate
        # immediately and reset them on the next use, even after a quick resume.
        self.token += 1
        self.last_signal = None

    def _observe(self, tag, f, meta, data):
        token, _, stamp = tag
        if token != self.applied:
            self.tracker.reset()
            self.marker.reset()
            self.applied = token
        start = perf_counter()
        outcome = self.tracker.update(meta, data)
        if outcome.get("stable") and outcome.get("plane"):
            outcome["view"] = assess_view(outcome["plane"], meta["cam"])
        surface = self.marker.update(f, meta, outcome, data)
        need(stamp == survey.stamp(meta), "changed_survey_stamp")
        return tag, outcome, surface, (perf_counter()-start)*1000.

    def _take(self, expected=None):
        job, self.job = self.job, None
        tag, outcome, surface, ms = job.result()
        self.elapsed.append(ms)
        self.counts["completed"] += 1
        if (self.adaptive and tag[0] == self.token
                and (outcome.get("stable") or surface.get("available"))):
            # A late positive may only request a time budget for an upcoming
            # independent exposure. No position, measurement or image is kept.
            self.last_signal = tag[2]
        if expected is None:
            self.counts["discarded"] += 1
            self.counts["discarded_face"] += int(bool(outcome.get("stable")))
            self.counts["discarded_position"] += int(bool(surface.get("available")))
            return
        need(tag == expected, "wrong_surface_ticket")
        return outcome, surface

    def start(self, f, meta, data, *, occupied=False):
        need(not self.closed, "closed_surface_lane")
        self.counts["frames"] += 1
        self.seq += 1
        if self.job is not None and self.job.done():
            self._take()
        try:
            tracking.allowed(meta)
        except measure.NUMERIC as exc:
            self.reset()
            return str(exc)[:72]
        # A pending three-dimensional challenge has priority. Its own
        # successful measurements are located synchronously on the FPGA grid.
        if occupied:
            self.reset()
            return "cuboid_check"
        if self.job is not None:
            return "surface_busy"
        need(len(data)==4 and not any(a.flags.writeable for a in data), "mutable_survey")
        key = (self.token, self.seq, survey.stamp(meta))
        # Do not let a later auto.update attach a box to this snapshot.
        view = dict(meta, frame=dict(meta["frame"]))
        view.pop("solid", None)
        self.job = self.pool.submit(self._observe, key, f, view, data)
        self.counts["submitted"] += 1
        return key

    def finish(self, request, f, meta, data, started):
        begin = perf_counter()
        solid = meta.get("solid", {})
        box = solid.get("state") == "live"
        blank = dict(stable=False, votes=0, mode="survey", volume=box)
        if box:
            self.reset()
            # If current() rejects the candidate, do not substitute any
            # other point. Slot choice includes the original Q6 and XYZ CRCs.
            surface = surface_slot.current(f, meta, blank, data)
            outcome = dict(blank, reason="cuboid")
            self.counts["cuboid_priority"] += 1
        else:
            if solid.get("state") == "facets":
                self.reset()
                request = "facet_preview"
            elif solid.get("pose") is not None:
                self.reset()
                request = "cuboid_check"
            if isinstance(request, tuple):
                if request != (self.token, self.seq, survey.stamp(meta)):
                    request = "surface_reset"
                else:
                    need(self.job is not None, "missing_surface_ticket")
                    remaining = started+self.budget_s-perf_counter()
                    if not self.job.done() and remaining > 0.:
                        # Keep searching while the main geometry work runs.
                        # Reserve the remainder only for a recently observed
                        # surface in this camera generation (at most 10 frames).
                        gap = survey.intervals(request[2], self.last_signal)
                        if not self.adaptive or (gap is not None and gap <= 10):
                            self.counts["waited"] += 1
                            wait((self.job,), timeout=remaining)
                        else:
                            self.counts["overlap_only"] += 1
                    if not self.job.done():
                        request = "surface_deadline"
            if isinstance(request, str):
                self.counts[request] += 1
                outcome = dict(blank, reason=request)
                surface = dict(available=False, reason=request)
            else:
                outcome, surface = self._take(request)
                outcome = dict(outcome, volume=False)
                self.counts["paired"] += 1
                self.counts["paired_face"] += int(bool(outcome.get("stable")))
        if surface.get("available"):
            need(surface.get("token")==meta["frame"] and surface["cloud_crc"]==f["xyz_crc"],
                 "unmatched_surface")
            self.counts["paired_position"] += 1
        self.sources[surface.get("source",surface.get("reason","unknown"))] += 1
        elapsed = 1000.*(perf_counter()-begin)
        self.waits.append(elapsed)
        return outcome, dict(surface, elapsed_ms=surface.get("elapsed_ms", elapsed), join_ms=elapsed)

    def close(self):
        if self.closed:
            return
        self.closed = True
        self.pool.shutdown(wait=True)
        if self.job is not None:
            self._take()
        need(self.counts["submitted"]==self.counts["completed"]==
             self.counts["paired"]+self.counts["discarded"], "unfinished_surface")

    def report(self):
        from .stream import quantiles
        return dict(budget_ms=self.budget_s*1000., adaptive=self.adaptive, counts=dict(self.counts),
                    committed=dict(self.sources), worker_ms=quantiles(tuple(self.elapsed)),
                    join_ms=quantiles(tuple(self.waits)))
