"""One-slot asynchronous discovery and fail-closed, current-frame release.

This controller runs only on complete decoder output. Its worker can *nominate*
a pose but can never publish to the UI. The worker has neither a socket nor a
file path. A stalled worker cannot hold the receiver or a queue of old frames.
"""
from collections import Counter, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import time

import numpy as np

from .. import measure
from ..optics import native
from ..panels import need
from ..quality.scoped_motion import Rays
from ..studio import cadence, tracking
from ..studio.stream import quantiles
from . import acquire, renewal
from .work_cut import StopWork


@dataclass(frozen=True)
class Receipt:
    session: tuple
    number: int
    tick: int
    crc: int
    eyes: tuple


@dataclass(frozen=True)
class Nomination:
    serial: int
    stamp: Receipt
    start_time: float
    submitted: float
    crcs: frozenset
    trace: dict
    stop: StopWork = field(default_factory=StopWork, compare=False, repr=False)
    facets: list = field(default_factory=list, compare=False, repr=False)
    continuity: int = 0


class Automatic:
    def __init__(self, geom, grid=None, *, refinement="seed", uprights=True, compact=False,
                 temporal_guard=False, kernels=None, open_faces=False):
        need(native.connect(), "native_unavailable")
        need(refinement in acquire.MODES, "unknown_review")
        self.geom = geom
        self.rate = cadence.speed(geom)
        self.kernels = kernels
        self.pose_kernel = None
        self.change_kernel = None
        self.refinement, self.uprights = refinement, uprights
        self.compact = compact
        self.temporal_guard = temporal_guard or compact
        self.rays = Rays(grid) if grid is not None else None
        need(not open_faces or (self.rays is not None and temporal_guard and
             self.rate == 42 and refinement == "refine"), "invalid_facet_mode")
        self.open_faces = open_faces
        self.paired_floor = False
        self.discovery = None
        self.auto_scope = False
        self.continuity = 0
        # A guard can reject a frame that is still visible in the RX ring.
        # Never let a fresh automatic attempt consume such a frame.
        self.hold_search = False
        self.clean_head = None
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="cuboid")
        self.job = self.pending = None
        self.serial = 0
        self.stats = Counter()
        if open_faces:
            # This session owns its Rays instance. Only the fixed geometry
            # may survive a reset; live proposals, masks and votes may not.
            from . import calibration_only
            prepared = calibration_only.prepare(self.rays)
            self.stats["calibration_tables" if prepared else "portable_geometry"] += 1
        self.elapsed = deque(maxlen=5000)
        self.warmup = deque(maxlen=500)
        self.delay = deque(maxlen=500)
        self.shapes = deque(maxlen=5000)
        self.stages = defaultdict(lambda: deque(maxlen=5000))
        self.states = Counter()
        self.reasons = Counter()
        self.routes = Counter()
        # A network retransmission is not a new observation, even if its
        # embedded sequence ID was advanced. Keep active seed CRCs separately.
        self.recent = deque(maxlen=64)
        self.published_at = self.lost_at = None
        self.run = 0
        self.reset()

    def _retire(self):
        # Keep the same slot until the worker really returns. Cancelling
        # a Future alone does not stop an already running native search.
        if self.job is not None and not self.job.done() and self.pending.stop.request():
            self.stats["withdrawal_requested"] += 1

    def reset(self):
        self._retire()
        if self.published_at is not None:
            self.stats["reset_live"] += 1
        self.published_at = self.lost_at = None
        self.run = 0
        self.serial += 1
        self._drop_faces()
        self.live = self.stamp = self.thumbnail = None
        self.anchors = frozenset()
        self.rest_origin = None
        self.after_motion = False
        self.geometry = None
        self.votes = self.failures = 0
        self.launched = self.retry = 0.
        self.revisit = None
        self.retries = 0
        self.reason = ""

    def _drop_faces(self):
        self.joint_frame = None
        self.preview = self.preview_id = self.preview_uv = None
        self.preview_misses = 0
        self.preview_veto = None
        self.recheck_left = 0
        self.recheck_used = False

    def _isolate_preview(self, previous, span, now, frame):
        """For the same receiver only, quarantine previously confirmed facets.

        No restart on a partial proposal, a real clock interruption or a
        second such gap. All downstream states are withdrawn. A new cold
        search will also start as soon as eight complete frames exist.
        """
        veto = self.preview_veto
        if (self.live is not None or not self.preview or self.recheck_used
                or self.preview_uv is None or veto is None or not veto.ready
                or previous.number != veto.number or not 5 <= span <= 9
                or not 0. < now-veto.time <= .245
                or not -.002 <= now-frame["seconds"] <= .070
                or now-self.preview_id.submitted > 3.65):
            return False
        if self.pending is not None and self.pending.stop.request():
            self.stats["withdrawal_requested"] += 1
        self.continuity += 1
        self.votes = 0
        self.geometry = self.rest_origin = self.thumbnail = None
        self.retry = 0.
        self.preview_uv = None
        self.recheck_left = 4
        self.recheck_used = True
        self.stats["facets_quarantine"] += 1
        return True

    def _consider_faces(self, pending, now):
        if not self.open_faces or not pending.facets:
            return False
        if (len(pending.facets) != 1 or pending.continuity != self.continuity
                or now-pending.submitted > 1.5):
            self.stats["facets_expired"] += 1
            return False
        probe = pending.facets[0]
        if len(probe.eye_keys) != 8:
            self.stats["facets_unverified"] += 1
            return False
        # A worker can renew an observation, never bypass the confirmation
        # interval. No inherited votes, boxes or visible results on renewal.
        joint = renewal.JointFrame.arm(self, probe)
        self._drop_faces()
        self.joint_frame = joint
        self.preview, self.preview_id = probe, pending
        self.retries = 0
        self.revisit = None
        if self.kernels is not None:
            from .probe_backend import install
            install(probe.lock.engine, self.kernels, self.stats)
        # Two measured planes can leave one span unobservable, even with
        # thousands of valid taps. Never attach the full-rank metric step to
        # the open six-corner preview. Do not retry a rejected metric step.
        if self.pose_kernel is not None:
            from . import pose_kernel
            pose_kernel.install_open(probe, self.pose_kernel, self.stats)
        if self.change_kernel is not None:
            from . import change_kernel
            change_kernel.install(probe.lock, self.change_kernel, self.stats)
        self.stats["facets_nominated"] += 1
        self.retry = now+1.5
        return True

    def _faces(self, stamp, frame, data):
        job = self.preview_id
        joint, self.joint_frame = self.joint_frame, None
        start = time.perf_counter()
        try:
            guard = self.preview.guard
            outside = getattr(guard, "outside_changes", 0)
            face, uv = renewal.observed(self.preview, job, self.serial, self.rate,
                                        stamp, frame, data, start)
            self.stats["facets_outside_roi"] += getattr(guard, "outside_changes", 0)-outside
            old, self.preview_uv = self.preview_uv, uv
            self.preview_misses = 0
            if self.recheck_left:
                need(self.preview_veto.matches(frame,uv,data)
                     and (old is None or np.linalg.norm(uv-old,axis=2).max() <= 1.5),
                     "changed_after_gap")
                self.recheck_left -= 1
                if self.recheck_left:
                    self.stats["facets_quarantine_votes"] += 1
                    return dict(state="checking", reason="confirming_facets")
                self.stats["facets_revalidated"] += 1
            if old is None or np.max(np.linalg.norm(uv-old, axis=2)) > 1.5:
                if old is None and joint is not None:
                    self.stats["renewal_attempts"] += 1
                    try:
                        fresh = joint.current(self.serial, self.rate, stamp, frame, data, uv)
                    except measure.NUMERIC as exc:
                        self.routes["renewal_veto_"+str(exc)[:72]] += 1
                    else:
                        self.stats["renewal_frames"] += 1
                        self.stats["facet_frames"] += 1
                        return fresh
                self.stats["facets_pending"] += 1
                return dict(state="checking", reason="confirming_facets")
            from .face_veto import Veto
            self.preview_veto = Veto.record(frame, uv, data, self.preview_veto)
            # Validating OLD faces must never replenish a pending replacement's
            # two-attempt retry budget. Success of that replacement resets it.
            self.stats["facet_frames"] += 1
            return dict(state="facets", initial=job.stamp.number, facet=face)
        except measure.NUMERIC as exc:
            # No hold-last. Any veto clears all visible evidence. For one
            # rejected exposure only, preserve the immutable *search* window
            # to test two consecutive new exposures from scratch.
            self.preview_uv = None
            self.preview_misses += 1
            reason = str(exc)[:72]
            self.routes["facets_reject_"+reason] += 1
            if self.recheck_left or self.preview_misses >= 2 or reason not in (
                    "broad_motion", "motion_at_object", "missing_facet_witness",
                    "lost_second_surface"):
                self._drop_faces()
                self.retry = 0.
            return dict(state="waiting", reason=reason)
        finally:
            self.stages["facet_challenge"].append(1000.*(time.perf_counter()-start))

    def _advance(self, now):
        if not self.job:
            return
        if not self.job.done():
            if now-self.pending.submitted > 2.0:
                self._retire()
            return
        candidate, reason, ms = self.job.result()
        pending = self.pending
        self.job = self.pending = None
        stop = pending.stop
        if stop.observed is not None:
            # An unfinished pass is neither a slow full fit nor evidence
            # against the new object. Do not impose the empty-desk retry.
            self.stats["orphaned"] += 1
            self.stats["withdrawal_observed"] += 1
            self.stats["retired_at_"+stop.stage] += 1
            self.reasons["expired_worker" if pending.serial == self.serial else "old_segment"] += 1
            self.stages["stop_to_checkpoint"].append((stop.observed-stop.requested)*1000.)
            self.stages["discarded_search"].append(ms)
            return
        self.warmup.append(ms)
        self.stages["submit_to_worker_collection"].append((now-pending.submitted)*1000.)
        if "slot_copy_ms" in pending.trace:
            self.stats["slot_attempts"] += 1
        for name, value in pending.trace.items():
            if name.endswith("_ms"):
                self.stages[name[:-3]].append(value)
            elif name in ("source", "review", "method", "scope", "walls_error", "floor_error",
                          "compact_error", "facets_error", "motion_backend",
                          "evidence_backend", "witness_backend", "probe_layout", "paired_probes",
                          "support_policy", "texture_probes"):
                self.routes[name+"_"+str(value)[:72]] += 1
        if pending.serial != self.serial or now-pending.submitted > 2.0 or stop.requested is not None:
            self.stats["orphaned"] += 1
            self.reasons["expired_worker" if pending.serial == self.serial else "old_segment"] += 1
            return
        if self.open_faces and pending.continuity != self.continuity:
            # Lost data was not covered by the full ordered ring proof. A
            # completed but unclaimed proposal is as stale as a running one.
            self.stats["orphaned"] += 1
            self.stats["continuity_retired"] += 1
            self.retry = 0.
            self.revisit = None
            return
        if candidate is None:
            self.reason = reason
            self.stats["rejected_"+reason] += 1
            if self._consider_faces(pending, now):
                return
            if self.open_faces and (len(pending.facets)==1 or reason=="replayed_burst_eye"):
                # The worker did not establish an empty scene. A late facet
                # has already been discarded; never extend its lifetime.
                self.stats["retry_after_unusable_search"] += 1
                self.revisit = None
                self.retry = (pending.submitted+7./self.rate if reason=="replayed_burst_eye"
                              else 0.)
                return
            # After a geometrically inconclusive search, try up to two new
            # eight-exposure windows before the normal empty-scene cooldown.
            # A scheduler hint never changes a nomination or its evidence.
            if (self.open_faces and self.retries < 2
                    and pending.trace.get("motion", 0.) <= 1.
                    and pending.continuity == self.continuity
                    and (not self.preview or now-self.preview_id.submitted >= 2.4)
                    and renewal.retryable(pending.trace)):
                self.revisit = renewal.Revisit(pending.stamp, pending.crcs,
                                               pending.serial, pending.continuity)
            if self.preview:
                self.retry = now+.6
                return
            transient = reason in ("moved_surface", "broad_motion", "motion_at_object",
                                   "global_lighting_change", "discontinuity")
            if pending.trace.get("motion", 0.) > 1.:
                # In a mixed empty/occupied burst the exclusion mask can
                # remove the only subject. Wait for a clean 8-frame window
                # instead of applying the timeout for an unchanged empty desk.
                self.retry = pending.submitted+7./self.rate
                self.stats["mixed_window"] += 1
            else:
                self.retry = now+(.08 if transient else .6)
            return
        self._drop_faces()
        self.live, self.stamp, self.initial_ms = candidate, pending.stamp, ms
        if self.kernels is not None:
            # Only change the verified anchor owned by this session. Other
            # workstations and sealed optical experiments keep their backend.
            from .probe_backend import install
            install(self.live.lock.engine, self.kernels, self.stats)
        if self.pose_kernel is not None:
            from . import pose_kernel
            pose_kernel.install(self.live.lock, self.pose_kernel, self.stats)
        if self.change_kernel is not None:
            from . import change_kernel
            change_kernel.install(self.live.lock, self.change_kernel, self.stats)
        self.anchors = pending.crcs
        self.first_time = pending.start_time
        self.ready_time = now
        self.first_report = True
        self.votes = self.failures = 0
        self.geometry = None
        self.rest_origin = None
        self.after_motion = False
        self.reason = ""
        self.stats["seeds"] += 1

    def _launch(self, ring, stamp, now, image):
        if self.job or self.live or len(ring) != 8:
            return
        early = (now < self.retry and self.revisit is not None and
                 self.revisit.ready(stamp, ring, self.serial, self.continuity, self.rate))
        wake = now < self.retry and not early
        if wake:
            # A healthy preview tests movement on the full incoming pair.
            # A flicker away from the object cannot trigger an extra search.
            # Scheduled renewals and disjoint recovery are still mandatory.
            if self.preview and self.preview_uv is not None and not self.preview_misses:
                self.stats["preview_owns_motion_check"] += 1
                return
            if self.thumbnail is None or now-self.launched < .14:
                return
            diff = image[::5, ::5].astype("i2")-self.thumbnail
            # A scene change wakes discovery immediately. It never counts
            # as motion clearance; the worker still tests all 8 raw pairs.
            if np.count_nonzero(abs(diff-np.median(diff)) > 16) < max(12, diff.size//400):
                return
        try:
            # Keep immutable raw byte buffers, but do not share a mutable
            # certificate or a frame header with an asynchronous worker.
            ring = tuple(dict(f, certificate=dict(f["certificate"])) for f in ring)
            cadence.order(ring, self.geom)
            crcs = frozenset(f["crc32"] for f in ring)
            need(len(crcs) == len(ring), "repeated_exposure")
            retained = {r.crc: r for r in self.recent}
            for f in ring:
                if f["crc32"] in retained:
                    seen = retained[f["crc32"]]
                    need(seen.session == stamp.session, "cross_segment_window")
                    need((seen.number, seen.tick) == (f["frame_id"], f["certificate"]["tick"]),
                         "repeated_exposure")
            need(0. <= stamp_time(ring) <= .5, "late_burst")
            need(all(a["seconds"] <= b["seconds"] for a, b in zip(ring, ring[1:])),
                 "nonmonotonic_arrival")
        except measure.NUMERIC+(KeyError, TypeError, IndexError) as e:
            self.reason = str(e)[:72]
            self.stats["guard_"+self.reason] += 1
            return
        if early:
            self.stats["fresh_retries"] += 1
            self.retries += 1
        else:
            self.stats["scene_wake" if wake else ("refresh" if self.preview else "scheduled")] += 1
            self.retries = 0
        self.revisit = None
        self.thumbnail = image[::5, ::5].astype("i2")
        self.launched = now
        self.pending = Nomination(self.serial, stamp, ring[0]["seconds"], now, crcs, {},
                                  continuity=self.continuity)
        kwargs = (dict(facet_slot=self.pending.facets, retained=tuple(self.recent))
                  if self.open_faces else {})
        if self.paired_floor and self.open_faces and not self.compact:
            kwargs["paired_floor"] = True
            if self.auto_scope:
                kwargs["auto_scope"] = True
            if self.discovery is not None:
                kwargs["slot"] = self.discovery
            self.stats["scope_attempts" if self.auto_scope else "local_attempts"] += 1
        self.stages["accumulate"].append(1000.*stamp_time(ring))
        self.job = self.pool.submit(acquire.initialize, self.geom, ring, self.rays,
                                    trace=self.pending.trace, refinement=self.refinement,
                                    uprights=self.uprights and (self.auto_scope or not kwargs.get("paired_floor")),
                                    compact=self.compact,
                                    temporal_guard=self.temporal_guard, checkpoint=self.pending.stop,
                                    **kwargs)
        self.stats["attempts"] += 1

    def _received_between(self, ring, previous, key, span, now):
        """Account for host coalescing, never infer a missing exposure.

        An unconsumed exposure can only protect an in-flight SEARCH, not a
        measurement. Check its raw binding, timing, light and eye freshness
        against both endpoints. It supplies no evidence to the pose solver.
        """
        if not (self.open_faces and self.rate == 42 and self.pending is not None
                and self.pending.serial == self.serial
                and self.pending.continuity == self.continuity
                and 2 <= span <= 4 and len(ring) > span):
            return ()
        from .fast_track import _packed
        from zlib import crc32
        try:
            tail = tuple(ring)[-span-1:]
            first = tail[0]
            if (first["frame_id"], first["certificate"]["tick"], first["crc32"]) != (
                    previous.number, previous.tick, previous.crc):
                return ()
            seen = (*self.recent, key)
            checksums = {r.crc for r in seen}
            left, right = ({r.eyes[i] for r in seen} for i in range(2))
            receipts = []
            views = None
            alert = (first["certificate"]["global_alert"], first["certificate"]["sectors"])
            for i, frame in enumerate(tail):
                self.geom.identity(frame)
                c = frame["certificate"]
                if (not c["loc_ok"] or c["loc_error"] or not cadence.line_ok(c)
                        or not abs(c["skew_lines"]) <= 1.
                        or (c["global_alert"], c["sectors"]) != alert
                        or not -.002 <= now-frame["seconds"] <= .16
                        or (frame["cfg_epoch"], frame["calib_id"], frame["generation"]) != key.session[:3]
                        or frame["flags"] != first["flags"]
                        or _packed(frame) is None or frame["crc32"] != crc32(frame["raw"])):
                    return ()
                if i:
                    before = tail[i-1]
                    ticks = (c["tick"]-before["certificate"]["tick"]) & 0xffffffffffffffff
                    if (not before["seconds"] < frame["seconds"]
                            or (frame["frame_id"]-before["frame_id"]) & 0xffffffff != 1
                            or not cadence.interval(ticks, 1, 42)):
                        return ()
                # Fail closed on either motion or a lighting change. Even
                # when both views agree, two NEW pose checks are mandatory.
                current = tuple(frame[k][::6, ::6].astype("i2") for k in ("raw_left","raw_right"))
                if views is not None:
                    for a, b in zip(views, current):
                        d = a-b
                        if abs(d.mean()) > 4. or np.count_nonzero(abs(d) > 24) > d.size//200:
                            return ()
                views = current
                if i in (0, span):
                    continue
                value = frame["crc32"]
                light = measure.describe(frame)
                if not cadence.binocular(light) or light["glare"] or value in checksums:
                    return ()
                eyes = acquire.eye_keys(frame)
                if eyes[0] in left or eyes[1] in right:
                    return ()
                checksums.add(value)
                left.add(eyes[0])
                right.add(eyes[1])
                receipts.append(Receipt(key.session, frame["frame_id"], c["tick"], value, eyes))
            return receipts
        except measure.NUMERIC+(KeyError, TypeError, AttributeError, IndexError):
            return ()

    def _check(self, frame, meta, data, now, ring=()):
        tracking.allowed(meta)
        self.geom.identity(frame)
        cert = frame["certificate"]
        cadence.certify(cert, self.rate)
        need(measure.identity(frame) == meta["frame"], "frame_mismatch")
        need(cert["loc_ok"] and not cert["loc_error"], "unverified_locator")
        need(abs(cert["skew_lines"]) <= 1. and meta["dt"] == cert["skew_lines"], "unsynchronized")
        inspection = None
        if self.kernels is not None and (self.live or self.job or self.preview):
            inspection = self.kernels.scan(frame, data)
            self.stats["fast_inputs" if inspection is not None else "portable_inputs"] += 1
        dark, dim, _, luma_l, luma_r = (inspection.signal if inspection is not None else
                                        measure.check_signal(frame["raw_left"], frame["raw_right"], False))
        need(not (dark or dim or cadence.weak_eye(luma_l, luma_r)), "poor_signal")
        need(-.002 <= now-frame["seconds"] <= .25, "late_exposure")
        key = Receipt(tracking.lineage(meta), frame["frame_id"],
                      cert["tick"], frame["crc32"],
                      inspection.eyes if inspection is not None else acquire.eye_keys(frame))
        need(not any(t.crc == key.crc for t in self.recent), "repeated_exposure")
        need(not any(t.eyes[0] == key.eyes[0] or t.eyes[1] == key.eyes[1]
                     for t in self.recent), "repeated_eye")
        # The stream normally passes contiguous copies, not packet views.
        # Ensure both eyes and the Q6/confidence pair really correspond to the
        # certified frame. CRC32 over an unrelated packet cannot establish this.
        if inspection is not None:
            need(inspection.attached, "detached_measurement")
        elif self.live or self.job or self.preview:
            need(len(data) == len(measure.PLANES) and
                 all(isinstance(a, np.ndarray) and a.dtype == frame[k].dtype and
                     not a.flags.writeable and np.array_equal(a, frame[k])
                     for a, k in zip(data, measure.PLANES)), "detached_measurement")
        if self.recent:
            previous = self.recent[-1]
            span = (key.number-previous.number) & 0xffffffff
            elapsed = (key.tick-previous.tick) & 0xffffffffffffffff
            if key.session == previous.session:
                need(cadence.interval(elapsed, span, self.rate), "nonmonotonic_exposure")
            if key.session != previous.session or (span != 1 and self.recheck_left):
                self.reset()
                self.stats["new_segment"] += 1
            elif span > 4:
                if not self._isolate_preview(previous, span, now, frame):
                    self.reset()
                    self.stats["new_segment"] += 1
                else:
                    self.stats["gaps"] += 1
            elif span != 1:
                self.stats["gaps"] += 1
                received = self._received_between(ring, previous, key, span, now)
                if received:
                    # Save only anti-replay identities of verified intervening
                    # frames. Do not advance votes, publish or run a solver.
                    self.recent.extend(received)
                    self.stats["facets_verified_skips"] += len(received)
                else:
                    self.continuity += 1
                    if self.open_faces and self.pending is not None:
                        self._retire()
                        self.retry = 0.
                        self.revisit = None
                if self.preview:
                    # At most three missing IDs, identical generation and
                    # valid hardware cadence. Keep only the immutable search
                    # template. Votes restart even when no datagram was lost.
                    self.preview_uv = None
                    self.stats["facets_recheck_gap"] += 1
                self.votes = 0
                self.geometry = None
                self.rest_origin = None
        return key

    def update(self, ring, meta, data):
        now = time.perf_counter()
        self.stats["iterations"] += 1
        previously_live = self.published_at
        result = self._process(ring, meta, data, now)
        end = time.perf_counter()
        state = result["state"]
        self.states[state] += 1
        self.stages["decision"].append(1000.*(end-now))
        if state == "live":
            self.run += 1
            self.stats["longest_run"] = max(self.stats["longest_run"], self.run)
            self.stages["receive_to_live"].append(1000.*(end-ring[-1]["seconds"]))
            if self.lost_at is not None:
                self.stats["reacquired"] += 1
                self.stages["withdraw_to_live"].append(1000.*(end-self.lost_at))
                self.lost_at = None
            self.published_at = end
        else:
            if result.get("reason"):
                self.reasons[result["reason"]] += 1
            if previously_live is not None:
                self.stats["withdrawn"] += 1
                self.lost_at = end
                self.stages["withdraw_decision"].append(1000.*(end-now))
                self.stages["last_live_to_withdraw"].append(1000.*(end-previously_live))
            self.run = 0
            self.published_at = None
        return result

    def _process(self, ring, meta, data, now):
        try:
            need(bool(ring), "no_exposure")
            stamp = self._check(ring[-1], meta, data, now, ring)
        except measure.NUMERIC+(KeyError, TypeError, AttributeError, IndexError) as e:
            self.reset()
            if self.open_faces:
                self.hold_search, self.clean_head = True, None
            self.stats["guard_"+str(e)[:72]] += 1
            return dict(state="unavailable", reason=str(e)[:72])
        self.recent.append(stamp)
        self.stats["accepted_exposures"] += 1
        self._advance(time.perf_counter())
        if self.hold_search:
            # A fault in a header cannot nominate the next frame number or
            # timestamp. Start at the first valid observation after the fault.
            if self.clean_head is None or self.clean_head.session != stamp.session:
                self.clean_head = stamp
            span = (stamp.number-self.clean_head.number) & 0xffffffff
            if 7 <= span < 0x80000000:
                self.hold_search, self.clean_head = False, None
            else:
                self.stats["guard_drain"] += 1
        if not self.hold_search:
            self._launch(ring, stamp, now, ring[-1]["left"])
        if not self.live:
            if self.preview:
                return self._faces(stamp, ring[-1], data)
            return dict(state="discovering" if self.job else "waiting", reason=self.reason)
        start = time.perf_counter()
        self.stats["challenged"] += 1
        try:
            count = (stamp.number-self.stamp.number) & 0xffffffff
            ticks = (stamp.tick-self.stamp.tick) & 0xffffffffffffffff
            need(stamp.session == self.stamp.session and stamp.crc not in self.anchors and
                 cadence.interval(ticks, count, self.rate), "not_a_new_frame")
            need(not any(a == stamp.eyes[0] or b == stamp.eyes[1]
                         for a, b in self.live.eye_keys), "not_a_new_frame")
            box = self.live.challenge(data, ring[-1])
            need(box.get("fresh") and time.perf_counter()-ring[-1]["seconds"] <= .25,
                 "stale_result")
        except measure.NUMERIC as exc:
            self.stats["lost"] += 1
            self.reason = str(exc)[:72]
            self.stats["challenge_failed_"+self.reason] += 1
            self.votes = 0
            self.geometry = None
            self.rest_origin = None
            self.failures += 1
            if self.reason == "motion_near_object":
                self.after_motion = True
            if self.failures >= 3 or self.reason in ("different_surface", "changed_surface",
                    "motion_at_object", "broad_motion", "not_a_new_frame"):
                self.live = self.thumbnail = None
                self.retry = now+.10
            return dict(state="lost", reason=self.reason)
        finally:
            self.stages["challenge"].append(1000.*(time.perf_counter()-start))
        self.failures = 0
        self.stats["effective_measurements"] += 1
        uv = np.asarray((box["left"], box["right"]))
        center = uv.mean(axis=1)
        drift = 0.
        if self.geometry is not None:
            prev, size, previous_center = self.geometry
            # The two-eye centroid is considerably less noisy than a single
            # reconstructed corner. Check both fast changes and cumulative
            # creep from the start of the current stationary interval.
            drift = float(np.max(np.linalg.norm(center-previous_center, axis=1)))
            creep = float(np.max(np.linalg.norm(center-self.rest_origin, axis=1)))
            if (np.max(np.linalg.norm(uv-prev, axis=2)) > 1.5 or
                    drift > .125 or creep > (.125 if self.after_motion else .25) or
                    np.max(abs(np.log(np.asarray(box["dims"])/size))) > np.log(1.03)):
                self.votes = 0
                self.rest_origin = None
                self.after_motion = True
                self.stats["settling"] += 1
        if self.rest_origin is None:
            self.rest_origin = center
        self.geometry = (uv, np.asarray(box["dims"]), center)
        self.votes += 1
        self.reason = ""
        self.elapsed.append(1000.*(time.perf_counter()-now))
        if self.votes < (3 if self.after_motion else 2):
            return dict(state="checking", reason="confirming" if self.first_report else "settling")
        self.after_motion = False
        box["evidence"]["centroid_delta_px"] = drift
        if self.first_report:
            self.first_report = False
            self.delay.append(1000.*(time.perf_counter()-self.first_time))
            self.stages["confirmation"].append(1000.*(time.perf_counter()-self.ready_time))
        if any(box["evidence"]["registration_px"]):
            self.stats["registered"] += 1
        self.stats["published"] += 1
        self.shapes.append([*box["dims"], box["rig_range_mm"]])
        return dict(state="live", frame=stamp.number, crc=stamp.crc, initial=self.stamp.number,
                    box=box, seed_ms=self.initial_ms, live_ms=self.elapsed[-1], support=self.votes)

    def report(self):
        return dict(counts=dict(self.stats), update_ms=quantiles(tuple(self.elapsed)),
                    initialize_ms=quantiles(tuple(self.warmup)), sides_range=quantiles(tuple(self.shapes)),
                    acquisition_window_to_publish_ms=quantiles(tuple(self.delay)), algorithm="registered_v19",
                    capture_class=self.rate, refinement=self.refinement, uprights=self.uprights,
                    compact=self.compact, temporal_guard=self.temporal_guard, open_faces=self.open_faces,
                    paired_floor=self.paired_floor, auto_scope=self.auto_scope,
                    states=dict(self.states), reasons=dict(self.reasons), routes=dict(self.routes),
                    stages_ms={k: quantiles(tuple(v)) for k, v in self.stages.copy().items()})

    def close(self):
        self.reset()
        self.pool.shutdown(wait=True, cancel_futures=True)
        self.job = self.pending = None


def stamp_time(ring):
    return ring[-1]["seconds"]-ring[0]["seconds"]
