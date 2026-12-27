"""Bounded one-shot OHX1 receiver. No sockets, triggering, solver or metric grant."""
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import math
from time import perf_counter
from zlib import crc32

import numpy as np

from .. import wire as w
from ..calibration import field, installation, review
from ..link import HD_PERIOD, Join
from .codec import BODY, EXTRA, K, N, PREFIX, STRIPES, TOTAL, Maps, repair, restore


def need(ok, message):
    if not ok:
        raise ValueError(message)


def _joined(profile, period, inputs, jobs):
    # Queued *after* the eight restore jobs on the single worker. Repacking
    # 7.37 Mpx must not stall rendering or the LIVE packet drain at seal.
    join = Join(profile, period)
    for live in inputs:
        join.accept(live)
    times, result = [], None
    start = perf_counter()
    for job in jobs:
        frame, elapsed = job.result()
        times.append(elapsed)
        result = join.accept(frame)
    need(result is not None and len(result)==8, "join")
    return result, join, times, (perf_counter()-start)*1000.


class _Slot:
    def __init__(self, stamp, now):
        self.stamp = stamp
        self.start = self.end = now
        self.data = bytearray(TOTAL*BODY)
        self.seen = bytearray(TOTAL)
        self.good = bytearray(STRIPES)
        self.left = STRIPES
        self.tail = self.job = None

    def add(self, i, body, tail, now):
        if tail is not None:
            need(self.tail is None or self.tail == tail, "conflicting_terminal")
            self.tail = tail
        offset = i*BODY
        if self.seen[i] or self.job is not None:
            # A recovered data word or a late parity block may still arrive.
            need(self.data[offset:offset+BODY] == body, "conflicting_data")
            return False
        self.seen[i] = 1
        self.data[offset:offset+BODY] = body
        self.good[i//N] += 1
        if self.good[i//N] == K:
            self.left -= 1
        self.end = now
        return True


class History:
    """Own this object from one ingress loop. Observe *every* verified LIVE.

    begin() consumes an already accepted history reply, seal() a subsequent
    status reply after all packets have drained. poll() is nonblocking and
    can return exactly one tuple of eight verified STILL frames. Never use a
    failed object again. The next attempt needs a new arm and burst number.
    """
    def __init__(self, profile, *, receipt, installed, build_id, review_sha, period=HD_PERIOD):
        installation.bind_verified(profile, receipt, installed, expected_build_id=build_id,
                                   review_sha256=review_sha)
        self._init(profile, receipt.grid, sha256(receipt.grid).hexdigest(), period, False)

    @classmethod
    def synthetic(cls, profile, grid, grid_sha):
        """Simulation only. Diagnostic IDs and documentation network only."""
        need(type(profile) is w.Profile and profile.calib_id in review.DIAGNOSTIC_IDS
             and profile.peer == ("192.0.2.1", 52010), "synthetic_profile")
        obj = cls.__new__(cls)
        obj._init(profile, grid, grid_sha, HD_PERIOD, True)
        return obj

    def _init(self, profile, grid, grid_sha, period, simulated):
        self.maps = Maps(grid, grid_sha)
        self.profile = profile
        self.simulated = simulated
        self.period = Join(profile, period).period
        self.join = self.final = None
        self.stats = Counter()
        self.times_ms = []
        self.reason = None
        self.pool = None
        self.phase = "new"
        self.queue = deque(maxlen=16)
        self.bound = {}
        self.pending = [None]*8
        self.first = None
        self.latest = None

    def _release(self):
        self.queue.clear()
        self.bound.clear()
        self.pending.clear()
        self.final = None
        self.latest = None
        if self.pool is not None:
            self.pool.shutdown(wait=False, cancel_futures=True)

    def cut(self, why="transport_interrupted"):
        """Mandatory on hardware fault, link break, reconfiguration or shutdown."""
        if self.phase not in ("completed", "rejected"):
            self.reason = str(why)
            self.phase = "rejected"
            self._release()

    def close(self):
        self.cut("closed")
        if self.pool is not None:
            self.pool.shutdown(wait=True, cancel_futures=True)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def _status(self, packet, finished):
        profile = self.profile
        need(type(packet) is bytes, "control_bytes")
        report = field.codec().reply(packet)
        need(report["accepted"] and report["profile"] == "metric" and
             (report["session_id"], report["cfg_epoch"], report["calib_id"], report["swap"],
              (report["source_ip"], report["port"])) ==
             (profile.session_id, profile.cfg_epoch, profile.calib_id, profile.swap, profile.peer)
             and report["link"] and report["sensor"] and report["grid_ready"] and report["live"]
             and report["busy"] != finished and report["done"] == finished and
             report["op"] == ("status" if finished else "history") and not any(
                 report[k] for k in ("ddr_errors", "history_fault", "fault")), "control")
        if finished:
            need(report["captured"] == report["replayed"] == 8 and
                 report["completed_batches"] == self.burst, "generation_or_partial")
        else:
            self.burst = report["completed_batches"] + 1
            need(self.burst <= w.MASK32, "session_rollover")

    def _live(self, frame):
        need(type(frame) is w.Frame and not frame.full and frame.profile == self.profile and
             frame.commit_ticks > 0 and math.isfinite(frame.complete_s) and
             frame.complete_s >= frame.first_s and
             min(frame.line_l, frame.line_r) >= max(16, abs(frame.dt)) and
             abs(frame.line_l-frame.line_r) <= 4 and
             all(type(a) is np.ndarray and a.shape == (w.HEIGHT, w.WIDTH) and
                 a.dtype == t and not a.flags.writeable for a,t in
                 ((frame.q,"<u2"),(frame.conf,"u1"),(frame.trusted,"?"),(frame.preview,"u1"))),
             "verified_live_required")
        if self.latest is not None:
            need(frame.follows(self.latest, period=self.period), "live_gap")
        self.latest = frame

    def begin(self, fence, history_reply, now):
        try:
            need(self.phase == "new", "duplicate_arm")
            self._status(history_reply, False)
            self._live(fence)
            need(math.isfinite(now) and 0 <= now-fence.complete_s <= .12, "arm_clock")
            self.started = self.now = now
            self.phase = "receiving"
            self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="OHX1")
            return True
        except ValueError as e:
            self.cut(e)
            return False

    def _clock(self, now):
        need(math.isfinite(now) and self.now <= now, "host_clock")
        need(now-self.latest.complete_s <= .12 and now-self.started < 4., "expired")
        self.now = now

    def observe(self, frame):
        if self.phase not in ("receiving","sealed"):
            return False
        try:
            need(type(frame) is w.Frame, "not_live")
            self._clock(frame.complete_s)
            self._live(frame)
            if self.first is None:
                self.queue.append(frame)
            else:
                self._attach(frame)
            return True
        except ValueError as e:
            self.cut(e)
            return False

    def _attach(self, live):
        n = (live.seq-self.first) & w.MASK32
        if n < 8:
            self.bound[n] = live
            self._schedule(n)

    def _schedule(self, n):
        slot, src = self.pending[n], self.bound.get(n)
        if slot is None or src is None or slot.job is not None:
            return
        need(slot.stamp == (src.seq,src.tick,src.dt,src.line_l,src.line_r), "exposure")
        if slot.tail is not None:
            need(slot.tail[1:] == (src.invalid,src.excluded,src.commit_ticks,src.crc), "live_tail")
        if slot.left:
            return
        need(slot.tail is not None and slot.end >= src.complete_s, "unsealed_slot")
        self.stats["recovered"] += repair(slot.data, slot.seen)
        slot.job = self.pool.submit(restore, self.maps, slot.data, src, slot.start,
                                    slot.end, slot.tail[0])

    def push(self, packet, peer, now):
        if self.phase != "receiving":
            return False
        try:
            self._clock(now)
            if peer != self.profile.peer:
                self.stats["foreign"] += 1
                return False
            need(type(packet) is bytes, "immutable_packet_required")
            view = memoryview(packet)
            if len(packet) != w.LENGTH or crc32(view[:-4]) != w.CRC.unpack_from(view,w.LENGTH-4)[0]:
                self.stats["erasure"] += 1
                return False
            (name, seq, i, count, width, height, calib, epoch, tick, session, dt, ll, lr,
             flags, frac, bits, version, check, invalid, excluded, age) = w.HEAD.unpack_from(view)
            grid, burst, first, n, total, reserved, compact = EXTRA.unpack_from(view,w.HEAD.size)
            p = self.profile
            end = i >= TOTAL-2
            expected = 2 | (int(p.swap)<<2) | (8 if i%N == K else 0) | int(end)
            need((name,count,width,height,calib,epoch,session,flags,frac,bits,version,
                  grid,total,reserved) == (b"OHX1",TOTAL,w.WIDTH,w.HEIGHT,p.calib_id,p.cfg_epoch,
                  p.session_id,expected,6,21,1,self.maps.grid_crc,8,0) and i < TOTAL and
                 n < 8 and seq == (first+n)&w.MASK32, "header")
            if burst != self.burst:
                self.stats["other_generation"] += 1
                return False
            if self.first is None:
                self.first = first
                for source in self.queue:
                    self._attach(source)
                self.queue.clear()
                need(0 in self.bound, "missing_first_live")
            need(first == self.first, "cross_burst")
            tail = check, invalid, excluded, age, compact
            need((end and age and invalid <= excluded <= w.COUNT) or
                 (not end and not any(tail)), "certificate")
            stamp = seq,tick,dt,ll,lr
            if self.pending[n] is None:
                self.pending[n] = _Slot(stamp, now)
            slot = self.pending[n]
            need(slot.stamp == stamp, "stamp")
            if not slot.add(i,view[PREFIX:-4],tail if end else None,now):
                self.stats["redundant"] += 1
            self._schedule(n)
            return True
        except ValueError as e:
            self.cut(e)
            return False

    def seal(self, status_reply, now):
        if self.phase != "receiving":
            return False
        try:
            self._clock(now)
            self._status(status_reply, True)
            need(len(self.bound) == 8 and all(t and t.job for t in self.pending), "incomplete")
            self.final = self.pool.submit(_joined, self.profile, self.period,
                tuple(self.bound[i] for i in range(8)), tuple(t.job for t in self.pending))
            self.phase = "sealed"
            return True
        except ValueError as e:
            self.cut(e)
            return False

    def poll(self, now):
        """Return eight original-layout frames once, only after a good status."""
        if self.phase not in ("receiving","sealed"):
            return
        try:
            self._clock(now)
            for t in self.pending:
                if t is not None and t.job and t.job.done() and t.job.exception():
                    raise t.job.exception()
            if self.phase == "sealed" and self.final.done():
                result, self.join, self.times_ms, self.join_ms = self.final.result()
                self.phase = "completed"
                self._release()
                return result
        except Exception as e:
            self.cut(e)
