"""Simultaneous HD LIVE + delayed 8-exposure metrology, opt in only.

At 27 MHz the 720p transport test uses 648000 ticks per exposure. Snapshot
packets may be replayed from memory over many *later* LIVE frames. Arrival
time never substitutes for exposure time. No local or remote image store.
"""
from collections import Counter, OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import math
from time import perf_counter

import numpy as np

from . import wire as w, wire_native as fast
from .hd_probe import camera, prepare_q6

HD_PERIOD = (600000, 710526)  # optional 38..45 fps camera profile at 27 MHz


class Duplex:
    """Each packet goes to exactly one verifier. Its flags remain CRC-protected."""
    def __init__(self, binding):
        if type(binding) is not w.Profile:
            raise ValueError("calibrated_profile_required")
        self.live = fast.Decoder(binding, timeout=.10)
        self.still = fast.Decoder(binding, timeout=1.)

    def batch(self, buf, n):
        if type(buf) is not fast.Buffer or type(n) is not int or not 0 <= n <= fast.BATCH:
            raise ValueError("io_buffer")
        if not n:
            return []
        flags = np.ndarray((n,), "u1", buffer=buf, offset=fast.ABI.size+44,
                           strides=(fast.STRIDE,)) & 2
        start, out = 0, []
        for stop in (*np.flatnonzero(flags[1:] != flags[:-1])+1, n):
            dec = self.still if flags[start] else self.live
            out.extend(dec.batch(buf, int(stop), start))
            start = int(stop)
        return out

    def expire(self, now):
        self.live.expire(now)
        self.still.expire(now)


def identity(frame):
    return (frame.seq, frame.tick, frame.dt, frame.line_l, frame.line_r, frame.invalid, frame.excluded)


class Join:
    """Validate raw exposures against the earlier LIVE images before fitting.

    Bounded numeric history, no live image retention. A carrier must replay
    all eight *consecutive* frames, unchanged and from a single clock segment.
    A lost/changed frame cancels partial input. Never select eight successes
    out of a longer interval that contained failures.
    """
    def __init__(self, binding, period=HD_PERIOD):
        if type(binding) is not w.Profile or not 0 < period[0] <= period[1]:
            raise ValueError("binding")
        self.binding = binding
        self.period = tuple(period)
        self.records = OrderedDict()
        self.pending = []
        self.counts = Counter()
        self.tail = None
        self.segment = 0

    def cut(self, why):
        self.segment += 1
        self.records.clear()
        self.pending.clear()
        self.tail = None
        self.counts[why] += 1

    def accept(self, frame):
        if not isinstance(frame, w.Frame) or frame.profile != self.binding:
            self.cut("profile")
            return
        if not frame.full:
            if self.tail is not None:
                seq, tick, seg = self.tail
                dt = w.forward(tick, frame.tick, w.MASK64)
                if (w.forward(seq, frame.seq) != 1 or frame.segment != seg
                        or not self.period[0] <= dt <= self.period[1]):
                    self.cut("live_gap")
            self.tail = frame.seq, frame.tick, frame.segment
            self.records[frame.seq] = identity(frame), frame.crc, frame.complete_s
            if len(self.records) > 384:
                self.records.popitem(last=False)
            self.counts["live"] += 1
            return
        ref = self.records.pop(frame.seq, None)
        if (not ref or ref[0] != identity(frame) or not 0 <= frame.complete_s - ref[2] < 10.
                or ref[1] != fast.compact_crc(frame)):
            self.pending.clear()
            self.counts["orphan_or_mismatch"] += 1
            return
        if self.pending and not frame.follows(self.pending[-1], period=self.period):
            self.counts["still_gap"] += 1
            self.pending.clear()
        self.pending.append(frame)
        self.counts["matched"] += 1
        if len(self.pending) == 8:
            result = tuple(self.pending)
            self.pending.clear()
            self.counts["complete"] += 1
            return result


@dataclass(frozen=True, eq=False)
class Measurement:
    first: int
    last: int
    segment: int
    box: object
    audit: dict
    processing_ms: float
    probe: object
    end_tick: int
    options: tuple = ()


def reconstruct(burst, cam, seg, solver="original"):
    """Run in one worker, independent of the packet drain."""
    if solver=="contour":
        from .cascade import reconstruct as fit
    elif solver=="joint":
        from .joint_turns import candidates as fit
    elif solver=="surface":
        from .joint_turns import surface_candidates as fit
    elif solver=="panel":
        from .resection.branch import candidates as fit
    elif solver=="original":
        from .hd import reconstruct as fit
    else:
        raise ValueError("unknown_solver")
    t = perf_counter()
    answer = fit(tuple(x.pixels for x in burst), cam)
    model, audit = answer[:2]
    options = answer[2] if solver in ("joint","surface","panel") else ()
    if options:
        proof = next(o.probe for o in options if o.box is model)
    else:
        proof = None if model is None else prepare_q6(cam,model)
    return Measurement(burst[0].seq, burst[-1].seq, seg, model, audit,
                       (perf_counter()-t)*1000., proof, burst[-1].tick, options)


class Station:
    """Bounded asynchronous model builder. Results are dated observations.

    The current frame can only *corroborate* a previous static model. No
    held model, older XYZ or previous warning is a fresh measurement.
    """
    def __init__(self, profile, cam, *, calibrated_id, period=HD_PERIOD, solver="original"):
        if solver not in ("original","contour","joint","surface","panel"):
            raise ValueError("unknown_solver")
        self.solver = solver
        if type(calibrated_id) is not int or profile.calib_id != calibrated_id:
            raise ValueError("calibration_binding")
        self.cam = camera(cam, require_hd=True)
        self.collect = Join(profile, period)
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="HD-fit")
        self.task = self.result = self.last_live_s = None
        self.counts = Counter()
        self.closed = False
        self.guide = self.turn_state = None

    def begin_turns(self, live, *, confirmed=False, now=None):
        """Arm only on the most recent exposure; no history from before arming."""
        if self.solver in ("joint","surface","panel"):
            from .joint_turns import JointTurns as Turns
        else:
            from .turns import Turns
        if now is None:
            now = perf_counter()
        if (self.closed or self.guide is not None or not isinstance(live,w.Frame)
                or live.full or self.last_live_s is None or live.complete_s!=self.last_live_s
                or not -.002<=now-self.last_live_s<=.12
                or self.collect.tail!=(live.seq,live.tick,live.segment)):
            raise ValueError("fresh_live_required")
        self.guide = Turns(self.collect.binding,self.cam,confirmed=confirmed,current=live,
                           segment=self.collect.segment,period=self.collect.period)
        self.turn_state = dict(total=0,phase="armed",accuracy_verified=False)

    def cancel_turns(self, reason="cancelled"):
        self.guide = None
        self.turn_state = dict(phase="closed",reason=reason,total=0,accuracy_verified=False)

    def _guide(self, frame, supported):
        if self.guide is None:
            return
        try:
            receipt=self.guide.observe(frame,self.collect.segment,self.result,supported)
            if receipt:
                self.turn_state = dict(receipt,phase="complete" if receipt["total"]==3 else "turn")
                self.counts["turns"] += 1
                if receipt["total"]==3:
                    self.guide=None
        except ValueError as exc:
            why=str(exc)[:96]
            self.counts["turn_rejection"] += 1
            if why in ("repeat_bearing","exposure_reuse"):
                self.turn_state=dict(self.turn_state,phase="retry",reason=why)
            else:
                self.cancel_turns(why)

    def _poll(self):
        if self.task is not None and self.task.done():
            f, self.task = self.task, None
            result = f.result()
            if result.segment == self.collect.segment:
                self.result = result
                self.counts["modeled" if result.box is not None else "rejected"] += 1
            else:
                self.counts["expired_fit"] += 1

    def expire(self, now):
        if self.last_live_s is not None and (not math.isfinite(now)
                or not -.002 <= now - self.last_live_s <= .12):
            self.collect.cut("stalled")
            self.cancel_turns("stalled")
            self.result = self.last_live_s = None
        self._poll()

    def accept(self, frame):
        if self.closed:
            raise RuntimeError("closed")
        self.expire(frame.complete_s)
        before = self.collect.segment
        burst = self.collect.accept(frame)
        if before != self.collect.segment:
            self.cancel_turns('live_gap')
            self.result = None
        if not isinstance(frame, w.Frame) or frame.profile != self.collect.binding:
            return
        if burst:
            if self.task is not None:
                self.counts["busy"] += 1
            else:
                self.result = None
                self.task = self.pool.submit(reconstruct, burst, self.cam,
                                             self.collect.segment, self.solver)
                self.counts["started"] += 1
        if frame.full:
            return
        self.last_live_s = frame.complete_s
        self.counts["published"] += 1
        proof, source = None, None
        if self.result is not None and self.result.probe is not None:
            source = self.result.last
            proof = self.result.probe(frame.q, frame.trusted)
            self.counts["compatible" if proof["ok"] else "disagrees"] += 1
            if not proof["ok"]:
                self.result = None
        supported = bool(proof and proof["ok"])
        self._guide(frame,supported)
        return dict(frame=frame.seq, tick=frame.tick, compatible=supported,
                    measurement_end=source, current_q6=proof, new_measurement=False,
                    accuracy_verified=False)

    def close(self):
        if not self.closed:
            self.closed = True
            self.cancel_turns('closed')
            self.pool.shutdown(wait=True, cancel_futures=True)
            if self.task is not None and not self.task.cancelled():
                self._poll()
            self.collect.pending.clear()
            self.task = self.result = self.last_live_s = None
