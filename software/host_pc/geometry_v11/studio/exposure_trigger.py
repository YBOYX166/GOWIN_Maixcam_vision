"""Single-flight, post-click sampling for the live workstation only.

A trigger may wait through receiver gaps. No burst ever spans a gap. Acquisition
can retry motion, never a reconstruction, and does not touch the archive.
"""
import secrets
import threading
import time
from . import inspection as base, cadence
from .gauge import clock_matches
from ..panels import need


def stamp(frame,geom=None):
    return dict(cadence.stamp(frame,geom),arrival=frame["seconds"])


def same_clock(anchor, tail):
    need(all(anchor[k]==tail[k] for k in ("epoch","cal","generation")),"different_profile")
    need(clock_matches(anchor,tail),"discontinuity")


def counted_read(rx, now):
    """Bind decoder counters and host delivery losses to a single generation.

    The isolated reader changes gen under its own lock for every relay skip
    and late delivery. Recheck gen at that lock, without nesting read()'s
    non-reentrant lock. No changes to the signed receiver or pipe format.
    """
    for _ in range(3):
        current, ring, rate, counts = rx.read(now)
        if not hasattr(rx, "slow"):
            return current, ring, rate, counts
        with rx.lock:
            if rx.gen != current:
                continue
            snapshot = dict(counts, delivery_late=rx.slow)
            if rx.epoch is not None:
                snapshot["relay_omitted"] = rx.epoch[1]
            else:
                # There is no trusted delivery boundary while a late frame
                # is purging the parent ring. A new request may start clean.
                need(rx.slow == 0 and not ring, "different_profile")
            return current, ring, rate, snapshot
    raise ValueError("different_profile")


def loss_only(before, after, prior, tail, first, n):
    """Validate a registered OSR3 accounting boundary, never bridge two exposures.

    'missing' counts absent IDs, 'incomplete' counts discarded partial
    exposures. A run of missing IDs advances the decoder once, as does a
    long hardware interval over 90 ms. Rebind, stale, CRC and certificate
    failures must never be classified as ordinary packet loss.
    """
    fields = ("complete", "incomplete", "missing", "capture_gap")
    diff = {k: after.get(k, 0) - before.get(k, 0) for k in before.keys() | after.keys()}
    need(all(v >= 0 and (not v or k in fields) for k, v in diff.items()), "different_profile")
    done, partial, missed, pauses = (diff.get(k, 0) for k in fields)
    need(done >= n and partial + missed > 0 and 3 * pauses <= partial + missed
         and pauses <= done, "different_profile")
    if prior is None:
        # Clicked during a reset. Nothing from the previous burst can be
        # reused. Counter evidence still has to exclude a fault or rebind.
        return
    delta = (tail["id"] - prior["id"]) & 0xffffffff
    ahead = (first["id"] - prior["id"]) & 0xffffffff
    jumps = tail["generation"] - prior["generation"] - partial - pauses
    need(0 <= prior["generation"] < first["generation"] == tail["generation"]
         and 2 <= ahead <= delta < 1 << 31 and delta == done + partial + missed
         and int(missed > 0) <= jumps <= missed, "different_profile")
    need(first["arrival"] > prior["arrival"] and first["crc"] != prior["crc"]
         and clock_matches(prior, first) and clock_matches(prior, tail), "discontinuity")


class Trigger(base.Inspection):
    # Enabled only by the selected MIX42 or Bank42 OSR3 live launcher.
    recover_loss = False
    modes = (*base.Inspection.modes, "target")

    def supports_target(self):
        auto = getattr(self.stream, "auto", None)
        return bool(self.recover_loss and getattr(self.stream, "_registered", False)
                    and cadence.speed(self.stream.geom) == 42
                    and getattr(auto, "open_faces", False)
                    and getattr(auto, "temporal_guard", False)
                    and getattr(auto, "refinement", None) == "refine"
                    and getattr(auto, "rays", None) is not None)

    def __init__(self, stream, *, timeout=7.5):
        super().__init__(stream)
        need(0.<timeout<=8.,"invalid_timeout")
        self.timeout=timeout
        self.abort=threading.Event()

    def close(self):
        self.abort.set()
        super().close()

    def _evaluate(self,mode,gen,frames,request):
        if cadence.speed(self.stream.geom)==30:
            return super()._evaluate(mode,gen,frames,request)
        from .high_exposure import evaluate
        return evaluate(self,mode,gen,frames,request)

    def available(self):
        need(not self.abort.is_set() and not self.stream.rx.closed and
             not self.stream.fault and not getattr(self.stream.rx,"failure",None),"camera_offline")

    def start(self, mode, token=None):
        if mode=="clear":
            return super().start(mode,token)
        with self.guard:
            need(not self.closed and mode in self.modes,"invalid_command")
            need(self.state["phase"]!="running","busy")
            if mode=="adjacent":
                first=self.first.active()
                need(first and isinstance(token,str) and token.isascii() and
                     secrets.compare_digest(token,first["token"]),"expired_front")
            self.available()
            click=time.perf_counter()
            rx = self.stream.rx
            renew = (self.recover_loss and mode in ("measure", "target") and self.series is None
                     and not self.reference.active() and not self.first.active()
                     and getattr(self.stream, "_registered", False)
                     and cadence.speed(self.stream.geom) == 42)
            if mode == "target":
                need(renew and self.supports_target() and token is None, "local_measure_only")
            gen,ring,_,counts=counted_read(rx, click) if renew else rx.read(click)
            anchor=stamp(ring[-1],self.stream.geom) if ring else None
            if mode=="first":
                self.first=base.Timed(None,0.)
            if mode in ("reference","first","adjacent"):
                self.series=None
            if mode=="reference":
                self.reference=base.Timed(None,0.)
            self.report=base.Timed(None,0.)
            request=secrets.token_hex(12)
            self.state=dict(phase="running",mode=mode,request=request,step="acquire",
                            contiguous=0,peak=0,wait_ms=0,motion_restarts=0)
            origin = (rx, self.stream.geom, counts) if renew else None
            self.job=threading.Thread(target=self.collect,args=(mode,request,click,gen,anchor,origin),
                                      name="fresh-burst",daemon=True)
            self.job.start()
            return self.status()

    def collect(self,mode,request,click,gen,anchor,origin=None):
        boundary = gen
        previous = origin[2] if origin else None
        reacquired = 0
        absolute = anchor
        deadline=click+self.timeout
        floor=click
        peak=restarts=gaps=0
        prior=anchor
        try:
            while True:
                self.available()
                now=time.perf_counter()
                need(now<deadline,"moved_surface" if restarts and peak==8 else "capture_timeout")
                current,ring,_,counts=(counted_read(self.stream.rx, now) if origin
                                       else self.stream.rx.read(now))
                if origin:
                    need(self.stream.rx is origin[0] and self.stream.geom is origin[1]
                         and current >= gen, "different_profile")
                # A producer can commit while we are descheduled at the lock.
                now=time.perf_counter()
                self.available()
                if origin:
                    need(now < deadline, "moved_surface" if restarts and peak == 8 else "capture_timeout")
                if current!=gen:
                    gaps+=1
                    gen=current
                # Never append to this tuple. The receiver alone owns continuity.
                burst=tuple(f for f in ring if f["seconds"]>floor)
                if burst:
                    tail=stamp(burst[-1],self.stream.geom)
                    if origin and current != boundary:
                        first = stamp(burst[0], self.stream.geom)
                        need((prior is None or all(first[k] == prior[k] for k in ("epoch", "cal")))
                             and all(first[k] == tail[k] for k in ("epoch", "cal"))
                             and all(f["generation"] == first["generation"] for f in burst),
                             "different_profile")
                        loss_only(previous, counts, prior, tail, first, len(burst))
                        anchor = first
                        reacquired += 1
                    elif prior is not None:
                        same_clock(prior,tail)
                    if origin:
                        if absolute is None:
                            absolute = tail
                        need(clock_matches(absolute, tail), "discontinuity")
                        # A reset notification can precede the next receipt.
                        # Advance the baseline only when a real frame arrives.
                        previous, boundary = counts, current
                    prior=tail
                    if anchor is not None:
                        same_clock(anchor,tail)
                    else:
                        anchor=tail
                n=len(burst)
                peak=max(peak,n)
                elapsed=round((now-click)*1000)
                with self.guard:
                    self.state.update(contiguous=n,peak=peak,wait_ms=elapsed,
                                      motion_restarts=restarts,receiver_changes=gaps)
                    if origin:
                        self.state["reacquired"] = reacquired
                if n!=8 or now-burst[-1]["seconds"]>=.16:
                    self.abort.wait(.009)
                    continue
                times=[x["seconds"] for x in burst]
                need(times[-1]<=now+.002 and times[-1]<deadline and
                     all(a<=b for a,b in zip(times,times[1:])),"discontinuity")
                # Keep frame identities and the final wire bytes together even
                # when the current live view advances during geometry solving.
                with self.guard:
                    self.state.update(step="verify",exposure=burst[-1]["frame_id"])
                begin=time.perf_counter()
                try:
                    result,first,ref=self._evaluate(mode,gen,burst,request)
                except ValueError as exc:
                    if str(exc)!="moved_surface":
                        raise
                    restarts+=1
                    floor=times[-1]
                    with self.guard:
                        self.state.update(step="acquire",motion_restarts=restarts,contiguous=0)
                        self.counts["motion_restarts"]+=1
                    continue
                break
            finish=time.perf_counter()
            result.update(elapsed_ms=(finish-click)*1000.,solve_ms=(finish-begin)*1000.,
                          acquisition=dict(wait_ms=elapsed,receiver_changes=gaps,
                                           motion_restarts=restarts,post_trigger=True))
            if origin:
                result["acquisition"]["reacquired"] = reacquired
            base.d.encode(result)
            with self.guard:
                if self.closed or self.abort.is_set():
                    return
                if first:
                    self.first=base.Timed(first,finish+180.)
                if mode=="adjacent":
                    self.first=base.Timed(None,0.)
                if ref:
                    self.reference=base.Timed(ref,finish+600.)
                self.report=base.Timed((result,burst[-1]["raw"]),finish+180.)
                self.state.update(phase="ready",step="complete",outcome=result["outcome"],
                                  elapsed_ms=result["elapsed_ms"])
                self.counts[result["outcome"]]+=1
                if gaps:self.counts["recovered_after_gap"]+=1
        except Exception as exc:
            if not isinstance(exc,base.m.NUMERIC):
                import traceback
                traceback.print_exc()
            code=str(exc)[:80] if isinstance(exc,ValueError) else "inspection_error"
            with self.guard:
                if self.closed or self.abort.is_set():
                    return
                self.counts["rejected"]+=1
                self.counts["failure_"+code]+=1
                self.state.update(phase="rejected",step="failed",reason=code,
                                  elapsed_ms=(time.perf_counter()-click)*1000.)
