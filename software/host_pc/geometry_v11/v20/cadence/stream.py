"""Bound OSH4 receive service. Sockets and device setup belong to the caller.

Start run() on one receive thread. UI readers call snapshot() independently.
The replay API is restricted to uncalibrated display and protocol tests.
"""
from collections import Counter, deque
from copy import deepcopy
import json
from math import ceil, floor, isfinite
import socket
from statistics import median
from threading import Lock
from time import perf_counter

from ... import queued_reader
from .. import link, wire, wire_native
from ..calibration import bind_verified
from ..calibration.binding import PERIODS
from . import snapshot as packed
from . import ingress,evidence as views
from .live import VectorDuplex
from .worker import IsolatedStation

TTL=.120
# Necessary condition for a startup witness on a 1 Gbit/s link. Ignore all
# preambles, headers and gaps outside the UDP data to keep it conservative.
MIN_LIVE_SPAN=(wire.LIVE-1)*wire.LENGTH*8/1.e9
NORMAL=frozenset(("fast_packets","live","still","duplicate","foreign","late","missing"))


class _Clock:
    """27 MHz exposures and host completion times have distinct origins."""
    def __init__(self,mode):
        if type(mode) is not int or not 0<=mode<len(PERIODS):
            raise ValueError("sensor_mode")
        self.mode=mode
        self.expected=PERIODS[mode]
        self.period=(ceil(self.expected*.994),floor(self.expected*1.006))
        self.deltas=deque(maxlen=7)
        self.reset()

    def reset(self):
        self.previous=None
        self.deltas.clear()

    def observe(self,frame):
        if (frame.full or abs(frame.line_l-frame.line_r)>4
            or abs(frame.dt)>min(frame.line_l,frame.line_r)
            or any(abs(750.*v/self.expected-1.)>.006 for v in (frame.line_l,frame.line_r))):
            self.reset()
            return "line_clock"
        old=self.previous
        self.previous=(frame.seq,frame.tick,frame.segment,frame.complete_s)
        if old is None:
            return "warming"
        seq,tick,epoch,previous_s=old
        delta=wire.forward(tick,frame.tick,wire.MASK64)
        if wire.forward(seq,frame.seq)!=1 or frame.segment!=epoch:
            self.deltas.clear()
            return "live_gap"
        if frame.complete_s<=previous_s or not self.period[0]<=delta<=self.period[1]:
            self.deltas.clear()
            return "exposure_clock"
        # A socket may already contain several full frames when the receiver
        # starts. IOCP stamps a completion as it is drained. Do not publish
        # that backlog as a fresh startup pair, even when its device ticks
        # are perfectly spaced. After sync the original watchdog governs.
        if (not self.deltas and min(frame.complete_s-previous_s,
                                   frame.complete_s-frame.first_s)<MIN_LIVE_SPAN):
            return "buffered_startup"
        self.deltas.append(delta)
        observed=median(self.deltas)
        errors=[abs(observed/v-1.) for v in PERIODS]
        if errors[self.mode]>=min(e for k,e in enumerate(errors) if k!=self.mode):
            self.deltas.clear()
            return "cadence_mismatch"
        return "ready"


def _faults(dec):
    # Deliberate STILL sequence gaps occur between independent replay groups.
    return sum(count for key,count in dec.counts.items() if key not in NORMAL)


def _supports_selection(station,frame,mark):
    """Reject a disappeared third pose even if an alternative still agrees."""
    if not (station and station.last_joint and station.result is not None
            and mark and mark["compatible"] and mark["frame"]==frame.seq
            and mark["tick"]==frame.tick and (station.turn_state or {}).get("phase")=="complete"):
        return False
    ticket,_,decision=station.last_joint
    r=station.result
    if (ticket.profile!=frame.profile or ticket.segment!=station.collect.segment
            or (r.first,r.last,r.end_tick)!=ticket.source[-1]
            or mark["measurement_end"]!=r.last or not decision.get("compatible")):
        return False
    for option in r.options:
        if option.name==decision["visits"][-1]:
            # Station.accept has already checked the primary on this frame.
            return option.box is r.box or bool(option.probe(frame.q,frame.trusted)["ok"])
    return False


def _model(station,mark,show_group=False):
    if station is None:
        return dict(phase="disabled",compatible=False,new_measurement=False)
    state=station.turn_state or {}
    match=bool(mark and mark["compatible"] and station.result is not None)
    out=dict(phase=state.get("phase","idle"),compatible=match,new_measurement=False,
             observations=int(state.get("total",0)),started=station.counts["started"],
             measured=station.counts["modeled"],rejected=station.counts["rejected"],
             compatible_frames=station.counts["compatible"])
    if match:
        report=station.result
        out["previous_fit"]=dict(first=report.first,last=report.last,
                                 dims_mm=list(map(float,report.box["dims"])))
        joint=state.get("joint")
        if (show_group and state.get("phase")=="complete" and joint and joint.get("compatible") is True
            and joint.get("repeat_only") is True and state.get("frames")
            and state["frames"][-1]==[report.first,report.last]):
            out["repeat_only"]=dict(dims_mm=list(map(float,joint["dims"])),
                                    confirmed_on=int(state["confirmed_on"]))
    return out


class LiveStream:
    """Single-session, single-writer latest-frame mailbox for a display backend."""
    @classmethod
    def preview(cls,profile,*,mode=2,vector=False,batched=False):
        return cls(profile,mode=mode,vector=vector,batched=batched)

    @classmethod
    def replay(cls,profile,*,mode=2,vector=False,batched=False):
        return cls(profile,mode=mode,vector=vector,batched=batched,replay=True)

    @classmethod
    def verified(cls,profile,receipt,encoded_reply,*,expected_build_id,review_sha256,
                 solver="surface",vector=False,batched=False):
        return cls(profile,binding=(receipt,encoded_reply,expected_build_id,review_sha256),
                   solver=solver,vector=vector,batched=batched)

    def __init__(self,profile,*,mode=None,vector=False,batched=False,replay=False,
                 binding=None,solver="surface"):
        if type(profile) is not wire.Profile or type(vector) is not bool or type(replay) is not bool:
            raise ValueError("registered_packet_profile")
        if solver not in ("joint","surface","panel"):
            raise ValueError("unsupported_solver")
        if type(batched) is not bool or batched and not vector:
            raise ValueError("batched_requires_vector")
        self._cam=None
        if binding is not None:
            if mode is not None or replay:
                raise ValueError("installed_mode_only")
            receipt,reply,build,digest=binding
            self._cam=bind_verified(profile,receipt,reply,expected_build_id=build,
                                    review_sha256=digest)
            if profile.session_id==0x06000001 or profile.session_id>>16==0x7f20:
                raise ValueError("diagnostic_session")
            mode=json.loads(receipt.body)["candidate"]["sensor_mode"]
        self._clock=_Clock(mode)
        self._profile=profile
        self._solver=solver
        self._offline=replay
        self._now=0. if replay else None
        self._dec=(ingress.BatchedDuplex if batched else VectorDuplex if vector else link.Duplex)(profile)
        self._batched=batched
        self._lock=Lock()
        self._writer=Lock()
        self._started=self._closed=False
        self._station=None
        self._command=None
        self._generation=0
        self._request=0
        self._fault_total=0
        self._last_faults={}
        self._pair_time=None
        self._last_host=None
        self._latest=None
        self._origin="offline_preview" if replay else "live" if self._cam else "preview"
        self._approved=()
        self._candidate=None
        self._last_reason="await_live"
        self._stats=Counter()
        self._delivered=deque(maxlen=512)
        self._native=None
        self._final_counts=None

    def final_counts(self):
        """Read a detached report even when a terminal receive fault raised."""
        with self._lock:
            return deepcopy(self._final_counts)

    def _time(self):
        return self._now if self._offline else perf_counter()

    def _fresh(self,now):
        return self._latest and 0.<=now-self._latest[0]<=TTL

    def snapshot(self):
        """Return one coherent JSON-safe header and immutable payload, or empty."""
        with self._lock:
            now=self._time()
            p=self._profile
            ready=bool(self._fresh(now))
            meta=dict(source=self._origin,available=ready,calibrated=bool(ready and self._cam),
                      accuracy_verified=False,sequence_epoch=self._generation,
                      sensor_mode=self._clock.mode,session_id=p.session_id,calib_id=p.calib_id,
                      cfg_epoch=p.cfg_epoch,swap=p.swap,request_id=self._request,
                      counts=dict(self._stats),wire_faults=dict(self._last_faults),
                      snapshot_count_1s=sum(0<=now-t<1. for t in self._delivered))
            if not ready:
                why="live_timeout" if self._latest else self._last_reason
                return dict(meta,state=why,layout=packed._layout(b""),
                            model=dict(phase="unavailable",compatible=False,new_measurement=False)),b""
            arrived,header,body,_,_=self._latest
            meta.update(deepcopy(header))
            meta["age_ms"]=(now-arrived)*1000.
            if self._command:
                meta["model"]=dict(phase="command_pending",compatible=False,new_measurement=False)
            return meta,body

    def _view(self,index):
        # Freeze any image arrays and verify projections off the receiver
        # thread. Check the same evidence is still current before returning it.
        for _ in range(2):
            with self._lock:
                if self._command or not self._fresh(self._time()):
                    return None
                ref=self._latest[index]
            if ref is None:
                return None
            value=ref.value
            with self._lock:
                if self._command or not self._fresh(self._time()):
                    return None
                if self._latest[index] is ref:
                    return value
        return None

    def latest(self):
        """A read-only native LIVE frame, or None if expired or changing."""
        return self._view(3)

    def evidence(self):
        """Three verified historical poses if the current check still holds."""
        return self._view(4)

    def review(self):
        """Atomic (LiveView, Evidence or None), or None when stale or changing.

        The second item is historical. It is never a position on the first
        item. Draw the outlines only over their own rectified STILL images.
        """
        for _ in range(2):
            with self._lock:
                if self._command or not self._fresh(self._time()):
                    return None
                source=self._latest
            history=source[4].value if source[4] is not None else None
            current=source[3].value
            with self._lock:
                if self._command or not self._fresh(self._time()):
                    return None
                if self._latest is source:
                    return current,history
        return None

    def arm(self,*,confirmed=False):
        """Fence the next fresh exposure after a deliberate operator request."""
        if confirmed is not True:
            raise ValueError("confirm_same_object")
        with self._lock:
            now=self._time()
            if self._station is None or not self._cam or not self._fresh(now):
                raise ValueError("verified_live_required")
            if self._command or self._latest[1]["model"]["phase"] in ("armed","turn","retry","combining"):
                raise ValueError("turns_in_progress")
            self._request+=1
            self._command=("arm",self._request,now)
            return self._request

    def cancel(self):
        with self._lock:
            if self._closed or self._station is None:
                raise ValueError("no_active_turns")
            self._request+=1
            self._command=("cancel",self._request,self._time())
            return self._request

    def _invalidate(self,why,*,keep_pair=False):
        self._approved=()
        self._candidate=None
        if not keep_pair:
            self._clock.reset()
            self._pair_time=None
        with self._lock:
            self._latest=None
            self._command=None
            self._generation+=1
            self._stats[why]+=1
            self._last_reason=why
        st=self._station
        if st:
            st.collect.cut(why)
            st.cancel_turns(why)
            st.last_live_s=st.result=None

    def _publish(self,frame,mark):
        st=self._station
        now=self._time()
        with self._lock:
            pending=self._command
        if pending and (pending[0]=="cancel" or frame.complete_s>=pending[2]):
            self._approved=()
            self._candidate=None
            if pending[0]=="arm":
                st.begin_turns(frame,confirmed=True,now=now)
            else:
                st.cancel_turns("operator_cancel")
                st.result=None
            mark=None
        else:
            pending=None
        group=None
        phase=(st.turn_state or {}).get("phase") if st else None
        if len(self._approved)==3 and _supports_selection(st,frame,mark):
            group=self._latest[4] if self._latest is not None else None
            if group is None or group.ticket!=st.last_joint[0]:
                group=views._Group(*st.last_joint,self._approved,st.cam)
        elif phase in ("closed","complete"):
            self._approved=()
            self._candidate=None
        body=packed._encode(frame,self._cam)
        hdr=dict(state="ready",seq=frame.seq,ticks_27mhz=frame.tick,tick_hex=f"{frame.tick:016x}",
                 first_s=frame.first_s,complete_s=frame.complete_s,
                 period_27mhz=self._clock.deltas[-1],commit_27mhz=frame.commit_ticks,
                 skew_27mhz=frame.dt,line_l=frame.line_l,line_r=frame.line_r,
                 invalid=frame.invalid,excluded=frame.excluded,source_crc32=frame.crc,
                 payload_crc32=wire.crc32(body),layout=packed._layout(body),
                 model=_model(st,mark,group is not None))
        when=self._time()
        if not 0.<=when-frame.complete_s<=TTL:
            self._invalidate("late_texture")
            return
        current=views._Live(frame,hdr,body,self._origin,self._cam is not None)
        with self._lock:
            if self._command==pending:
                self._command=None
            self._latest=(frame.complete_s,hdr,body,current,group)
            self._delivered.append(when)
            self._stats["published"]+=1

    def _frame(self,f):
        now=self._time()
        with self._lock:
            self._stats["decoded_still" if f.full else "decoded_live"]+=1
        if (f.profile!=self._profile or not isfinite(f.first_s) or not isfinite(f.complete_s)
            or f.first_s>f.complete_s or not 0.<=now-f.complete_s<=TTL):
            self._invalidate("arrival_clock")
            return
        if f.full:
            if self._station and self._clock.deltas:
                starts=self._station.counts["started"]
                self._station.accept(f)
                if self._station.guide and self._station.counts["started"]>starts:
                    self._candidate=f
            return
        readiness=self._clock.observe(f)
        self._pair_time=f.complete_s
        if readiness!="ready":
            self._invalidate(readiness,keep_pair=self._clock.previous is not None)
            return
        st=self._station
        mark=None
        if st:
            count=st.counts["turns"]
            mark=st.accept(f)
            if st.counts["turns"]>count:
                candidate=self._candidate
                if (candidate is not None and mark["compatible"] and st.result and
                        (candidate.seq,candidate.tick)==(st.result.last,st.result.end_tick)
                        and len(self._approved)<3):
                    self._approved+= (views._Exposure(candidate,f.seq,f.tick),)
                else:
                    self._approved=()
                self._candidate=None
            elif not st.task and not mark["compatible"]:
                self._candidate=None
        self._publish(f,mark)

    def _feed(self,buffer,n):
        now=self._time()
        if not isfinite(now) or self._last_host is not None and now<self._last_host:
            self._invalidate("host_clock")
            return
        self._last_host=now
        if self._pair_time is not None and now-self._pair_time>TTL:
            self._invalidate("live_timeout")
        if n:
            frames=self._dec.batch(buffer,n)
        else:
            self._dec.expire(now)
            frames=()
            if self._station:
                self._station.expire(now)
        errors=_faults(self._dec.live)+_faults(self._dec.still)
        if errors!=self._fault_total:
            self._fault_total=errors
            with self._lock:
                self._last_faults={name+"."+k:v for name,dec in
                    (("live",self._dec.live),("still",self._dec.still))
                    for k,v in dec.counts.items() if k not in NORMAL}
            # No prefix of a mixed good/corrupt read is safe to display.
            self._invalidate("wire_error")
            return
        for f in frames:
            self._frame(f)

    def feed_replay(self,buffer,n,*,now):
        """Off-board test ingress. Never accepts a verified instance."""
        if not self._offline or self._cam is not None:
            raise ValueError("preview_replay_only")
        if not self._writer.acquire(blocking=False):
            raise RuntimeError("single_writer_required")
        try:
            if self._closed:
                raise RuntimeError("closed_stream")
            if type(buffer) is not wire_native.Buffer or type(n) is not int or not 0<=n<=wire_native.BATCH:
                raise ValueError("batch")
            if type(now) not in (float,int) or not isfinite(now):
                raise ValueError("clock")
            self._now=float(now)
            self._feed(buffer,n)
        except Exception:
            self._invalidate("replay_error")
            raise
        finally:
            self._writer.release()

    def run(self,sock,stop):
        """Drive one already bound UDP socket to EOF or stop. Caller closes it.

        Use a guarded Windows main() before spawning any fit process. A changed
        device, session, or peer requires a new verified binding and socket.
        """
        if self._offline:
            raise ValueError("no_socket_for_replay")
        if (sock.family!=socket.AF_INET or sock.type!=socket.SOCK_DGRAM
                or sock.gettimeout() is not None or not sock.getsockname()[1]):
            raise ValueError("bound_blocking_ipv4_required")
        if not self._writer.acquire(blocking=False):
            raise RuntimeError("single_writer_required")
        try:
            if self._started:
                raise RuntimeError("new_stream_required")
            self._started=True
            return self._read_socket(sock,stop)
        finally:
            self._writer.release()

    def _read_socket(self,sock,stop):
        reason="receiver_error"
        session=None
        try:
            if self._cam is not None:
                self._station=IsolatedStation(self._profile,self._cam,
                    calibrated_id=self._profile.calib_id,period=self._clock.period,
                    solver=self._solver,defer_joint=True)
            buf=wire_native.Buffer()
            lib=ingress.library() if self._batched else queued_reader.library("iocp")
            session=queued_reader.Session(lib,"iocp",sock,self._profile.peer)
            while not stop.is_set():
                n=session.read(buf)
                if n<0:
                    reason="queue_overrun" if n==-10055 else "receiver_error"
                    raise OSError(-n,reason)
                self._feed(buf,n)
            reason="stopped"
        finally:
            self._closed=True
            try:
                try:
                    self._invalidate(reason)
                finally:
                    try:
                        if session is not None:
                            high=session.close()
                            self._native=dict(peak=high,**session.stats)
                    finally:
                        if self._station is not None:
                            self._station.close()
            finally:
                # The stream is single-use. Keep counters, never a partial
                # LIVE / STILL payload or a closed fit worker for UI readers.
                with self._lock:
                    self._final_counts=dict(native=self._native,events=dict(self._stats),
                                            live=dict(self._dec.live.counts),
                                            still=dict(self._dec.still.counts))
                    self._dec=self._station=None
        return self.final_counts()
