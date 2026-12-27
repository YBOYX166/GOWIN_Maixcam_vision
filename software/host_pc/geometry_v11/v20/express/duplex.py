"""Explicit loopback OHX1 experiment. Never accepts a live hardware binding."""
from collections import Counter, deque
from dataclasses import replace
import math
from time import perf_counter

import numpy as np

from .. import wire as w, wire_native as native
from ..calibration import field
from ..cadence import ingress
from ..compact import History


class ExpressDuplex(ingress.BatchedDuplex):
    """IOCP peer is an actual localhost port. OHA4 describes the virtual peer.

    Production applications must use the physically bound History constructor.
    Here the diagnostic source and the local proxy differ only in peer address.
    The normal station and its native Join process every published STILL.
    """
    local = ("127.0.0.1",)
    diagnostic = ("192.0.2.1",52010)
    ttl = .120

    def __init__(self, binding, grid, grid_sha, visits=3):
        if (type(binding) is not w.Profile or binding.peer[0] not in self.local or
                binding.calib_id != 0x06000001 or visits not in (1,3)):
            raise ValueError("loopback_diagnostic_only")
        super().__init__(binding)
        self.binding = binding
        self.profile = replace(binding, peer=self.diagnostic)
        self.reserve = deque(History.synthetic(self.profile, grid, grid_sha)
                             for _ in range(visits))
        self._reply = field.codec().reply
        self.history = self.latest = None
        self.staged = Counter()
        self.records = []
        self.ends = []
        self._release = deque()
        self._sent = -math.inf
        self._expected = 1
        self._closed = False
        self.failure = None

    def _cut(self, reason):
        if self.failure is None:
            self.failure = str(reason)
            self.staged["rejected"] += 1
            if self.history is not None:
                self.history.cut(reason)
            self._release.clear()

    def _bind(self, frame):
        if self.latest is not None and not frame.follows(self.latest,period=(600000,710526)):
            self._cut("discontinuous_live")
        self.latest = frame
        if self.failure is None and self.history is not None:
            if not self.history.observe(replace(frame,profile=self.profile)):
                self._cut(self.history.reason or "inactive_history")

    def _control(self, packet, t):
        try:
            packet = bytes(packet)
            answer = self._reply(packet)
            if self.latest is None or answer["issued"]!=self.latest.seq:
                raise ValueError("control_exposure")
            if answer["op"]=="history":
                if self.history is not None or self._release or not self.reserve:
                    raise ValueError("overlap")
                self.history = h = self.reserve.popleft()
                fence = replace(self.latest,profile=self.profile)
                if not h.begin(fence,packet,t) or h.burst!=self._expected:
                    raise ValueError(h.reason or "history_generation")
                self._expected += 1
                self.records.append(dict(generation=h.burst,arm_s=t,fence=fence.seq))
                self.staged["begun"] += 1
            elif answer["op"]=="status":
                h = self.history
                if h is None or not h.seal(packet,t):
                    raise ValueError(h.reason if h is not None else "unarmed")
                self.records[-1]["seal_s"] = t
                self.staged["sealed"] += 1
            else:
                raise ValueError("unknown_control")
        except ValueError as exc:
            self._cut(exc)

    def _push(self, packet, t):
        if self.failure is not None:
            return
        h = self.history
        if h is None or h.phase!="receiving":
            self._cut("unexpected_data")
            return
        if not h.push(bytes(packet),self.diagnostic,t) and h.reason is not None:
            self._cut(h.reason)
        self.staged["ohx_datagrams"] += 1

    def _finish(self,t):
        h = self.history
        if h is not None and self.failure is None:
            burst = h.poll(t)
            if h.reason is not None:
                self._cut(h.reason)
            elif burst is not None:
                self.records[-1].update(first=burst[0].seq,last=burst[-1].seq,
                    decoded_s=perf_counter(),first_packet_s=min(f.first_s for f in burst),
                    wire_end_s=max(f.complete_s for f in burst),
                    observed_end_s=[f.complete_s for f in burst],
                    crc=[f.crc for f in burst],restore_ms=list(h.times_ms),
                    join_ms=h.join_ms,join=dict(h.join.counts),fec=dict(h.stats))
                self._release.extend(burst)
                self.staged["verified"] += 1
                self.history = None
                h.close()
        if self._release and self.failure is None:
            now = perf_counter()
            if not -.002 <= now-self.latest.complete_s <= self.ttl:
                self._cut("stale_release")
            # Leave a short interval for LIVE between two *additional*
            # native Join checks. Never enqueue 8 x 6.45 MB in a single poll.
            elif now-self._sent >= .005:
                self._sent = now
                frame = self._release.popleft()
                self.still.counts["still"] += 1
                self.ends.append((frame.seq,frame.first_s,frame.complete_s,now))
                if not self._release:
                    self.records[-1]["released_s"] = now
                # Host complete means disclosed after full history verification.
                # The actual first/last wire times remain in records and ends.
                return replace(frame,profile=self.binding,complete_s=now)

    def _ordered(self,view,n):
        out=[]
        self.ordered+=1
        for i in range(n):
            off=i*native.STRIDE
            t,size,match=native.ABI.unpack_from(view,off)
            start=off+native.ABI.size
            p=view[start:start+size] if size<=1440 else b""
            if match!=1:
                self.staged["foreign"]+=1
            elif size==44:
                if self.failure is None:
                    self._control(p,t)
            elif size==w.LENGTH and p[44]&2:
                self._push(p,t)
            elif size==w.LENGTH:
                f=self.live.push(p,self.binding.peer,t)
                if f is not None:
                    self._bind(f)
                    out.append(f)
            else:
                self._cut("wire_size")
        return out

    def batch(self,buf,n):
        if self._closed or type(buf) is not native.Buffer or type(n) is not int or not 0<=n<=native.BATCH:
            raise ValueError("io_buffer")
        if not n:
            return []
        raw=memoryview(buf).cast("B")
        off=(n-1)*native.STRIDE
        last=native.ABI.unpack_from(raw,off)[0]
        sizes=np.ndarray((n,),"<u4",buffer=raw,offset=8,strides=(native.STRIDE,))
        if np.any(sizes!=w.LENGTH):
            # Explicit 44-byte synthetic UART receipt, or bad packet length.
            out=self._ordered(raw,n)
        else:
            k=self._split(buf,n,self._tmp)
            if not 0<=k<=n:
                raise RuntimeError("partition_abi")
            mixed=0<k<n
            src=self._tmp if mixed else buf
            out=self.live.batch(src,k) if k else []
            if mixed:
                self.mixed+=1
            idx=0
            if k<n:
                raw=memoryview(src).cast("B")
                for i in range(k,n):
                    offset=i*native.STRIDE
                    t,size,match=native.ABI.unpack_from(raw,offset)
                    # Merge in timestamp order despite the stable partition.
                    while idx<len(out) and out[idx].complete_s<=t:
                        self._bind(out[idx])
                        idx+=1
                    if match==1:
                        a=offset+native.ABI.size
                        self._push(raw[a:a+size],t)
                    else:
                        self.staged["foreign"]+=1
            for f in out[idx:]:
                self._bind(f)
        released=self._finish(last)
        if released is not None:
            out.append(released)
        return out

    def expire(self,now):
        self.live.expire(now)
        if self.latest is not None and not -.002<=now-self.latest.complete_s<=self.ttl:
            self._cut("live_timeout")

    def close(self):
        if self._closed:
            return
        self._closed=True
        if self.history is not None:
            self._cut("unsealed")
            self.history.close()
        if self._release or self.reserve:
            self._cut("unfinished")
        while self.reserve:
            self.reserve.popleft().close()
