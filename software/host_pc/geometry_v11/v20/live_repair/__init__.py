"""Opt-in LIVE packet repair experiment. No board or socket entry point.

Leave every original OSH4 byte unchanged. One OLX1 redundant packet protects
a column of the 60 x 30 payload matrix. Losing an entire frame, mixing
exposures, or failing a certificate never falls back to previous images.
"""
from dataclasses import dataclass
from time import perf_counter
from zlib import crc32

import numpy as np

from .. import wire as w, wire_native as native

MAGIC = b"OLX1"
COLUMNS = 30
ROWS = 60
assert w.LIVE == ROWS*COLUMNS and w.PAYLOAD == 1280


@dataclass(frozen=True)
class Receipt:
    seq: int
    tick: int
    crc: int
    segment: int
    recovered: tuple


def redundancy(packed, terminal):
    """Reference encoder over exact LIVE bytes and the original final datagram."""
    payload = memoryview(packed).cast("B")
    if (len(payload)!=w.LIVE*w.PAYLOAD or len(terminal)!=w.LENGTH or
            w.CRC.unpack_from(terminal,w.LENGTH-4)[0]!=crc32(terminal[:-4])):
        raise ValueError("incomplete_live")
    head = list(w.HEAD.unpack_from(terminal))
    if (head[0]!=b"OSH4" or tuple(head[2:6])!=(w.LIVE-1,w.LIVE,w.WIDTH,w.HEIGHT)
            or head[13] not in (1,5) or tuple(head[14:17])!=(6,20,1)
            or not head[-1] or not head[-3]<=head[-2]<=w.COUNT
            or not head[6] or not head[7] or not head[9]
            or min(head[11:13])<16 or abs(head[11]-head[12])>4
            or abs(head[10])>min(head[11:13])
            or payload[-w.PAYLOAD:]!=terminal[w.HEAD.size:-4]
            or crc32(payload)!=head[-4]):
        raise ValueError("bad_live_certificate")
    mat = np.frombuffer(payload,np.uint8).reshape(ROWS,COLUMNS,w.PAYLOAD)
    parity = np.bitwise_xor.reduce(mat,axis=0)
    head[0],head[3],head[13] = MAGIC,COLUMNS,(head[13]&4)|8
    for i, block in enumerate(parity):
        head[2] = i
        packet = w.HEAD.pack(*head)+block.tobytes()
        yield packet + w.CRC.pack(crc32(packet))


def _spans(groups):
    """Maximal adjacent column ranges, regardless of missing row order."""
    first = end = None
    for col in sorted(groups):
        if col != end:
            if first is not None:
                yield first, end
            first = col
        end = col+1
    if first is not None:
        yield first, end


def _recover(data, blocks, holes):
    """Only after _try has proved one missing word per covered column.

    Put parity in the hole itself. XOR of the 60 rows now gives the lost
    payload, even when adjacent columns have holes in different rows. Raw
    uint64 XOR is byte-exact without a conversion or a second frame buffer.
    """
    raw = memoryview(data)
    images = np.frombuffer(raw, np.uint64).reshape(ROWS, COLUMNS, -1)
    offsets = {i % COLUMNS: i*w.PAYLOAD for i in holes}
    for col, offset in offsets.items():
        raw[offset:offset+w.PAYLOAD] = blocks[col]
    # 38,400 bytes of disjoint output. Only reduced columns are read.
    result = np.empty_like(images[0])
    for first, end in _spans(offsets):
        np.bitwise_xor.reduce(images[:, first:end], axis=0, out=result[first:end])
    repaired = memoryview(result).cast("B")
    for col, offset in offsets.items():
        start = col*w.PAYLOAD
        raw[offset:offset+w.PAYLOAD] = repaired[start:start+w.PAYLOAD]


class _Repair:
    """An incomplete LIVE frame alone can consume its own repair trailer.

    A valid original frame is emitted immediately without waiting for OLX1.
    The existing raster restore checks the original frame CRC and point counts.
    """
    def __init__(self, binding, **options):
        if type(binding) is not w.Profile:
            raise ValueError("live_profile")
        super().__init__(binding,**options)
        self.last_delivery = None
        self._reset_groups()

    def _reset_groups(self):
        self._blocks = {}
        self._certificate = None

    def _start(self, seq, count, stamp, now):
        ok = super()._start(seq,count,stamp,now)
        if ok:
            self._reset_groups()
            self.last_delivery = None
        return ok

    def _abort(self, reason):
        self._reset_groups()
        self.last_delivery = None
        return super()._abort(reason)

    def _finish(self, now, fixed=()):
        if self._certificate is not None and self.tail!=self._certificate:
            return self._abort("repair_certificate")
        self._reset_groups()
        frame = super()._finish(now)
        if frame is not None and not frame.full:
            self.last_delivery = Receipt(frame.seq,frame.tick,frame.crc,frame.segment,fixed)
            if fixed:
                self.counts["repaired_frames"] += 1
                self.counts["repaired_packets"] += len(fixed)
        return frame

    def _try(self, now):
        # After an out-of-order parity packet a native fast span could
        # otherwise bypass a final check. Only unordered arrivals pay this cost.
        self.next_index = 0
        if not self.left or self.left>len(self._blocks):
            return
        holes = []
        col = set()
        i = self.seen.find(0)
        while i>=0:
            group = i%COLUMNS
            if group in col or group not in self._blocks:
                return
            holes.append(i)
            col.add(group)
            i = self.seen.find(0,i+1)
        if len(holes)!=self.left:
            return self._abort("repair_ledger")
        if self.tail is not None and self._certificate!=self.tail:
            return self._abort("repair_certificate")
        _recover(self.data, self._blocks, holes)
        for index in holes:
            self.seen[index] = 1
        self.left = 0
        self.tail = self._certificate
        return self._finish(now,tuple(holes))

    def push(self, packet, addr, now=None):
        now = perf_counter() if now is None else now
        if packet[:4]!=MAGIC:
            frame = super().push(packet,addr,now)
            if frame is None and self.active is not None and self._blocks:
                return self._try(now)
            return frame
        if not self.expire(now):
            return
        self.last_time = now
        if addr!=self.binding.peer:
            self.counts["foreign"] += 1
            return
        if len(packet)!=w.LENGTH:
            return self._abort("repair_length")
        view = memoryview(packet)
        if crc32(view[:-4])!=w.CRC.unpack_from(view,w.LENGTH-4)[0]:
            return self._abort("repair_crc")
        (_,seq,i,count,width,height,cal,epoch,tick,session,dt,ll,lr,flags,frac,
         bits,version,check,invalid,excluded,commit) = w.HEAD.unpack_from(view)
        if self.active!=seq:
            self.counts["unused_parity"] += 1
            return
        if ((width,height,cal,epoch)!=self.fixed or session!=self.binding.session_id
                or (tick,dt,ll,lr,False)!=self.stamp or i>=COLUMNS or count!=COLUMNS
                or (flags,frac,bits,version)!=(self.flags|8,6,20,1)):
            return self._abort("repair_binding")
        cert = check,invalid,excluded,commit
        if (not commit or not invalid<=excluded<=w.COUNT or
                self._certificate not in (None,cert) or self.tail not in (None,cert)):
            return self._abort("repair_certificate")
        coded = bytes(view[w.HEAD.size:-4])
        if i in self._blocks:
            if self._blocks[i]!=coded:
                return self._abort("repair_conflict")
            self.counts["duplicate_repair"] += 1
            return
        self._certificate = cert
        self._blocks[i] = coded
        return self._try(now)


class Decoder(_Repair,w.Decoder):
    """Reference CPU implementation."""


class NativeDecoder(_Repair,native.Decoder):
    """Uses the existing Win64 batch verifier on untouched data packets."""
