"""Spread STILL validation across preceding DMA-sized reads.

This is a drop-in receive decoder. No executor, clock, delay, mutable
publication, or different station. The original packet state machine owns
all header/CRC/sequence checks and the only route to a complete Frame.
"""
from collections import Counter

import numpy as np

from .. import wire as w, wire_native as native
from ..cadence.ingress import BatchedDuplex


PACKETS_PER_ROW=7
assert w.PAYLOAD*PACKETS_PER_ROW==w.WIDTH*w.DTYPE.itemsize
assert w.HEIGHT*PACKETS_PER_ROW==w.STILL


class _Prefix:
    def __init__(self):
        self.rows=self.invalid=self.excluded=0
        self.illegal=False
        self.keep=np.empty((w.HEIGHT,w.WIDTH),dtype=np.bool_)

    def advance(self,source,rows):
        block=np.frombuffer(source,w.DTYPE,count=w.COUNT).reshape(self.keep.shape)[self.rows:rows]
        q=block["disp_q"]
        keep=self.keep[self.rows:rows]
        self.illegal |= bool(np.any((q>=6144)&(q!=65535)))
        self.invalid+=q.size-int(np.count_nonzero((q>0)&(q<6144)))
        keep[:]=w.reliable(q,block["conf"])
        self.excluded+=q.size-int(np.count_nonzero(keep))
        self.rows=rows


class _Still(native.Decoder):
    prefix_type=_Prefix

    def __init__(self,profile,*,timeout):
        super().__init__(profile,timeout=timeout)
        self.work=Counter()
        self._prefix=None

    def _start(self,seq,count,stamp,now):
        started=super()._start(seq,count,stamp,now)
        if started:
            self._prefix=self.prefix_type() if stamp[-1] and count==w.STILL else None
        return started

    def _abort(self,reason):
        self._prefix=None
        return super()._abort(reason)

    def _finish(self,now):
        try:
            # This retains the reference CRC check over ALL reconstructed
            # bytes and its error precedence. No provisional results escape.
            return super()._finish(now)
        finally:
            self._prefix=None

    def batch(self,buffer,n,start_index=0):
        frames=super().batch(buffer,n,start_index)
        prefix=self._prefix
        if prefix is not None and self.active is not None:
            # Both replacement and duplicate packets go through wire.Decoder.
            # Once verified, a byte cannot be overwritten in this generation.
            count=w.STILL-self.left
            begin=prefix.rows*PACKETS_PER_ROW
            if count<begin or self.seen.find(b"\0",begin,count)!=-1:
                # A visible hole may close out of order. Let the normal
                # whole-frame routine own the rest of this generation.
                self.work["fallback_gap"]+=1
                self._prefix=None
            elif count//PACKETS_PER_ROW>=prefix.rows+8:
                prefix.advance(self.data,count//PACKETS_PER_ROW)
                self.work["chunks"]+=1
        return frames

    def _restore(self,full,invalid,excluded):
        # Reached from Decoder._finish only after frame CRC success. An
        # untouched stream and any fallback use the original native routine.
        prefix=self._prefix
        if (not full or prefix is None or not prefix.rows or self.left or
                self.active is None or len(self.data)!=w.STILL*w.PAYLOAD):
            self.work["native"]+=1
            return super()._restore(full,invalid,excluded)
        old=prefix.rows
        body=bytes(self.data)
        prefix.advance(body,w.HEIGHT)
        if prefix.illegal:
            raise ValueError("illegal_code")
        if (prefix.invalid,prefix.excluded)!=(invalid,excluded):
            raise ValueError("point_count")
        pixels=np.frombuffer(body,w.DTYPE).reshape(w.HEIGHT,w.WIDTH)
        prefix.keep.flags.writeable=False
        self.work["staged"]+=1
        self.work["rows_before_tail"]+=old
        self.work["rows_at_tail"]+=w.HEIGHT-old
        return pixels["disp_q"],pixels["conf"],prefix.keep,pixels["left"],pixels


class StagedDuplex(BatchedDuplex):
    """Use after ingress.build(). Native queue and LIVE behavior unchanged."""
    decoder_type=_Still

    def __init__(self,profile):
        super().__init__(profile)
        self.still=self.decoder_type(profile,timeout=self.still.timeout)

    @property
    def staged(self):
        return dict(self.still.work)
