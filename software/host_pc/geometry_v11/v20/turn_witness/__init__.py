"""LIVE-only continuity screen for a fixed camera and a fixed turn centre.

Use on one ordered worker. report() may run on another thread. No geometry
or physical release flag is modified by this optional negative test.
"""
from collections import OrderedDict
from hashlib import sha256
from struct import Struct
from threading import Lock
from types import MappingProxyType
import math
from zlib import crc32

import cv2
import numpy as np

from .. import hd_probe, wire
from . import scene, flow, rigidity
from .scene import Lost, need

__all__=["Track"]
FLAGS=dict(identity_verified=False,metric_authorized=False,accuracy_verified=False,
           diagnostic_only=True,current=False,requires_external_witness=True)
ERRORS=(ValueError,TypeError,OverflowError,KeyError,IndexError,AttributeError,
        FloatingPointError,np.linalg.LinAlgError,cv2.error)
HISTORY=2048
TOKEN=Struct(">II")
# Replication of a 4-bit LIVE sample yields exactly 0, 17, ..., 255.
_INVALID_LUMA=np.arange(256,dtype=np.uint8)%17
_INVALID_LUMA.flags.writeable=False


def _reason(error):
    return str(error)[:96] or "invalid_observation"


def _refused(reason,**detail):
    return dict(FLAGS,compatible=False,additional_veto=True,reason=reason,**detail)


def _decode(preview,q,conf,low4):
    for image,dtype in ((preview,"u1"),(q,"<u2"),(conf,"u1")):
        need(isinstance(image,np.ndarray) and image.dtype==dtype
             and image.shape==(scene.H,scene.W),"wrong_native_raster")
    # One scratch plane per call. Do not change the shared, read-only LIVE
    # arrays or retain the scratch with the trajectory. Check every pixel.
    scratch=np.empty(preview.shape,np.uint8)
    if low4:
        need(preview.max()<=15,"not_packed_luma")
        preview=preview*17
    else:
        need(not cv2.countNonZero(cv2.LUT(preview,_INVALID_LUMA,scratch)),"not_live_luma")
    need(not cv2.countNonZero(cv2.bitwise_and(conf,255^wire.CONF_LIVE,scratch)),
         "not_live_flags")
    # inRange includes both bounds. Zero and the 0xffff sentinel stay legal.
    need(not cv2.countNonZero(cv2.inRange(q,6144,65534,scratch)),"illegal_disparity")
    return preview


def _select(frames,spans):
    need(len(spans)==3,"three_stops_required")
    keys=tuple(frames)
    segments=[]
    for pair in spans:
        if type(pair) is int:
            # A single ID denotes the last exposure of a complete 8+3 stop.
            first=(pair-10)&wire.MASK32
            last=pair
        else:
            need(type(pair) in (tuple,list) and len(pair)==2,"wrong_stop_range")
            first,last=pair
            need(type(first) is int and type(last) is int and
                 wire.forward(first,last)==10,"need_eleven_per_stop")
        need(first in frames and last in frames,"stop_not_observed")
        lo,hi=keys.index(first),keys.index(last)
        need(hi>lo and (not segments or lo>segments[-1][1]),"overlapping_stops")
        segments.append((lo,hi))
    ordered=tuple(frames.values())
    interval=ordered[segments[0][0]:segments[-1][1]+1]
    for step in interval:
        if type(step) is str:
            raise Lost(step)
    need(all(s.chain==interval[0].chain for s in interval),"broken_visibility")
    stops=[rigidity.stop(ordered[lo:hi+1]) for lo,hi in segments]
    return ordered,segments,stops


def _bind(ordered,ranges,stops,ledger,source):
    # Bind the trace to decoded LIVE payloads. Offline CRC order differs
    # from the wire order and deliberately uses a separate domain prefix.
    digest=sha256(b"turn_witness.v1\0"+source.encode("ascii")+b"\0")
    span=ordered[ranges[0][0]:ranges[-1][1]+1]
    for s in span:
        digest.update(TOKEN.pack(s.seq,ledger[s.seq]))
    proofs=[]
    for (lo,hi),s in zip(ranges,stops,strict=True):
        proofs.append(dict(first=s.first,last=s.last,region_xyxy=s.box,
                           stereo_anchors=len(s.ids),
                           payload_crc32=[ledger[o.seq] for o in ordered[lo:hi+1]]))
    return dict(trace_sha256=digest.hexdigest(),stops=proofs,
                textured_floor_frames=sum(s.support_tracks>=flow.MIN_TRACKS for s in span))


class Track:
    """One contiguous decoded LIVE stream. A terminal cut needs a fresh Track."""

    def __init__(self,cam):
        self.cam=MappingProxyType(hd_probe.camera(cam,require_hd=True))
        self._guard=Lock()
        self._book=OrderedDict()
        self._serial=1
        self._chain=0
        self._steady=0
        self._anchor=self._plane=self._prev=self._frame=None
        self._source=self._clock=self._last_id=None
        self._reason=None
        self._ledger={}

    def _close(self,reason):
        self._reason=self._reason or reason or "cancelled"
        self._anchor=self._prev=self._frame=self._plane=None
        self._book.clear()
        self._ledger.clear()

    def cut(self,reason):
        with self._guard:
            self._close(_reason(reason))

    def _not_visible(self,seq,reason):
        return dict(FLAGS,seq=seq,visible=False,stable=False,stable_count=0,
                    linked=0,tracks=0,stereo_links=0,reason=reason,chain=None,
                    terminal=self._reason is not None)

    def observe(self,frame):
        """Only use a wire.Frame already accepted by the LIVE protocol decoder."""
        with self._guard:
            try:
                w=frame
                need(type(w) is wire.Frame and type(w.profile) is wire.Profile and not w.full,
                     "decoded_live_required")
                need(type(w.crc) is int and 0<=w.crc<=wire.MASK32 and
                     type(w.segment) is int and w.segment>=0 and
                     all(not p.flags.writeable for p in (w.preview,w.q,w.conf)),
                     "unverified_live")
                need(0<=w.invalid<=w.excluded<=wire.COUNT and w.commit_ticks>0 and
                     0<=w.tick<=wire.MASK64 and min(w.line_l,w.line_r)>=max(16,abs(w.dt))
                     and abs(w.line_l-w.line_r)<=4,"invalid_exposure")
                need(math.isfinite(w.first_s) and math.isfinite(w.complete_s) and
                     0<=w.complete_s-w.first_s<=.12,"expired_live")
                if self._clock:
                    previous,last_s=self._clock
                    need(600000<=wire.forward(previous,w.tick,wire.MASK64)<=710526
                         and last_s<=w.first_s and 0<w.complete_s-last_s<=.12,"cut_clock")
                self._clock=(w.tick,w.complete_s)
                return self._push(("wire",w.profile,w.segment),w.seq,w.preview,w.q,w.conf,
                                  False,w.crc)
            except ERRORS as exc:
                self._close(_reason(exc))
                return self._not_visible(self._last_id,self._reason)

    def feed(self,seq,preview,q,conf,*,low4=False):
        """Offline pixels only. low4=True means a uint8 containing one 0..15 per pixel."""
        with self._guard:
            try:
                return self._push(("offline",low4),seq,preview,q,conf,low4,None)
            except ERRORS as exc:
                self._close(_reason(exc))
                return self._not_visible(self._last_id,self._reason)

    def _push(self,source,seq,preview,q,conf,low4,crc):
        if self._reason:
            return self._not_visible(seq,self._reason)
        need(type(seq) is int and 0<=seq<=wire.MASK32 and type(low4) is bool,"bad_id")
        need(self._source is None or source==self._source,"source_changed")
        need(self._last_id is None or wire.forward(self._last_id,seq)==1,"gap_or_replay")
        preview=_decode(preview,q,conf,low4)
        if crc is None:
            crc=0
            for plane in (preview,q,conf):
                crc=crc32(np.ascontiguousarray(plane),crc)
        need(crc not in self._ledger.values(),"repeated_exposure")
        self._source=source
        self._last_id=seq
        self._ledger[seq]=crc
        if len(self._book)==HISTORY:
            key,_=self._book.popitem(last=False)
            del self._ledger[key]
        try:
            self._plane,d,valid=scene.support(q,conf,self.cam,self._plane)
            region=scene.foreground(self._plane,d,valid)
            small=cv2.resize(preview,(scene.W//2,scene.H//2),interpolation=cv2.INTER_AREA)
            if self._prev is None:
                self._chain+=1
                self._anchor=flow.reference(small,self._plane,d)
            anchors=flow.camera_guard(self._anchor,small,self._plane,d)
            step,self._serial=flow.update(seq,self._chain,self._serial,self._plane,region,
                                          small,q,conf,self.cam,anchors,self._prev,self._frame)
        except Lost as exc:
            reason=_reason(exc)
            if reason=="floor_lost":
                self._plane=None
            self._anchor=self._prev=self._frame=None
            self._steady=0
            self._book[seq]=reason
            return self._not_visible(seq,reason)
        self._book[seq]=step
        self._frame=small
        self._prev=step
        self._steady=self._steady+1 if step.stable else 0
        return dict(FLAGS,seq=seq,visible=True,stable=step.stable,stable_count=self._steady,
                    tracks=len(step.ids),linked=step.linked,stereo_links=step.coherent,
                    median_motion_px=round(step.motion,3),support_samples=step.support,
                    chain=step.chain,support_tracks=step.support_tracks,
                    reason="ok" if step.linked else "new_tracks",terminal=False)

    def report(self,spans):
        """Three inclusive (first,last) 8+3 ranges, or three stable end IDs.

        A successful check can only describe the requested history. Callers
        must verify current data and operator identity independently.
        """
        with self._guard:
            if self._reason:
                return _refused(self._reason)
            records=self._book.copy()
            ledger=self._ledger.copy()
            source=self._source
        evidence=[]
        try:
            ordered,ranges,stops=_select(records,spans)
            fit=[]
            for k in range(2):
                series=ordered[ranges[k][1]:ranges[k+1][1]+1]
                trial=rigidity.bridge(series,stops[k],stops[k+1],self.cam)
                evidence.append(trial[0])
                fit.append(trial)
            need(abs(sum(z["turn_deg"] for z in evidence))>=15.,"revisited_stop")
            both=rigidity.together(*fit)
            binding=_bind(ordered,ranges,stops,ledger,source[0])
            request=[(s.first,s.last) for s in stops]
            with self._guard:
                if self._reason:
                    return _refused(self._reason)
                need(stops[0].first in self._book,"expired_stops")
                active=self._prev is not None and self._prev.chain==records[stops[-1].last].chain
            return dict(FLAGS,compatible=True,additional_veto=False,
                        reason="consistent_visible_motion_only",bridges=evidence,
                        request=request,frames=ranges[-1][1]-ranges[0][0]+1,
                        source=source[0],chain_still_observed=active,**both,**binding)
        except ERRORS as exc:
            return _refused(_reason(exc),bridges=evidence)
