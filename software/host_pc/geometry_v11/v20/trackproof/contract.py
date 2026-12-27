"""Admission for exactly eight native OHX1 frames and three following LIVE frames.

Nothing here can confer physical status on a diagnostic camera. Only the already
checked ExpressDuplex supplies the 8 complete frames and control acknowledgements.
"""
from dataclasses import dataclass, replace
from hashlib import sha256
import json
from math import isfinite
from types import MappingProxyType
from zlib import crc32

import numpy as np

from .. import wire as w
from ..calibration.observations import PERIODS

NATIVE = (w.HEIGHT, w.WIDTH)
PERIOD = PERIODS[2]  # 27 MHz clock, 720p MODE2
FIELDS = ("seq", "tick", "dt", "line_l", "line_r", "segment", "invalid", "excluded", "commit_ticks")


def need(test, why):
    if not test:
        raise ValueError(why)


def digest(obj):
    return sha256(json.dumps(obj, sort_keys=True, allow_nan=False,
                             separators=(",",":")).encode("utf8")).hexdigest()


@dataclass(frozen=True, slots=True)
class Mark:
    profile: w.Profile
    seq: int
    tick: int
    dt: int
    line_l: int
    line_r: int
    segment: int
    invalid: int
    excluded: int
    commit_ticks: int
    crc: int
    first_s: float
    complete_s: float


def _meta(f):
    need(type(f.profile) is w.Profile and all(type(getattr(f,k)) is int for k in (*FIELDS,"crc"))
         and 0 <= f.seq <= w.MASK32 and 0 <= f.tick <= w.MASK64
         and 0 <= f.crc <= w.MASK32 and 0 <= f.invalid <= f.excluded <= w.COUNT
         and 0 < f.commit_ticks <= w.MASK32 and f.segment >= 0, "invalid_stamp")
    need(isfinite(f.first_s) and isfinite(f.complete_s)
         and 0 <= f.first_s <= f.complete_s, "host_clock")
    need(abs(f.line_l-f.line_r) <= 4 and abs(f.dt) <= min(f.line_l,f.line_r)
         and all(abs(750*v/PERIOD - 1.) <= .006 for v in (f.line_l,f.line_r)), "sensor_clock")


def _planes(f, readonly=True):
    need(type(f) is w.Frame,"wire_frame_required")
    for a,t in ((f.q,"<u2"),(f.conf,"u1"),(f.trusted,"?"),(f.preview,"u1")):
        need(type(a) is np.ndarray and a.shape == NATIVE and a.dtype == t
             and (f.full or a.flags.c_contiguous) and (not readonly or not a.flags.writeable),
             "native_plane")
    if f.full:
        p = f.pixels
        need(type(p) is np.ndarray and p.shape == NATIVE and p.dtype == w.DTYPE
             and p.flags.c_contiguous and (not readonly or not p.flags.writeable),"native_layout")


def mark(f):
    """Constant work. Call on a LIVE already checked by the bound decoder."""
    _planes(f)
    need(not f.full,"live_required")
    _meta(f)
    need(f.complete_s-f.first_s <= .12,"live_expired")
    return Mark(f.profile, *(getattr(f,k) for k in FIELDS), f.crc, f.first_s, f.complete_s)


def _freeze(a):
    # A non-writeable numpy view may still have a writeable owner, e.g.
    # after multiprocessing unpickles it. Freeze the actual byte storage.
    base = a
    while isinstance(base,np.ndarray):
        base = base.base
    if type(base) is bytes and not a.flags.writeable:
        return a
    return np.frombuffer(a.tobytes(),a.dtype).reshape(NATIVE)


def _same(a,b):
    # Shape, element type, data address and strides specify the same
    # storage exactly. Detached or pickled data still needs a byte check.
    return (a.shape==b.shape and a.dtype==b.dtype and a.strides==b.strides
            and a.ctypes.data==b.ctypes.data) or np.array_equal(a,b)


def reopen(f):
    """Restore read-only storage after transport, without fixing any values.

    Every duplicate plane is checked against the seven-byte image. Book.add
    then repeats the integrity checks. This is never a source of new pixels.
    """
    _planes(f, readonly=False)
    if not f.full:
        return replace(f,q=_freeze(f.q),conf=_freeze(f.conf),trusted=_freeze(f.trusted),
                       preview=_freeze(f.preview))
    p = _freeze(f.pixels)
    need(all(_same(p[k],a) for k,a in
             (("disp_q",f.q),("conf",f.conf),("left",f.preview))),"spliced_history_plane")
    return replace(f,q=p["disp_q"],conf=p["conf"],trusted=_freeze(f.trusted),
                   preview=p["left"],pixels=p)


def live_crc(f):
    """Repack just the original 20-bit fields, with invalid 0xffff -> 6144."""
    q = f.q.copy()
    q[q==65535] = 6144
    c = f.conf.astype(np.uint16)
    q |= ((c & 2)<<12) | ((c & 16)<<10) | ((c & 128)<<8)
    data = np.empty(w.COUNT//2,w.PAIR)
    data["words"] = q.reshape(-1,2)
    pix = f.preview.reshape(-1,2)
    data["display"] = (pix[:,0] >> 4) | (pix[:,1] & 0xf0)
    return crc32(data)


def validate_planes(f):
    _planes(f)
    q = f.q
    valid = (q > 0) & (q < 6144)
    need(not np.any((q >= 6144) & (q != 65535)),"illegal_code")
    need(w.COUNT-np.count_nonzero(valid) == f.invalid and
         w.COUNT-np.count_nonzero(f.trusted) == f.excluded and
         np.array_equal(f.trusted,w.reliable(q,f.conf)),"confidence_or_count")
    if not f.full:
        need(not np.any(f.conf & (255^w.CONF_LIVE)),"non_live_flags")
        need(np.array_equal(f.preview & 15, f.preview >> 4), "non_live_luma")
        need(live_crc(f) == f.crc, "live_crc")


def next_stamp(a,b, *, adjacent=True):
    gap = w.forward(a.seq,b.seq)
    ticks = w.forward(a.tick,b.tick,w.MASK64)
    need(a.segment == b.segment and gap and (not adjacent or gap == 1),"live_gap_or_segment")
    need(abs(ticks/(gap*PERIOD)-1.)<=.006, "exposure_clock")
    need(b.complete_s > a.complete_s and b.first_s >= a.complete_s
         and (not adjacent or b.complete_s-a.complete_s <= .12), "backward_or_expired")



@dataclass(frozen=True)
class Visit:
    images: tuple
    stamps: tuple
    original: tuple
    generation: int
    released_s: float
    evidence: dict


def check_record(record, stamps, burst):
    need(type(record) is dict and record.get("join")=={"live":8,"matched":8,"complete":1},
         "missing_ohx1_join")
    generation = record["generation"]
    need(type(generation) is int and 1 <= generation <= w.MASK32
         and type(record["fence"]) is int and 0<=record["fence"]<=w.MASK32
         and w.forward(record["fence"],stamps[0].seq)==1
         and record["first"]==stamps[0].seq and record["last"]==stamps[7].seq
         and record["crc"]==[f.crc for f in burst], "wrong_ohx1_record")
    arm,first,end,seal,decoded,released = [record[k] for k in
        ("arm_s","first_packet_s","wire_end_s","seal_s","decoded_s","released_s")]
    need(0 <= arm <= stamps[0].first_s <= stamps[7].complete_s <= first <= end <= seal <= decoded
         <= burst[0].complete_s <= released
         and 0 <= stamps[0].complete_s-arm <= .12 and decoded-arm < 4.
         and released-arm < 10. and first==min(f.first_s for f in burst)
         and released==burst[-1].complete_s and stamps[-1].complete_s<=seal,
         "history_chronology")
    ends = record["observed_end_s"]
    need(len(ends)==8 and max(ends)==end and
         all(f.first_s<=t<=end for f,t in zip(burst,ends,strict=True))
         and all(a.complete_s<=b.complete_s for a,b in zip(burst,burst[1:])),
         "history_delivery")
    return generation


def bind(profile, burst, witness, tail, record, prior, *, packed=False):
    """Validate a new stop and return read-only frame fields. Never pads a LIVE."""
    need(type(packed) is bool,"invalid_scan_mode")
    burst,witness,tail = tuple(burst),tuple(witness),tuple(tail)
    need((len(burst),len(witness),len(tail))==(8,8,3),"need_8_joined_and_3_live")
    need(all(type(f) is w.Frame and f.full for f in burst)
         and all(type(a) is Mark for a in witness),"history_or_witness_required")
    stamps = witness+tuple(mark(f) for f in tail)
    for a in stamps:
        _meta(a)
        need(a.profile==profile and a.complete_s-a.first_s<=.12,"changed_profile_or_stale")
    for a,b in zip(stamps,stamps[1:]):
        next_stamp(a,b)
    for f,a in zip(burst,witness,strict=True):
        _meta(f)
        need(f.profile == profile and all(getattr(f,k)==getattr(a,k) for k in FIELDS),
             "spliced_exposure")
    generation = check_record(record,stamps,burst)
    if prior:
        prev=prior[-1]
        next_stamp(prev.stamps[-1],stamps[0],adjacent=False)
        need(generation==prev.generation+1 and record["arm_s"]>=prev.released_s,
             "mixed_generations")
        need(record["released_s"]-prior[0].stamps[0].first_s<=180.,"expired_series")
    all_stamps=stamps+tuple(m for v in prior for m in v.stamps)
    need(len({m.crc for m in all_stamps}) == len(all_stamps), "duplicate_live")
    original=[]
    fields=[]
    for f,a in zip(burst,witness,strict=True):
        _planes(f)
        f=reopen(f)
        need(crc32(f.pixels)==f.crc,"full_frame_crc")
        if packed:
            from .packed import checked_eyes
            photos = checked_eyes(f,a.crc)
        else:
            validate_planes(f)
            need(live_crc(f)==a.crc,"wrong_live_crc")
            photos = (np.ascontiguousarray(f.pixels[k]) for k in ("raw_left","raw_right"))
        for pixels in photos:
            # Preserve the original turnset raw-eye CRC guard and independently
            # test byte identity. Neither hash is an identity credential.
            original.append((crc32(pixels),sha256(pixels).digest()))
        del photos,pixels
        fields.append(f.pixels)
    eyes=tuple(original)+tuple(k for v in prior for k in v.original)
    need(all(len(set(column))==len(eyes) for column in zip(*eyes,strict=True)),
         "duplicate_native_eye")
    for f in tail:
        frozen=reopen(f)
        validate_planes(frozen)
        # No raw/rectified image or invented confidence plane for these
        # witnesses. upright.window.verify accepts a two-field mapping.
        fields.append(MappingProxyType({"disp_q":frozen.q,"conf":frozen.conf}))
    proof=dict(generation=generation,segment=stamps[0].segment,
               seq=[m.seq for m in stamps],ticks=[m.tick for m in stamps],
               dt=[m.dt for m in stamps],lines=[[m.line_l,m.line_r] for m in stamps],
               commit_ticks=[m.commit_ticks for m in stamps],
               live_crc=[m.crc for m in stamps],native_crc=[m.crc for m in burst],
               live_s=[[m.first_s,m.complete_s] for m in stamps],
               released_s=record["released_s"],seal_s=record["seal_s"],record_sha=digest(record),
               holdout="LIVE_Q6_CONF_0x92",independent_native_eyes=16,
               holdout_raw_present=False,independent_live_crc=11)
    return Visit(tuple(fields),stamps,tuple(original),generation,record["released_s"],proof)
