"""Read-only view of already accepted geometry. Never assigns calibration."""
from dataclasses import dataclass, fields
from functools import cached_property

import numpy as np

from ... import measure
from ...joint import lines
from ...optics.projective import Pose
from ...panels import need
from ...quality import repeat_projection
from .. import association, wire
from ..hd_probe import camera
from . import snapshot
from .merge import _fingerprint


def _locked(a):
    """Immutable byte ownership even if a caller tries setflags(write=True)."""
    a=np.asarray(a)
    owner=a
    while isinstance(owner,np.ndarray):
        owner=owner.base
    if type(owner) is bytes and not a.flags.writeable:
        return a
    return np.frombuffer(a.tobytes(),a.dtype).reshape(a.shape)


@dataclass(frozen=True,eq=False)
class Projection:
    name: str
    corners_mm: np.ndarray
    uv_left: np.ndarray
    uv_right: np.ndarray
    measured_corners_mm: np.ndarray
    measured_uv_left: np.ndarray
    measured_uv_right: np.ndarray
    measured_dims_mm: tuple
    movement_px: float


def _one(tag,box,size,cam,expected):
    # Exactly the accepted repeat_projection.movement construction: the
    # two jointly visible faces are anchored, hidden faces may change.
    old=np.asarray(box["corners"],float)
    pose=Pose.read(old,cam)
    order=[1,2,0] if pose.side[1]>=pose.side[2] else [2,1,0]
    measured=measure.geometry(box["dims"],old,cam,box["xyz"])
    front=lines.facing(old,cam)
    anchor=np.where(front[0],0.,np.where(front[1],1.,.5))
    change=np.asarray(size)[np.argsort(order)]-pose.side
    candidate=old+((lines.COEFFICIENTS-anchor)*change)@pose.axes
    shown=measure.geometry(size,candidate,cam)
    motion=float(np.max(np.linalg.norm(lines.projection(candidate,cam)-
                                        lines.projection(old,cam),axis=-1)))
    need(np.array_equal(front,lines.facing(candidate,cam))
         and motion<=repeat_projection.MAX_MOVE_PX and abs(motion-expected)<1.e-7,
         "projection_not_approved")
    return Projection(tag,_locked(candidate),_locked(shown["left"]),_locked(shown["right"]),
                      _locked(old),_locked(measured["left"]),_locked(measured["right"]),
                      tuple(measured["dims"]),motion)


def project_views(matrix,decision,cam):
    """Three selected historical poses. UV coordinates are absolute rectified pixels.

    matrix is exactly the three dictionaries supplied to association.resolve.
    decision is that call's returned joint result, not a per-view estimate.
    The caller must not project these old poses onto an unrelated live frame.
    """
    cam=camera(cam,require_hd=True)
    need(isinstance(decision,dict) and decision.get("compatible") is True and
         decision.get("repeat_only") is True and decision.get("diagnostic_only") is True and
         decision.get("accuracy_verified") is False,"unconfirmed_projection")
    checked=association.resolve(matrix,cam,confirmed=True,fixed=decision["fixed"])
    need(checked==decision,"wrong_joint_decision")
    return tuple(_one(tag,row[tag],checked["dims"],cam,expected)
                 for row,tag,expected in zip(matrix,checked["visits"],
                     checked["projection"]["movement_px"],strict=True))


@dataclass(frozen=True,eq=False)
class View(Projection):
    first: int
    last: int
    confirmed_on: int
    source_tick: int
    raw_left: np.ndarray
    raw_right: np.ndarray
    left: np.ndarray
    right: np.ndarray
    q6: np.ndarray
    trusted: np.ndarray
    points: np.ndarray


@dataclass(frozen=True,eq=False)
class Evidence:
    dims_mm: tuple
    volume_cm3: float
    views: tuple
    profile: wire.Profile
    series: int
    repeat_only: bool=True
    accuracy_verified: bool=False


@dataclass(frozen=True,eq=False)
class LiveView:
    seq: int
    tick: int
    profile: wire.Profile
    q6: np.ndarray
    trusted: np.ndarray
    gray4x17: np.ndarray
    points: np.ndarray
    confirmed: bool
    calibrated: bool
    source: str
    complete_s: float


@dataclass(frozen=True,eq=False)
class _Live:
    frame: wire.Frame
    header: dict
    body: bytes
    source: str
    calibrated: bool

    @cached_property
    def value(self):
        f=self.frame
        cloud=np.frombuffer(self.body,snapshot.POINT,offset=snapshot.XYZ)
        return LiveView(f.seq,f.tick,f.profile,_locked(f.q),_locked(f.trusted),
                        _locked(f.preview),cloud,self.header["model"]["compatible"],
                        self.calibrated,self.source,f.complete_s)


@dataclass(frozen=True)
class _Exposure:
    still: wire.Frame
    confirmed_on: int
    confirmed_tick: int


@dataclass(frozen=True,eq=False)
class _Group:
    """Private data pinned to a verified snapshot, materialized off the RX thread."""
    ticket: object
    matrix: tuple
    decision: dict
    exposures: tuple
    camera: dict

    @cached_property
    def value(self):
        token=self.ticket
        need(len(self.exposures)==len(token.source)==3 and
             token.matrix_hash==_fingerprint(self.matrix,self.camera),"incomplete_burst_set")
        checked=project_views(self.matrix,self.decision,self.camera)
        previous=None
        out=[]
        for projection,src,keys in zip(checked,self.exposures,token.source,strict=True):
            f=src.still
            first,last,tick=keys
            need(type(f) is wire.Frame and f.full and f.profile==token.profile and
                 (f.seq,f.tick)==(last,tick) and wire.forward(first,last)==7 and
                 wire.forward(last,src.confirmed_on)>0 and
                 wire.forward(tick,src.confirmed_tick,wire.MASK64)>0,"unrelated_exposure")
            if previous:
                need(wire.forward(previous.confirmed_on,first)>0 and
                     wire.forward(previous.confirmed_tick,tick,wire.MASK64)>0,"exposure_reuse")
            previous=src
            p=_locked(f.pixels)
            need(p.shape==(wire.HEIGHT,wire.WIDTH) and p.dtype==wire.DTYPE and
                 wire.crc32(p)==f.crc,"changed_still")
            mask=_locked(f.trusted)
            q=p["disp_q"]
            gray=p["left"]
            need(mask.dtype==np.bool_ and np.array_equal(mask,wire.reliable(q,p["conf"])),
                 "changed_trust")
            cloud=snapshot._project(*(a[snapshot.OFFSET::snapshot.STEP,
                            snapshot.OFFSET::snapshot.STEP].ravel() for a in (q,mask,gray)),self.camera)
            out.append(View(*(getattr(projection,k.name) for k in fields(Projection)),
                        first,last,src.confirmed_on,tick,p["raw_left"],p["raw_right"],
                        gray,p["right"],q,mask,np.frombuffer(cloud,snapshot.POINT)))
        need((previous.confirmed_on,previous.confirmed_tick)==token.last_live,"wrong_final_proof")
        return Evidence(tuple(self.decision["dims"]),float(self.decision["volume_cm3"]),
                        tuple(out),token.profile,token.run)
