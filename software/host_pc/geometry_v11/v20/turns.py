"""Record disjoint, current-confirmed HD measurements of a declared object.

The operator keeps one upright object and one camera setup. An angle cue is
a suggestion only. A turn is accepted from the new observations, never from
the cue, marker distance, user measurements or elapsed time. Numbers only.
"""
from dataclasses import dataclass
import math

from ..panels import need
from ..quality import replicate
from . import multiview as mv, wire
from .hd_probe import camera


@dataclass(frozen=True)
class Entry:
    first: int
    last: int
    last_tick: int
    corners: tuple
    observed: replicate.Measurement


class Turns:
    """Continuity belongs to the carrier stream; replay order is independent.

    Arm after the latest observed LIVE. Groups already being replayed at
    that point cannot be claimed as new. The eight source exposures must
    lie strictly between the request fence and a later corroborating LIVE.
    """
    def __init__(self, profile, cam, *, confirmed, current, segment, period):
        need(confirmed is True, "confirm_same_box")
        need(type(profile) is wire.Profile, "calibrated_profile_required")
        self.profile = profile
        self.cam = camera(cam,require_hd=True)
        self.segment = segment
        self.period = tuple(period)
        self.items = ()
        self.last_view = None
        self.count = 0
        self.attempted = None
        self.fence = current.seq,current.tick
        self.until = current.complete_s + 180.
        self.check(current,segment)

    def check(self, current, segment):
        need(isinstance(current,wire.Frame) and not current.full and
             current.profile == self.profile and segment==self.segment, "different_profile")
        need(math.isfinite(current.complete_s) and self.until-180.001<=current.complete_s<=self.until,
             "expired_series")

    def validate(self, result, current):
        need(result.segment==self.segment and result.box is not None and
             result.audit.get("visibility")=="checked" and result.audit.get("reason")=="ok"
             and result.audit.get("used_reference") is False
             and result.audit.get("accuracy_verified") is False, "unverified_endpoint")
        last_index = wire.forward(self.fence[0],result.last)
        gap = wire.forward(result.last,current.seq)
        need(wire.forward(result.first,result.last)==7 and last_index>=8 and gap>0,
             "exposure_reuse")
        for count,a,b in ((last_index,self.fence[1],result.end_tick),
                          (gap,result.end_tick,current.tick)):
            need(self.period[0]*count <= wire.forward(a,b,wire.MASK64) <= self.period[1]*count,
                 "invalid_capture_interval")
        item = replicate.Measurement.read(result.box,self.cam)
        mv.novelty([v.observed for v in self.items],item)
        corners = tuple(tuple(float(x) for x in p) for p in result.box["corners"])
        return Entry(result.first,result.last,result.end_tick,corners,item)

    def observe(self, current, segment, result, ok):
        self.check(current,segment)
        need(len(self.items)<3,"completed")
        # Three successive corroborating live reports, never evidence from
        # the replay itself. A gap/clear resets the local confirmation.
        if not ok or result is None:
            self.count=0
            self.last_view=None
            return
        key=(result.last,result.end_tick)
        if key==self.attempted:
            return
        prev=self.last_view
        self.last_view=(key,current.seq,current.tick)
        self.count=(self.count+1 if prev and prev[0]==key and
                    wire.forward(prev[1],current.seq)==1 and
                    self.period[0]<=wire.forward(prev[2],current.tick,wire.MASK64)<=self.period[1]
                    else 1)
        if self.count<3:
            return
        self.attempted=key
        visit=self.validate(result,current)
        items=(*self.items,visit)
        all_views=[v.observed for v in items]
        out=dict(total=len(items), mm=[list(o.spans) for o in all_views],
                 frames=[[v.first,v.last] for v in items],
                 bearings=[mv.bearing(o) for o in all_views],
                 confirmed_on=current.seq,repeat_only=True,accuracy_verified=False)
        if len(items)==3:
            out["summary"]=mv.summarize(all_views,[v.corners for v in items],self.cam)
        else:
            out["next_view"]=mv.plan(visit.corners,self.cam,all_views)
        self.items=items
        self.fence=current.seq,current.tick
        return out
