"""Three user-confirmed, upright, static observations from a single physical stream.

A Series holds numbers only. Never keep the images here or use the summary as
a box, as a stream frame or for alert generation.
"""
from dataclasses import dataclass
import math
import secrets
from udp_contest_v9 import CLOCK
from . import cadence
from ..panels import need
from ..quality import replicate, repeat_projection, pose_advice


def tick_span(a,b):
    return (int(b["tick"])-int(a["tick"]))&0xffffffffffffffff


@dataclass(frozen=True)
class Visit:
    first: dict
    last: dict
    generation: int
    key: tuple
    shape: replicate.Measurement
    corners: tuple = ()

    @classmethod
    def from_report(cls,r,gen):
        need(r.get("origin")=="inspection" and r["live"] is False and
             r.get("mode")=="measure" and r.get("outcome")=="solid" and
             r.get("rx_generation")==gen,"static_measurement_required")
        audit=r["evidence"]
        need(audit["route"]=="review" and audit["used_reference"] is False and
             audit["visibility"]=="checked" and not r["box"].get("fresh"),"only_six_planes")
        motion = r.get("motion")
        if motion is not None:
            need(type(motion) in (int, float) and math.isfinite(motion) and motion >= 0.,
                 "invalid_motion")
        policy = audit.get("support_policy")
        if policy is not None or (motion is not None and motion > 1.):
            # Only a fresh, measured-floor E99 record may use the local
            # two-wall proof. Other acquisition modes remain globally still.
            need(r.get("capture_class") == 42 and r["frame"]["epoch"] == 99
                 and motion is not None and audit.get("motion") == motion
                 and audit.get("combined") == "ok" and audit.get("solver") == "v19_refine"
                 and audit.get("floor_observed") is True and audit.get("source") == "measured_floor"
                 and isinstance(audit.get("perimeter"), dict) and audit["perimeter"].get("clear") is True,
                 "missing_stationary_support")
            if motion > 1.:
                need(policy == "two_walls" and audit.get("facets") == "ok"
                     and isinstance(audit.get("exterior"), (tuple, list))
                     and len(audit["exterior"]) == 2, "local_support_required")
            else:
                need(policy == "whole_frame"
                     and (audit.get("top") == "ok" or audit.get("facets") == "ok"),
                     "missing_stationary_support")
        frames=r["frames"]
        need(len(frames)==8 and frames[-1]==r["frame"],"wrong_observation")
        for x,y in zip(frames,frames[1:]):
            need(all(x[a]==y[a] for a in ("cal","epoch","generation")) and
                 (y["id"]-x["id"])&0xffffffff==1 and
                 cadence.interval(tick_span(x,y),1,cadence.rate_pair(x,y)),"discontinuity")
        cam=r["cam"]
        profile=tuple(cam[x] for x in ("fx","fy","cx","cy","baseline_mm","d_cx"))
        shape=replicate.Measurement.read(r["box"],cam)
        # Only keep 24 additional numbers until the user finishes this series.
        corners=()
        if (audit.get("solver")=="v19_refine" and r.get("capture_class")==42 and
                cadence.rate_pair(frames[0],frames[-1])==42):
            corners=tuple(tuple(map(float,v)) for v in r["box"]["corners"])
        return cls(dict(frames[0]),dict(frames[-1]),gen,profile,shape,corners)

    def after(self,prior):
        need(prior.key==self.key and prior.last["generation"]==self.first["generation"],
             "different_profile")
        cadence.disjoint(prior.last,self.last,prior.generation,self.generation)
        delta=(self.last["id"]-prior.last["id"])&0xffffffff
        kind=cadence.rate_pair(prior.last,self.first)
        gap=(self.first["id"]-prior.last["id"])&0xffffffff
        need(cadence.interval(tick_span(prior.last,self.first),gap,kind) and
             cadence.interval(tick_span(prior.last,self.last),delta,kind),"discontinuity")


@dataclass(frozen=True)
class Series:
    visits: tuple
    token: str
    until: float
    guided: bool = False
    target: object = None

    @classmethod
    def add(cls,previous,token,report,gen,now):
        require_more=token not in ("start","guided","aimed")
        if require_more:
            need(previous and previous.until>now and len(previous.visits)<replicate.COUNT and
                 isinstance(token,str) and token.isascii() and
                 secrets.compare_digest(token,previous.token),"expired_series")
        old=previous.visits if require_more else ()
        guided=previous.guided if require_more else token in ("guided","aimed")
        feedback=previous.target is not None if require_more else token=="aimed"
        visit=Visit.from_report(report,gen)
        for obs in old:
            visit.after(obs)
        if guided:
            from ..v20 import multiview
            need(bool(visit.corners),"guided_profile")
            multiview.novelty([v.shape for v in old],visit.shape)
        visits=(*old,visit)
        last=len(visits)==replicate.COUNT
        target=None
        if feedback:
            # Recheck the server's eight-frame result. The browser only has
            # the opaque series token, not the authority to select a target.
            from ..v20 import aimed
            aimed.check_view(visit.corners,report["cam"],visit.shape)
            if old:
                previous.target.check(old[-1].corners,visit.corners,visit.shape,report["cam"])
            if not last:
                target=aimed.plan(visit.corners,report["cam"],[v.shape for v in visits])
                need(target is not None,"aim_no_route")
        state=cls(visits,"" if last else secrets.token_hex(12),previous.until if old else now+180.,guided,target)
        receipt=dict(phase="recorded",total=len(visits),next=state.token,
                     remaining_s=max(0.,state.until-now),repeat_only=True,accuracy_verified=False,
                     frames=[v.last["id"] for v in visits],mm=[v.shape.spans for v in visits])
        if guided:
            receipt.update(guided=True,bearings=[multiview.bearing(v.shape) for v in visits])
            if feedback:
                receipt["feedback"]=True
            items = [v.shape for v in visits]
            if last:
                receipt["summary"]=multiview.summarize(items,[v.corners for v in visits],report["cam"])
                # New setup only. A height change invalidates the whole
                # previous series, and must never interrupt a turn.
                if receipt["summary"]["ok"]:
                    from ..v20 import roof_room
                    try:
                        receipt["next_setup"]=roof_room.survey(
                            [v.corners for v in visits],report["cam"])
                    except (ValueError,ArithmeticError):
                        pass
            elif feedback:
                receipt["next_view"]=target.receipt()
            else:
                # The first instruction must leave room for a new command
                # relative to wherever the operator actually stops.
                from ..v20 import tour
                receipt["next_view"]=tour.plan(visit.corners,report["cam"],items)
            # Bounded post-measurement calculation, never on the live receiver.
            # The existing novelty, projection and depth decisions stand.
            from ..v20 import vantage
            try:
                receipt["wall_coverage"]=[vantage.report(v.corners,report["cam"]) for v in visits]
            except (ValueError, ArithmeticError):
                receipt["wall_coverage"]=[]
        elif last:
            summary=replicate.compare([v.shape for v in visits])
            if summary["ok"] and all(v.corners for v in visits):
                summary["projection"]=repeat_projection.check(
                    [v.corners for v in visits],summary["median_mm"],report["cam"])
            receipt["summary"]=summary
        elif all(v.corners for v in visits):
            # Explicitly requested, already accepted static visits only.
            # No planning work in the receiver or per-frame tracker.
            receipt["next_view"]=pose_advice.suggest(
                visit.corners,report["cam"],[v.shape for v in visits])
        return (None if last else state),receipt
