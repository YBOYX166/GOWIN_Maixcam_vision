"""Optional two-hypothesis turn tracker. No fused camera pose or live XYZ."""
from dataclasses import dataclass

from .. import measure
from ..panels import need
from ..quality import replicate
from . import association, cascade, continuous, envelope, hd, turns, wire


@dataclass(frozen=True,eq=False)
class Candidate:
    name: str
    box: dict
    probe: object


def candidates(frames,cam):
    first, trace = continuous.reconstruct(frames,cam)
    options = {}
    if first is not None:
        options["primary"] = first
    original, audit = first, trace
    applicable = (trace.get("source")=="measured_floor" and trace.get("floor_observed") is True
                  and trace.get("reason") in ("ok","missing_views")
                  and trace.get("facets")!="single_plane_explains_corner")
    if applicable:
        other, info = envelope.reconstruct(frames,cam)
        if other is not None:
            options["independent"] = other
            if cascade.eligible(first,trace):
                original, audit = other, info
    if original is None:
        return original,audit,()
    verified = tuple(Candidate(tag,box,hd.prepare_q6(cam,box)) for tag,box in options.items())
    return original,dict(audit, experimental=True, hypotheses=list(options)),verified


def checked(item,cam):
    """Copy only measured numbers. No raw pixels, probes or score labels."""
    b=item.box
    g=measure.geometry(b["dims"],b["corners"],cam,b["xyz"])
    replicate.Measurement.read(b,cam)
    return dict(g,method=b["method"])


class JointTurns(turns.Turns):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.matrix=()
        self.common=set()

    def observe(self,current,segment,result,ok):
        self.check(current,segment)
        # No alternate hypothesis can override a missing carrier, primary
        # confirmation, invalid session or an old/unrelated frame.
        if not ok or result is None:
            self.common.clear()
            return super().observe(current,segment,result,False)
        need(result.options,"missing_confirmed_anchor")
        key=result.last,result.end_tick
        if key==self.attempted:
            return
        prev=self.last_view
        continuing=(prev and prev[0]==key and wire.forward(prev[1],current.seq)==1
                    and self.period[0]<=wire.forward(prev[2],current.tick,wire.MASK64)<=self.period[1])
        supported={o.name for o in result.options if o.box is result.box
                   or o.probe(current.q,current.trusted)["ok"]}
        self.common=(self.common & supported) if continuing else supported
        out=super().observe(current,segment,result,ok)
        if out is None:
            return
        current_set={o.name:checked(o,self.cam) for o in result.options if o.name in self.common}
        need(any(o.box is result.box and o.name in current_set for o in result.options),
             "missing_confirmed_anchor")
        self.matrix=(*self.matrix,current_set)
        need(len(self.matrix)==len(self.items),"unaccounted_view")
        out["supported_hypotheses"]=[list(group) for group in self.matrix]
        if len(self.matrix)==3:
            try:
                out["joint"] = association.resolve(self.matrix,self.cam,confirmed=True,fixed=False)
            except measure.NUMERIC as exc:
                out["joint"] = dict(compatible=False, reason=str(exc)[:96],
                                    accuracy_verified=False,diagnostic_only=True)
        return out
