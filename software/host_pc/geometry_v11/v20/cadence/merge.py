"""Offload only final association, after all original turn checks have passed."""
from dataclasses import dataclass
from hashlib import sha256
import json
from time import perf_counter

from .. import wire


def _fingerprint(matrix,cam):
    # Include order because association visits equal-loss candidates in order.
    body=json.dumps((matrix,cam),allow_nan=False,separators=(",",":"),
                    default=lambda v:v.tolist())
    return sha256(body.encode("utf8")).hexdigest()


@dataclass(frozen=True)
class Ticket:
    profile: wire.Profile
    run: int
    segment: int
    source: tuple
    last_live: tuple
    matrix_hash: str


def resolve(ticket,matrix,cam):
    """Recompute the receipt from the values received on the private pipe."""
    from ... import measure
    from .. import association

    if type(ticket) is not Ticket or _fingerprint(matrix,cam)!=ticket.matrix_hash:
        raise RuntimeError("turn_identity")
    start=perf_counter()
    try:
        answer=association.resolve(matrix,cam,confirmed=True,fixed=False)
    except measure.NUMERIC as exc:
        answer=dict(compatible=False,reason=str(exc)[:96],accuracy_verified=False,
                    diagnostic_only=True)
    return "joint",ticket,answer,1000.*(perf_counter()-start)


@dataclass
class Pending:
    ticket: Ticket
    future: object
    started: float
    matrix: tuple
    report: object=None

    def matches(self,station):
        t=self.ticket
        last=t.source[-1]
        result=station.result
        return (not station.closed and t.profile==station.collect.binding
            and station.collect.segment==t.segment and t.run==station._series
            and result is not None and (result.first,result.last,result.end_tick)==last
            and result.segment==t.segment and self.report is not None
            and self.report.get("confirmed_on")==t.last_live[0]
            and self.report.get("frames")==[list(f[:2]) for f in t.source]
            and station.turn_state and station.turn_state.get("phase")=="combining")


class DeferredJoint:
    """Mixin for an existing Station, activated on explicit request only."""
    def begin_turns(self,*args,**kwargs):
        if self._pending is not None:
            raise ValueError("association_in_progress")
        super().begin_turns(*args,**kwargs)
        self._series+=1
        self.last_joint=None
        if self._defer and self.solver in ("joint","surface","panel"):
            # An explicit new series must not confirm a prior observation
            # while it is still compatible with the current exposure.
            self.result=None
            self._arm_fence=self.collect.tail[:2]
            self.collect.pending.clear()
            self.collect.records.clear()
            if not hasattr(self.guide,"resolve"):
                self.cancel_turns("missing_association_hook")
                raise RuntimeError("JointTurns.resolve required")
            self.guide.resolve=self._submit_joint

    def _submit_joint(self,matrix,cam,*,confirmed,fixed):
        g=self.guide
        if (confirmed is not True or fixed is not False or self._pending is not None
            or g is None or len(g.items)!=3 or len(matrix)!=3 or g.profile!=self.collect.binding
            or g.segment!=self.collect.segment or g.fence!=self.collect.tail[:2]):
            raise RuntimeError("invalid_joint_request")
        ticket=Ticket(g.profile,self._series,g.segment,
                      tuple((v.first,v.last,v.last_tick) for v in g.items),g.fence,
                      _fingerprint(matrix,cam))
        start=perf_counter()
        self._pending=Pending(ticket,self.pool.resolve(ticket,matrix,cam),start,matrix)
        # This placeholder never appears in a published turn result.
        return None

    def _guide(self,frame,supported):
        if self._pending is not None:
            if not supported or not self._pending.matches(self):
                self.cancel_turns("changed_before_association")
            return
        super()._guide(frame,supported)
        pending=self._pending
        if pending is not None:
            pending.report=self.turn_state
            self.turn_state=dict(phase="combining",total=3,accuracy_verified=False)
            if self.guide is not None or not pending.matches(self):
                self.cancel_turns("wrong_visit")

    def cancel_turns(self,reason="cancelled"):
        if self._pending is not None:
            task=self._pending.future
            self._pending=None
            self.result=None
            task.cancel()
            self.counts["expired_joint"]+=1
        # An operator cancel need not change the wire segment. Fence the last
        # LIVE exposure even when nobody immediately starts a new series.
        # Otherwise an already-running fit could reappear just after cancel.
        if self._defer:
            self._arm_fence=self.collect.tail[:2] if self.collect.tail else None
            self.collect.pending.clear()
            self.collect.records.clear()
            self.result=None
        self.last_joint=None
        super().cancel_turns(reason)

    def _poll(self):
        pending_fit=self.task
        super()._poll()
        if (self._arm_fence and self.result is not None and
            (not wire.forward(self._arm_fence[0],self.result.first) or
             not wire.forward(self._arm_fence[1],self.result.end_tick,wire.MASK64))):
            if pending_fit is not None and self.task is None:
                self.counts["modeled" if self.result.box is not None else "rejected"]-=1
            self.counts["prearm_fit"]+=1
            self.result=None
        pending=self._pending
        if pending is None:
            return
        if not pending.matches(self) or perf_counter()-pending.started>2.:
            self.cancel_turns("expired_association")
            return
        if not pending.future.done():
            return
        try:
            reply=pending.future.result()
        except Exception:
            self.cancel_turns("association_worker_failed")
            raise
        kind,ticket,answer,ms=reply
        if (kind!="joint" or ticket!=pending.ticket or not isinstance(answer,dict)
                or answer.get("accuracy_verified") is not False
                or answer.get("diagnostic_only") is not True
                or (answer.get("compatible") is True and answer.get("repeat_only") is not True)):
            self.cancel_turns("wrong_association")
            return
        self._pending=None
        self.turn_state=dict(pending.report,joint=answer)
        self.last_joint=(ticket,pending.matrix,answer) if answer.get("compatible") is True else None
        self.merge_history.append(dict(confirmed_on=ticket.last_live[0],run=ticket.run,
                                  solve_ms=ms,publication_ms=1000.*(perf_counter()-pending.started)))
