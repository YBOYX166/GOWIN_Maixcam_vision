"""Diagnostic overlay for Reacquire/Series. No control of the capture engine."""
from dataclasses import dataclass
import numpy as np

from . import build
from ..auto_pose import STEP


def support(plane):
    # Recover the camera normal of the actual selector's disparity plane.
    # The affine function is evaluated on normalized camera rays already.
    y = np.array([0,0,-1])
    x = np.array([0,-1,0])
    return np.linalg.solve(plane.rays[y,x],plane.level[y,x])


@dataclass(frozen=True)
class Patch:
    epoch: int
    first: int
    seq: int
    spatial: dict


class Preview:
    """Report current, observed Q6 patches only before the measured result.

    No retries at the same lock after an adverse observation. Repeated
    geometry cannot restore a withdrawn overlay. Do not retain any source
    frame or feed this object back into the solver or the motion witness.
    """
    def __init__(self):
        self.clear()

    def clear(self):
        self.shape = self.lock = self.last = None

    def view(self, engine, decision, f):
        s = engine.active
        if (engine.closed or engine.failure or s is None or s.failure or s.track.failure
                or decision.single or decision.joint or engine.previous is None
                or engine.epoch!=decision.epoch or f.seq!=decision.seq
                or f.seq!=s.timeline.seq or not s.timeline.latest
                or not s.log or s.log[-1][1] not in ("request","held")
                or s.last is not f or f.full or f.crc!=engine.previous.crc):
            self.clear()
            return None
        key = (engine.epoch,s.timeline.latest)
        sel = s.timeline.selector
        try:
            if s.log[-1][1]=="request":
                # Stage an overlay on the true trigger, never on an
                # arbitrary later frame, partial history or previous round.
                if s.timeline.entries[-1].issued!=f.seq or self.last==f.seq:
                    self.clear()
                    return None
                self.clear()
                if sel.locked is None or STEP!=8:
                    return None
                self.shape = build(s.camera,support(sel.plane),
                                   sel.locked.occupancy,f.q,f.conf)
                self.last,self.lock = f.seq,key
                return None
            if not self.shape or self.lock!=key or self.last+1!=f.seq:
                self.clear()
                return None
            self.last = f.seq
            first = s.timeline.entries[-1].issued
            if f.seq-first<2:
                self.shape.confirm(f.q,f.conf)
                return None
            return Patch(engine.epoch,first,f.seq,self.shape.points(f.q,f.conf))
        except (ValueError, FloatingPointError, np.linalg.LinAlgError):
            self.clear()
            return None
