"""Optional diagnostic while the source still owes a retired history window.

Uses only a fresh selector in the new epoch. Never issues a request or reuses
the old pose, image, code, identity or accepted dimensions. Queue drainage
and the ordinary post-request path are independent of this observer.
"""
from collections import deque
from dataclasses import replace
from weakref import ref

import numpy as np

from ...panels import need
from ..auto_pose import WAIT
from ..requested.reacquire import Reacquire
from . import build
from .layers import Layers
from .stream import support, Patch
from .temporal import Live, measured, sample


class Tap:
    """Reuse the selector's exact current mask, without retaining HD images.

    The selector always calls locate on its original surface. Only the
    view layer calls tap.candidates; a miss must never return a past mask.
    """
    def __init__(self, plane):
        self._plane=plane
        self._entry=None

    def __getattr__(self,name):
        return getattr(self._plane,name)

    def locate(self,q,conf,preview):
        self._entry=None
        body=self._plane.locate(q,conf,preview)
        if body is not None and not q.flags.writeable and not conf.flags.writeable:
            self._entry=(ref(q),ref(conf),body.box,body.occupancy,body.q)
        return body

    def candidates(self,q,conf):
        record=self._entry
        if (record is None or record[0]() is not q or record[1]() is not conf
                or q.flags.writeable or conf.flags.writeable):
            return None
        return record[2:]


class Watched(Reacquire):
    """Opt-in to the tap at each epoch, before a single frame has been consumed."""
    def _start(self,first):
        super()._start(first)
        selector=self.active.timeline.selector
        selector.plane=Tap(selector.plane)


class _Window:
    def __init__(self,stable_only):
        self.stable_only=stable_only
        self.live=Live()
        self.history=deque(maxlen=2)
        self.reset()

    def reset(self):
        self.owner=self.epoch=self.start=self.last=self.shape=None
        self.history.clear()

    def clear(self):
        self.reset()
        self.live.clear()

    def waiting(self,engine,f):
        s=engine.active
        timeline=s.timeline
        sel=timeline.selector
        # Never interpret "busy" after the third accepted request as a
        # new candidate. Allow only the wait imposed by a known prior loss.
        need(not engine.draining and engine.losses and not timeline.entries
             and not timeline.latest and sel.locked is None and sel.sample is not None,
             "not_new_round")
        loss=engine.losses[-1]
        need(loss["epoch"]+1==engine.epoch and loss["restart"]==timeline.first
             and f.seq<timeline.wait==loss["wait"] and sel.settled>=WAIT,
             "no_reservation")
        if sel.settled==WAIT:
            self.reset()
            # The sample is the selector's stability anchor, NOT the
            # current occupancy. Use only locate() from this exposure.
            mask=sel.plane.candidates(f.q,f.conf)
            need(mask is not None,"no_current_mask")
            self.shape=build(s.camera,support(sel.plane),mask[1],f.q,f.conf)
            self.owner=ref(sel.sample)
            self.epoch,self.start=engine.epoch,f.seq
        else:
            need(self.shape and self.owner() is sel.sample and self.epoch==engine.epoch
                 and f.seq==self.last+1 and sel.settled==WAIT+f.seq-self.start,
                 "new_or_stale_anchor")
            self.shape.confirm(f.q,f.conf)
        self.last=f.seq
        now=sample(f.q,f.conf,self.shape.x,self.shape.y)
        points=None
        if len(self.history)==2:
            points=measured(self.shape,self.history,now)
            x,y=points["pixels"].T
            need(f.trusted[y,x].all(),"untrusted")
        self.history.append(now)
        # Three successive measured() passes are observable only on the fifth
        # exposure. The raw layer is still available during these two checks.
        if self.stable_only and f.seq < self.start+4:
            return None
        return None if points is None else Patch(self.epoch,self.start,f.seq,points)

    def view(self,engine,result,f):
        if engine.active.log[-1][1]!="busy":
            self.reset()
            return self.live.view(engine,result,f)
        self.live.clear()
        try:
            return self.waiting(engine,f)
        except (ValueError,FloatingPointError,np.linalg.LinAlgError):
            self.reset()
            return None


class Pending(Layers):
    """pending_surface is separate from visible_surface and from any model."""
    def __init__(self,*,stable_only=True):
        self.last=None
        self.walls=_Window(stable_only)

    def view(self,engine,result,image):
        frame=super().view(engine,result,image)
        if frame is not None and frame.kind=="visible_surface" and self.walls.shape is not None:
            return replace(frame,kind="pending_surface")
        return frame
