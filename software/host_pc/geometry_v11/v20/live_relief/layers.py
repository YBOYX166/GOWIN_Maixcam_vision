"""Current-exposure target samples while the stationary path is not ready.

No command is sent by this module. Motion mode returns raw rays without a
box identity, a fitted plane or a link to previous images. The ordinary
single/joint gates still own all formal reconstruction and measurement.
"""
from dataclasses import dataclass
from time import perf_counter

import numpy as np

from ..auto_pose import STEP
from .. import wire
from .temporal import Live


@dataclass(frozen=True)
class Frame:
    epoch: int
    seq: int
    kind: str
    pixels: np.ndarray
    code: np.ndarray
    xyz: np.ndarray
    first: int | None = None
    side: np.ndarray | None = None

    @property
    def metric_authorized(self):
        return False


def current(engine,decision,f):
    s = engine.active
    return (not engine.closed and not engine.failure and s is not None
            and not s.failure and not s.track.failure and engine.previous is not None
            and not decision.single and not decision.joint
            and engine.epoch==decision.epoch and decision.seq==f.seq==s.timeline.seq
            and engine.previous.seq==f.seq and engine.previous.crc==f.crc
            and s.last is f and s.timeline.selector.previous is f
            and not f.full and f.profile==engine.profile and s.log
            and s.log[-1][0]==f.seq and -.002<=perf_counter()-f.complete_s<.120)


def raw_patch(plane, f, epoch):
    # Re-evaluate membership using *only this exposure*. The lock and
    # candidate contain previous poses, and may not stand in for current
    # rays when the object has already rotated or left. Never set up a
    # support plane here: that is a privilege of the actual selector.
    if plane.level is None:
        return None
    member = plane.candidates(f.q,f.conf)
    if member is None:
        return None
    v,u = np.nonzero(member[1])
    y,x = v*STEP+STEP//2,u*STEP+STEP//2
    code = f.q[y,x]
    cam = plane.cam
    px = code.astype(float)/64.
    d = px-cam["d_cx"]
    if not (len(x) and np.all(wire.reliable(code,f.conf[y,x]) & f.trusted[y,x]
                             & (d>2.) & (x-px>=5.))):
        return None
    xyz = plane.rays[v,u]*(cam["fx"]*cam["baseline_mm"]/d)[:,None]
    return Frame(epoch,f.seq,"live_points",np.column_stack((x,y)),code,xyz)


class Layers:
    """Call once per verified frame. None always means clear this layer."""
    def __init__(self):
        self.walls = Live()
        self.last = None

    def view(self, engine, result, image):
        if not current(engine,result,image) or self.last is not None and image.seq<=self.last:
            self.walls.clear()
            return None
        self.last = image.seq
        surface = self.walls.view(engine,result,image)
        if surface is not None:
            p = surface.spatial
            if perf_counter()-image.complete_s>=.120:
                self.walls.clear()
                return None
            return Frame(surface.epoch,surface.seq,"visible_surface",p["pixels"],p["q6"],
                         p["surface_mm"],surface.first,p["side"])
        s = engine.active
        if s.log[-1][1] not in ("candidate","settling","busy","request","held","uncertain"):
            return None
        try:
            frame = raw_patch(s.timeline.selector.plane,image,result.epoch)
        except (ValueError, FloatingPointError, np.linalg.LinAlgError):
            return None
        if perf_counter()-image.complete_s>=.120:
            return None
        return frame
