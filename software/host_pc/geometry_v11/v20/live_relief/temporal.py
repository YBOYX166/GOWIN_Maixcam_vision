"""Time-coherent visible surface samples. No intensity or filled-in vertices."""
from collections import deque
from dataclasses import dataclass
import numpy as np

from ...panels import need
from .. import wire
from .stream import Patch, Preview


@dataclass(frozen=True)
class Sample:
    q: np.ndarray
    ok: np.ndarray


def sample(q,conf,x,y):
    code = q[y,x]
    return Sample(code,wire.reliable(code,conf[y,x]))


def observed(a,b,c):
    """Select the median of three actual codes, never a synthetic plane value."""
    center = np.maximum(np.minimum(a.q,b.q),np.minimum(np.maximum(a.q,b.q),c.q))
    return Sample(center,a.ok & b.ok & c.ok)


def measured(surface,past,now):
    """Visible raw and stabilized rays in left camera coordinates, no hidden back."""
    need(len(past)==2,"not_ready")
    code = observed(*past,now)
    shift, scale = surface.camera
    d = now.q.astype(float)/64.
    median = code.q.astype(float)/64.
    keep = (code.ok & (d-shift>2.) & (surface.x-d>=5.) &
            (median-shift>2.) & (surface.x-median>=5.) &
            (np.abs(surface.estimated-d)<.32) & (np.abs(median-d)<.32))
    for ids in surface.groups:
        need(keep[ids].sum()>=12,"sparse_patch")
    beam = surface.beam[keep]
    return dict(pixels=np.column_stack((surface.x[keep],surface.y[keep])),
                side=surface.side[keep], q6=code.q[keep],
                native_mm=beam*(scale/(d[keep]-shift))[:,None],
                surface_mm=beam*(scale/(median[keep]-shift))[:,None],
                metric_authorized=False,visible_only=True)


class Live:
    """Observational only. Call once, immediately after a Series decision."""
    def __init__(self):
        self.preview = Preview()
        self.past = deque(maxlen=2)

    def clear(self):
        self.preview.clear()
        self.past.clear()

    def view(self, engine, decision, f):
        prior = self.preview.lock
        proposal = self.preview.view(engine,decision,f)
        if self.preview.lock!=prior or not self.preview.shape:
            self.past.clear()
        if self.preview.shape is None:
            return None
        surface = self.preview.shape
        latest = sample(f.q,f.conf,surface.x,surface.y)
        try:
            if proposal is None:
                self.past.append(latest)
                return None
            # The plane equations gate the evidence. Only a measured
            # ray can become a preview point in this branch.
            points = measured(surface,self.past,latest)
            self.past.append(latest)
            return Patch(proposal.epoch,proposal.first,proposal.seq,points)
        except ValueError:
            self.clear()
            return None
