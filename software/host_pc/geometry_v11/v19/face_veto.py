"""A sparse veto on stationary, open-face recovery. No model generation.

The last published eye patches select search locations only. They are never
handed to a solver or a viewer. A skipped exposure is not an observation.
"""
from dataclasses import dataclass

import numpy as np
from udp_contest_v9 import reliable


def lattice(uv):
    """Same inlier region on two faces, both eyes. All six points are visible."""
    q = uv[:, [0, 2, 4]]
    h = uv[:, [1, 3, 5]]
    # Corresponding interior strips. No samples are fabricated at boundaries.
    width = np.linspace(.12, .88, 9)[None, None, None, :, None]
    height = np.linspace(.10, .90, 13)[None, None, :, None, None]
    a = q[:, :, None, None, :]*(1.-height) + h[:, :, None, None, :]*height
    grid = a[:, :1]*(1.-width) + a[:, 1:]*width
    x, y = np.rint(grid).astype(np.intp).reshape(2,2,-1,2).transpose(3,0,1,2)
    return (y[0],x[0]), (y[1],x[1])


def within(indices, uv):
    """All integer samples must still be inside their *own* face in both eyes.

    Use the four directed edges of each convex projection. The two faces
    wind in opposite directions; a single choice of sign is not sufficient.
    """
    if np.shape(uv) != (2,6,2) or not np.isfinite(uv).all():
        return False
    corners = uv[:, ((0,2,3,1),(0,4,5,1))]
    direction = np.roll(corners, -1, axis=2)-corners
    across = np.stack([np.stack([x,y],axis=-1) for y,x in indices])
    delta = across[:,:,None]-corners[:,:,:,None,:]
    signs = (direction[...,0,None]*delta[...,1] - direction[...,1,None]*delta[...,0])
    return bool(((signs>0).all(axis=(2,3))|(signs<0).all(axis=(2,3))).all())


def samples(indices, data):
    a, b = indices
    return data[0][a], data[1][b], data[2][a], data[3][a]


@dataclass(frozen=True)
class Veto:
    number: int
    time: float
    uv: np.ndarray
    indices: tuple
    points: tuple
    recent: tuple

    @property
    def ready(self):
        return len(self.recent)==4

    @classmethod
    def record(cls, frame, uv, data, previous):
        fresh = (previous is not None and (frame["frame_id"]-previous.number)&0xffffffff == 1
                 and within(previous.indices,uv))
        indices = previous.indices if fresh else lattice(uv)
        if not fresh and not within(indices,uv):
            return None
        points = samples(indices, data)
        history = previous.recent[-3:] if fresh else ()
        return cls(frame["frame_id"], frame["seconds"], uv, indices, points,
                   history+(points[2:],))

    def matches(self, frame, uv, data):
        # Reject camera motion, target displacement, a changed face, lost
        # stereo support or obstruction. These checks only veto a proposal:
        # the full current-exposure challenge has to pass independently.
        if not (0. < frame["seconds"]-self.time <= .36 and
                np.linalg.norm(uv-self.uv,axis=2).max() <= 1.5 and within(self.indices,uv)):
            return False
        other = samples(self.indices, data)
        for prior, current in zip(self.points[:2], other[:2], strict=True):
            change = prior.astype("i2")-current
            if (abs(change.mean(1)).max() > 5.
                    or np.count_nonzero(abs(change) > 20,axis=1).max() > 4):
                return False
        # A valid bit in a single dark pixel is insufficient to establish
        # a reference. Require a three-of-four consensus on the SAME taps
        # before the gap. The current sample is never pooled with history.
        if not self.ready:
            return False
        q, c = (np.stack(items) for items in zip(*self.recent, strict=True))
        ok = reliable(q,c)
        sorted_q = np.sort(np.where(ok,q,65535),axis=0).astype("i4")
        a = np.where(ok.sum(0)==4,(sorted_q[1]+sorted_q[2]+1)//2,sorted_q[1])
        stable = (ok & (abs(q-a) <= 32)).sum(0) >= 3
        b, y = other[2:]
        common = stable & reliable(b,y)
        diff = abs(a-b)
        count = common.sum(1)
        return bool((count >= 10).all() and
                    ((common & (diff <= 64)).sum(1) >= .85*count).all())
