"""Outer bounds for repositioning a center by changing *only* the three sides.

No pictures, labels, fit or calibration update. A nonempty interval is not a
measurement. A contradiction is valid only for the given visible-plane rule.
"""
from dataclasses import dataclass
from itertools import product
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "software/host_pc"))
from geometry_v11 import measure
from geometry_v11.joint import lines
from geometry_v11.optics.projective import Pose
from geometry_v11.panels import need
from geometry_v11.quality import repeat_projection as original

CUBE = np.array(list(product((False, True), repeat=3)))
ANGLES = np.arange(16)*np.pi/8.
DIRECTIONS = np.column_stack((np.cos(ANGLES), np.sin(ANGLES)))
MARGIN = 1.e-7


@dataclass(frozen=True)
class Binding:
    spans: np.ndarray
    center: np.ndarray
    effect: np.ndarray
    a: np.ndarray
    b: np.ndarray

    @classmethod
    def read(cls, box, cam):
        old = np.asarray(box["corners"], float)
        p = Pose.read(old, cam)
        order = [1,2,0] if p.side[1]>=p.side[2] else [2,1,0]
        s = p.side[order]
        front = lines.facing(old, cam)
        pivot = np.where(front[0], 0., np.where(front[1], 1., .5))
        # dp[i,j,k] is d corner_i[k] / d sorted side_j.
        dp = ((lines.COEFFICIENTS - pivot)[:, :, None]*p.axes)[:, order, :]
        rig = p.center - [.5*cam["baseline_mm"], 0., 0.]
        check = measure.geometry(s, old, cam)
        need(np.allclose(s,box["dims"]) and np.isclose(box["rig_range_mm"],check["rig_range_mm"])
             and np.isclose(check["rig_range_mm"],np.linalg.norm(rig)), "input_not_rigid")
        # The exact 4 px circular constraint implies all of these directional
        # inequalities. A circumscribed polygon cannot exclude a valid point.
        jac = []
        f = np.array([cam["fx"],cam["fy"]])
        for x in (0.,cam["baseline_mm"]):
            slope = (old[:, :2]-[x, 0.])/old[:, 2:3]
            num = f * (dp[:, :, :2]-slope[:, None, :]*dp[:, :, 2:])
            jac.append(np.einsum("ka,ija->kij", DIRECTIONS, num))
        limit = original.MAX_MOVE_PX
        a = (np.stack(jac) - limit*dp[:, :, 2]).reshape(-1,3)
        b = a@s + np.tile(limit*old[:,2], len(DIRECTIONS)*2)
        need(np.isfinite(a).all() and np.isfinite(b).all(), "bad_projection")
        return cls(s,rig,dp.mean(0),a,b)

    def distance(self, spans):
        return np.linalg.norm(self.center+(spans-self.spans)@self.effect, axis=-1)

    def outer(self, lo, hi):
        """A supporting plane at the midpoint and convexity at all 8 vertices."""
        corners = np.where(CUBE, hi, lo)
        points = self.center + (corners-self.spans)@self.effect
        center = points.mean(0)
        ref = center / max(float(np.linalg.norm(center)), 1.e-12)
        return (float(max(0.,(points@ref).min()-MARGIN)),
                float(np.linalg.norm(points,axis=1).max()+MARGIN))


def constraints(bindings):
    # All rows depend on L,W,H only. Each view retains its own camera pose.
    return (np.vstack(([-1.,1.,0.], *(p.a for p in bindings))),
            np.concatenate(([0.], *(p.b for p in bindings))))


def contract(lo, hi, cuts, volume=None):
    """Contract by necessary conditions, rounding to the outside.

    volume, when supplied by a separate evaluator, is in mm^3. Unknown
    sign coefficients never get treated as equalities.
    """
    lo, hi = np.array(lo, float), np.array(hi, float)
    need(lo.shape==hi.shape==(3,) and np.isfinite([lo,hi]).all() and
         min(lo)>0., "positive_interval_required")
    if np.any(lo>hi):
        return None
    a, b = cuts
    pos, neg = a>1.e-10, a< -1.e-10
    for _ in range(12):
        prev = hi-lo
        slack = b-np.where(a>0., a*lo, a*hi).sum(1)+MARGIN
        if (slack < 0.).any():
            return None
        dx = np.divide(slack[:,None], a, out=np.zeros_like(a), where=pos|neg)
        lower = np.maximum(lo, hi+np.where(neg,dx,-np.inf).max(0)-MARGIN)
        upper = np.minimum(hi, lo+np.where(pos,dx,np.inf).min(0)+MARGIN)
        if np.any(lower>upper):
            return None
        if volume is not None:
            v0,v1 = volume
            need(np.isfinite(volume).all() and 0.<v0<=v1, "invalid_volume")
            min_other = np.roll(lower,1)*np.roll(lower,-1)
            max_other = np.roll(upper,1)*np.roll(upper,-1)
            lower = np.maximum(lower, v0/max_other-MARGIN)
            upper = np.minimum(upper, v1/min_other+MARGIN)
            if np.any(lower>upper):
                return None
        lo,hi = lower,upper
        if max(prev-(hi-lo))<1.e-6:
            break
    return lo,hi


def range_band(binding, lo, hi, cuts, volume=None, *, divisions=4):
    """Split a few times to tighten the enclosing interval. Never sample to exclude."""
    need(0<=divisions<=7, "iteration_budget")
    low,high = np.inf,-np.inf
    stack = [(0,lo,hi)]
    while stack:
        level, lower, upper = stack.pop()
        pair = contract(lower, upper, cuts, volume)
        if pair is None:
            continue
        lower, upper = pair
        if level >= divisions or np.max(upper-lower)<1.e-4:
            start, stop = binding.outer(lower, upper)
            low, high = min(start,low), max(stop,high)
            continue
        axis = np.argmax(upper-lower)
        k = (lower[axis]+upper[axis])*.5
        a, b = lower.copy(),upper.copy()
        a[axis]=b[axis]=k
        stack.extend(((level+1,lower,b),(level+1,a,upper)))
    return None if low>high else (float(low),float(high))


def simultaneous(models, cam):
    """Check the envelope of a directly connected triangle, without labels."""
    need(len(models)==3, "triangle_required")
    binds = [Binding.read(m,cam) for m in models]
    stack = np.stack([p.spans for p in binds])
    narrowed = contract(stack.min(0), stack.max(0), constraints(binds))
    if narrowed is None:
        return "projection_excluded"
    lo,hi = narrowed
    for size in [np.median(stack,axis=0), (lo+hi)*.5, *stack, *np.where(CUBE,hi,lo)]:
        if not np.all((size>=stack.min(0)) & (size<=stack.max(0))):
            continue
        try:
            shifts=[original.movement(m["corners"], size, cam) for m in models]
        except measure.NUMERIC:
            continue
        if max(shifts)<=original.MAX_MOVE_PX:
            return "projection_witness"
    return "unresolved"
