"""Independent measured offsets when centre samples lose confidence.

This test can only maintain a lock. It never creates a request, changes a
disparity, replaces the 8+3 check, or brings back a retired generation.
"""
from dataclasses import dataclass

import cv2
import numpy as np

from .. import wire


@dataclass(frozen=True)
class Witness:
    valid: np.ndarray
    codes: tuple


def collect(surface, obj, q, conf, step):
    """Four disjoint, quarter-cell samples. No interpolation of Q6 or flags."""
    middle, quarter = step//2, step//4
    sl = np.s_[middle::step, middle::step]
    valid = wire.reliable(q[sl], conf[sl])
    local = cv2.dilate(obj.occupancy.view("u1"), np.ones((3,3), "u1")).view(bool)
    terrain = surface.level
    dx = (terrain[0, 1] - terrain[0, 0])/step
    dy = (terrain[1, 0] - terrain[0, 0])/step
    columns = np.arange(0, q.shape[1], step)
    codes = []
    for y in (middle-quarter, middle+quarter):
        for x in (middle-quarter, middle+quarter):
            z = q[y::step, x::step]
            field = wire.reliable(z, conf[y::step, x::step])
            raw = z.astype(np.float32)/64.
            d = raw - surface.cam["d_cx"]
            ground = terrain + dx*(x-middle) + dy*(y-middle)
            keep = (local & field & (d > 2.) & (columns+x-raw >= 5.)
                    & (d-ground > max(.55, 6.*surface.resid)))
            codes.append(np.where(keep, z, np.uint16(0)))
    return Witness(valid, tuple(codes))


def can_check(shift):
    return (not shift.distinct and shift.iou < .61 and shift.samples >= 40
            and shift.disparity_px <= .21 and shift.features >= 7 and shift.flow_px <= .80)


def agrees(old, new, old_mask, new_mask):
    # All trustworthy disagreements on the original lattice still count.
    testable = (old_mask | new_mask) & old.valid & new.valid
    common = (old_mask & new_mask) & testable
    shared = np.count_nonzero(common)
    if shared < 40 or shared < .61*np.count_nonzero(testable):
        return False
    if len(old.codes) != 4 or len(new.codes) != 4:
        return False
    for a,b in zip(old.codes, new.codes, strict=True):
        together = (a > 0) & (b > 0)
        n = np.count_nonzero(together)
        if n < 40 or n < .61*np.count_nonzero(a | b):
            return False
        delta = a[together].astype(np.int32)-b[together]
        if np.median(np.abs(delta))/64. > .21:
            return False
    return True
