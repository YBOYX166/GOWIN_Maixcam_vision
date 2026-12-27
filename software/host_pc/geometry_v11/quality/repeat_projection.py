"""Consistency of a repeated size with three already accepted stereo poses.

This checks only numbers.  It neither refits the original images nor selects
a carton, range, location or orientation for the next exposure.
"""
import numpy as np

from .. import measure
from ..joint import lines
from ..optics.projective import Pose
from ..panels import need
from .replicate import COUNT

# Existing limit for a movement away from a verified stereo observation.
MAX_MOVE_PX = 4.


def movement(corners, size_mm, cam):
    """Hold the binocular-facing planes fixed and change only the spans.

    If neither plane is seen by both eyes retain the mid-plane. The order
    of the two bottom axes need not match between separate observations.
    """
    old = np.asarray(corners, float)
    pose = Pose.read(old, cam)
    order = [1, 2, 0] if pose.side[1] >= pose.side[2] else [2, 1, 0]
    size = np.asarray(size_mm, float)
    need(size.shape == (3,) and np.isfinite(size).all() and size[0] >= size[1]
         and np.min(size) > 0., "invalid_spans")
    measure.geometry(pose.side[order], old, cam)
    front = lines.facing(old, cam)
    anchor = np.where(front[0], 0., np.where(front[1], 1., .5))
    change = size[np.argsort(order)] - pose.side
    proposed = old + ((lines.COEFFICIENTS-anchor)*change) @ pose.axes
    measure.geometry(size, proposed, cam)
    need(np.array_equal(front, lines.facing(proposed, cam)), "face_changed")
    delta = lines.projection(proposed, cam) - lines.projection(old, cam)
    largest = float(np.max(np.linalg.norm(delta, axis=-1)))
    need(np.isfinite(largest), "invalid_projection")
    return largest


def check(observations, median_mm, cam):
    """A conflict is useful for review. Passing does not certify accuracy."""
    need(len(observations) == COUNT, "three_views_required")
    shifts = []
    for corners in observations:
        try:
            shifts.append(movement(corners, median_mm, cam))
        except measure.NUMERIC:
            shifts.append(None)
    if None in shifts:
        i = shifts.index(None)
        reason = "invalid_projection"
    else:
        i = int(np.argmax(shifts))
        reason = "large_shift" if shifts[i] > MAX_MOVE_PX else ""
    return dict(compatible=not reason, reason=reason, visit=i+1 if reason else None,
                movement_px=shifts, limit_px=MAX_MOVE_PX, accuracy_verified=False)
