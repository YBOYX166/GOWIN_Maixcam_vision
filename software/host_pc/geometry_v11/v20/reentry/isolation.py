"""Partition optically fitted candidates before scoring a local exposure.

The only removable hypotheses are on an independently moving component
that is spatially separate from every survivor in both rectified eyes.
Unknown, clipped or overlapping alternatives keep their original veto.
"""
import numpy as np
from ...panels import need


def _bounds(box, key):
    p = np.asarray(box[key], dtype=float)
    need(p.shape == (8, 2) and np.isfinite(p).all()
         and (p >= 0).all() and (p <= (639, 479)).all(), "clipped_hull")
    # Outward rounding keeps grazing/one-pixel ambiguities in the contest.
    return np.floor(p.min(axis=0)), np.ceil(p.max(axis=0))


def separate(a, b):
    for key in ("left", "right"):
        lo, hi = _bounds(a, key)
        l2, h2 = _bounds(b, key)
        if not ((hi < l2) | (h2 < lo)).any():
            return False
    return True


def stationary_hits(hits, zones, trace):
    kept, moving = [], []
    for candidate in hits:
        try:
            zones.disjoint(candidate[0])
        except ValueError as exc:
            if str(exc) != "motion_at_object":
                raise
            moving.append(candidate)
        else:
            kept.append(candidate)
    trace.update(static_fits=len(kept), moving_fits=len(moving))
    if moving:
        need(kept, "motion_at_object")
        # Fail closed. No substitution of a small static patch of a moving box.
        need(all(separate(a[0], b[0]) for a in kept for b in moving),
             "overlapping_motion")
    return kept
