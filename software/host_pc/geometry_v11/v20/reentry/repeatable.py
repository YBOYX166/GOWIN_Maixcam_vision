"""Prospective remeasurement sites, fixed before the next arrival.

All original proposal and whole-surface motion checks are mandatory.
Use independent repeatability of native samples, never target dimensions
or the next frame's residual. Every live fit still reads the new Q6 data.
"""
import cv2
import numpy as np

from ...joint import current
from ...panels import need


def shared(ev):
    """Each half has >=2 strong reads within 16 codes of its own median."""
    q, original = ev.observed
    a, b = ev.med[1:]
    both = original & ev.pairs[1] & ev.pairs[2]
    # Same 0.24 pixel drift budget as Patches.measure, integer Q6.
    return (both & (a > 0) & (b > 0) & (a < 6144) & (b < 6144)
            & (q > 0) & (q < 6144) & (cv2.absdiff(a, b) <= 15))


def distributed(patch, keep):
    """Do not concentrate on one corner or drop a required face."""
    valid = keep[patch.y, patch.x]
    for face, bands in zip(patch.by_face, patch.regions, strict=True):
        if (np.count_nonzero(valid[face]) < max(12, .5*len(face)) or
                any(np.count_nonzero(valid[block]) < max(1, .25*len(block)) for block in bands)):
            return False
    return True


def prospective(initial):
    """Pick the mask once for this anchor. No second try on a failed frame."""
    need(initial.trace.get("local_certified") is True, "uncertified_tracking")
    ev, original = initial.evidence, initial.engine
    keep = shared(ev)
    if not distributed(original.patch, keep):
        return original
    try:
        candidate = current.Refit(initial.chart, ev.eyes, ev.observed[0], keep, initial.proposal)
    except ValueError:
        return original
    if candidate.patch.supported != original.patch.supported:
        return original
    return candidate
