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


def strength(image, x, y):
    # Magnitudes in both directions indicate optical localisation. The score
    # does not depend on the proposed disparity or on a later exposure.
    dx = cv2.Sobel(image, cv2.CV_32F, 1, 0)
    dy = cv2.Sobel(image, cv2.CV_32F, 0, 1)
    return cv2.blur(abs(dx) + abs(dy), (5, 5))[y, x]


def patterned(baseline, eyes, q, valid):
    """Pick native anchor addresses only. Keep dense surfaces unchanged."""
    if len(eyes) != 2 or not any(48 <= len(f) < 600 for f in baseline.by_face):
        return valid
    x, y = baseline.x, baseline.y
    # Sample the right texture at the actual observed disparity. Reject
    # out-of-frame projections rather than reading a clamped border.
    ix = x - np.rint(q[y, x].astype(np.float32)/64.).astype(int)
    eligible = (valid[y, x] & (ix >= 3) & (ix < q.shape[1]-3)
                & (x >= 3) & (x < q.shape[1]-3) & (y >= 3) & (y < q.shape[0]-3))
    texture = np.minimum(strength(eyes[0], x, y),
                         strength(eyes[1], ix.clip(0, q.shape[1]-1), y))
    chosen = valid.copy()
    changed = False
    # 600 is the current.Patches capacity. Only thinner footprints have
    # every native address present here. Preserve the dense sampling plan.
    # Include both X and Y quartiles, even if texture is concentrated.
    for face, bands in zip(baseline.by_face, baseline.regions, strict=True):
        if len(face) < 48 or len(face) >= 600:
            continue
        signal = texture[face[eligible[face]]]
        if len(signal) < 24 or not np.isfinite(signal).all() or np.ptp(signal) == 0.:
            continue
        good = np.zeros_like(eligible)
        for region, fraction in [(face, .60)] + [(b, .40) for b in bands]:
            ids = region[eligible[region]]
            ranked = ids[np.argsort(-texture[ids], kind="stable")]
            good[ranked[:int(np.ceil(fraction*len(region)))]] = True
        if np.count_nonzero(good[face]) < max(24, .5*len(face)) or any(
                np.count_nonzero(good[block]) < max(1, .25*len(block)) for block in bands):
            continue
        chosen[y[face], x[face]] = good[face]
        changed |= not np.array_equal(valid[y[face], x[face]], good[face])
    if not changed:
        return valid
    return chosen


def prospective(initial):
    """Pick the mask once for this anchor. No second try on a failed frame."""
    need(initial.trace.get("local_certified") is True, "uncertified_tracking")
    ev, original = initial.evidence, initial.engine
    voted = shared(ev)
    if not distributed(original.patch, voted):
        return original
    selected = patterned(original.patch, ev.eyes, ev.observed[0], voted)
    # A subset can change which *other* plane passes Patches' minimum
    # coverage. Require the same support set, or retain the old plan.
    # All choices are made before any future exposure is accessible.
    for keep in ((selected, voted) if selected is not voted else (voted,)):
        if not distributed(original.patch, keep):
            continue
        try:
            candidate = current.Refit(initial.chart, ev.eyes, ev.observed[0], keep, initial.proposal)
        except ValueError:
            continue
        if candidate.patch.supported == original.patch.supported:
            initial.trace["texture_probes"] = keep is not voted
            return candidate
    return original
