"""One-variable diagnostic A/B for the VGA static refiner.

Keep the original observed Q6 code and the original corroboration test.
Require axial support for each of the witnesses counted in that test. This
changes only the ray mask used in the numerical proposal. All downstream
vetoes still have to run against the original evidence and exposures.
"""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np

from udp_contest_v9 import DTYPE, reliable
from ... import support_profile

_SHAPE = (480, 640)


def _check(ok, reason):
    if not ok:
        raise ValueError(reason)


def _original(ev):
    q, valid = ev.observed
    _check(isinstance(q, np.ndarray) and isinstance(valid, np.ndarray)
           and q.dtype == np.uint16 and valid.dtype == np.bool_
           and q.shape == valid.shape == _SHAPE, "invalid_observed_rays")
    return q, valid


def filter_evidence(frames, ev, *, native=False):
    """Return ((original upper median, immutable subset mask), diagnostics).

    E97 bit 0 is a code-valid flag, so reconstruct support separately. For
    E98 (including a simulation), authenticate bit 0 on every exposure.
    """
    _check(type(native) is bool and len(frames) == 8, "eight_frames_and_explicit_source")
    med, original = _original(ev)
    votes = np.zeros((2, *_SHAPE), dtype=np.uint8)
    for i, f in enumerate(frames):
        _check(isinstance(f, np.ndarray) and f.dtype == DTYPE and f.shape == _SHAPE,
               "vga_burst")
        q, c = f["disp_q"], f["conf"]
        if native:
            support_profile.verify_support(q, c)
            axial = (c & 1) != 0
        else:
            axial = support_profile.reference(q, c)
        # optics/rays.cpp, burst_evidence masks[6]. Keep the original median
        # even when a different code would win a supported-only sort.
        strong = reliable(q, c) & ((c & 192) == 192)
        near = abs(np.subtract(q, med, dtype=np.int32)) <= 24
        votes[i//4] += strong & near & axial
    first, last = votes
    total = first + last
    keep = original & (med > 0) & (med < 6144) & (first > 0) & (last > 0) & (total >= 3)
    before, after = int(original.sum()), int(keep.sum())
    first_only = int(np.count_nonzero(original & (first > 0) & (last == 0)))
    last_only = int(np.count_nonzero(original & (first == 0) & (last > 0)))
    counts = dict(original=before, kept=after, dropped=before-after,
                  first_only=first_only, last_only=last_only,
                  few=before-after-first_only-last_only,
                  witnesses=int(np.sum(total, where=original)),
                  support_source="e98_verified_bit0" if native else "e97_reconstructed")
    return (med, np.frombuffer(keep.tobytes(), dtype=bool).reshape(_SHAPE)), counts


def proposal(initial, pair):
    """Return only an applied v19 numerical proposal, never fallback or authority."""
    from ...v19 import refine

    ev = initial.evidence
    med, original = _original(ev)
    code, mask = pair
    _check(code is med and isinstance(mask, np.ndarray) and mask.shape == _SHAPE
           and mask.dtype == np.bool_ and not mask.flags.writeable
           and not np.any(mask & ~original), "axis_evidence_mismatch")
    replacement = SimpleNamespace(eyes=ev.eyes, observed=pair)
    result = refine.propose(replace(initial, evidence=replacement))
    review = result.get("review", {})
    if review.get("applied") is not True:
        raise ValueError("axis_not_applied:" + str(review.get("reason", "missing_review"))[:72])
    return result
