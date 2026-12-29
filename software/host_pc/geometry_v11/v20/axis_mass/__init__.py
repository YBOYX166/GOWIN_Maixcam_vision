"""Redistribute existing plane information among fixed v19 Q6 representatives.

This is a proposal experiment only. The caller must still review the result
with the original evidence, exposures and installation checks.
"""
from copy import copy
from dataclasses import replace

import numpy as np
from udp_contest_v9 import DTYPE, reliable

from ... import support_profile
from ..axis_refit import _check, _original


def _pixels(data, cam, med, valid):
    """Invert panels.rays at left pixel centres and prove the Q6 association."""
    ray = data.ray
    _check(ray.ndim == 2 and ray.shape[1] == 4 and len(ray)
           and np.isfinite(ray).all() and np.all(ray[:, 2] == 1.)
           and np.isin(ray[:, 3], (0, 1, 2)).all(), "invalid_tile_rays")
    uv = ray[:, :2]*[cam["fx"], cam["fy"]] + [cam["cx"], cam["cy"]]
    ij = np.rint(uv)
    _check(np.all(abs(ij-uv) < 1.e-7) and np.all(ij >= 0)
           and np.all(ij < med.shape[::-1]), "off_grid_tile_ray")
    x, y = ij.astype(np.intp).T
    axis = ray[:, 3].astype(np.intp)
    tile = (axis*((med.shape[0]+6)//7) + y//7)*((med.shape[1]+6)//7) + x//7
    _check(np.array_equal(np.bincount(axis, minlength=3), data.counts)
           and len(np.unique(tile)) == len(ray), "tile_layout_mismatch")
    q = med[y, x]
    _check(valid[y, x].all() and np.all((q > 0) & (q < 6144))
           and data.code.shape == q.shape
           and np.allclose(data.code, q/64.-cam["d_cx"], rtol=0., atol=1.e-10),
           "tile_evidence_mismatch")
    return y, x, q, axis


def _redistribute(data, cam, ev, frames, *, native):
    _check(type(native) is bool and len(frames) == 8, "eight_frames_and_explicit_source")
    med, valid = _original(ev)
    y, x, center, axis = _pixels(data, cam, med, valid)
    votes = np.zeros((2, len(x)), dtype=np.uint8)
    for i, frame in enumerate(frames):
        _check(isinstance(frame, np.ndarray) and frame.dtype == DTYPE
               and frame.shape == med.shape, "vga_burst")
        q, c = frame["disp_q"], frame["conf"]
        if native:
            # Authenticate even pixels that are never sampled by the fit.
            support_profile.verify_support(q, c)
            axial = (c[y, x] & 1) != 0
        else:
            axial = support_profile.reference(q, c)[y, x]
        q, c = q[y, x], c[y, x]
        strong = reliable(q, c) & ((c & 192) == 192)
        near = abs(np.subtract(q, center, dtype=np.int32)) <= 24
        votes[i//4] += strong & near & axial

    first, last = votes
    total = first + last
    old = np.asarray(data.inverse_sigma, dtype=np.float64)
    _check(old.shape == total.shape and np.isfinite(old).all() and np.all(old > 0.),
           "invalid_tile_precision")
    new = old.copy()
    # Jeffreys posterior mean for a qualifying witness in one exposure.
    # Pool the eight trials. The two-half hard gate is reported only. For
    # each face normalize the information, not its square root. This also
    # keeps the subsequent v19 per-face saturation factor unchanged.
    p = (total + .5)/9.
    before = np.bincount(axis, weights=old**2, minlength=3)
    for face in range(3):
        take = axis == face
        if not take.any() or np.ptp(total[take]) == 0:
            continue
        relative = p[take]
        new[take] *= np.sqrt(relative * (before[face]/(old[take]**2 @ relative)))
    after = np.bincount(axis, weights=new**2, minlength=3)
    _check(np.isfinite(new).all() and np.all(new > 0.) and np.isfinite(before).all()
           and np.allclose(before, after, rtol=1.e-12, atol=0.), "face_information_changed")
    stats = dict(support_source="e98_verified_bit0" if native else "e97_reconstructed",
                 tiles=len(x), tiles_by_face=list(map(int, data.counts)),
                 original_gate=int(np.sum((first > 0) & (last > 0) & (total >= 3))),
                 zero_votes=int(np.sum(total == 0)), witnesses=int(total.sum()),
                 first_only=int(np.sum((first > 0) & (last == 0))),
                 last_only=int(np.sum((first == 0) & (last > 0))),
                 vote_histogram=np.bincount(total, minlength=9).tolist(),
                 mass_before=before.tolist(), mass_after=after.tolist(),
                 changed=int(np.count_nonzero(new != old)))
    return replace(data, inverse_sigma=np.frombuffer(new.tobytes(), dtype=np.float64)), stats


def proposal(initial, frames, *, native=False):
    """Return an applied proposal and JSON-safe diagnostics, never a seed fallback."""
    from ...v19 import refine

    if not initial.trace.get("floor_observed", True):
        raise ValueError("axis_mass_not_applied:unobserved_floor")
    ev = initial.evidence
    try:
        original = refine.slabs.preparation(initial.chart, ev.eyes, *_original(ev),
                                            initial.proposal, photometry=False)
        system = copy(original)
        system.data, stats = _redistribute(original.data, initial.chart.cam, ev, frames,
                                           native=native)
        # Same rotation, six-variable fallback and roof/contact checks as
        # v19.refine.propose. Both paths use the same redistributed Interior.
        try:
            adjusted, checks = refine._candidate(system, ev.eyes)
            path = "relevel" if checks["relevel"] else "upright"
        except refine.measure.NUMERIC:
            adjusted, checks = refine.static_review.evaluate(system)
            path = "six"
        adjusted, checks = refine._correct(system, ev.eyes, adjusted, checks)
    except refine.measure.NUMERIC as exc:
        raise ValueError("axis_mass_not_applied:" + str(exc)[:72]) from exc
    return dict(adjusted, review=dict(applied=True, path=path, checks=checks)), stats
