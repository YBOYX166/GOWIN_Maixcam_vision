"""Competing top boundaries on an open two-facet preview only.

Inputs come from the rejected full-range search. A strong transition is not
enough. Check ownership on both halves of the original discovery burst. This
component never returns a box, a height, a range, or a vote to display a model.
"""
from dataclasses import dataclass

import cv2
import numpy as np

from geometry_v11 import panels
from geometry_v11.panels import need


@dataclass(frozen=True)
class Swath:
    # Axis 0: independent halves, axis 1: samples along a common physical line.
    # Last axis: three inner taps, two bracketing the inner peak, mid-strip,
    # two bracketing the outer peak and three exterior taps.
    left: np.ndarray
    right: np.ndarray
    error: np.ndarray
    good: np.ndarray
    bins: np.ndarray


def _step(s, offset):
    x = np.diff(s.left[..., offset:offset+2], axis=-1)[..., 0]
    y = np.diff(s.right[..., offset:offset+2], axis=-1)[..., 0]
    both = np.sign(x)*np.minimum(np.abs(x), np.abs(y))*(x*y > 0.)
    return (both > 8.).astype(np.int8) - (both < -8.).astype(np.int8)


def _spread(mask):
    # Require support in separate parts of the line, never a sum over pixels
    # from just one logo, post or corner.
    parts = np.array_split(mask, 5)
    return int(sum(np.count_nonzero(q) >= 2 for q in parts))


def _vote(s, cells, eligible):
    both = np.all(s.good[..., cells] & eligible[..., cells], axis=0)
    common = both.any(axis=1)
    return (int(len(np.unique(s.bins[..., cells][both]))),
            int(common.sum()), _spread(common))


def decide(s, report):
    """All thresholds dimensionless, in luma codes or in original disparity px."""
    shape = s.left.shape
    need(shape == (2, 55, 11) and s.bins.shape == shape[1:] and
         all(x.shape == shape for x in (s.right, s.error, s.good)) and
         s.good.dtype == bool and all(np.isfinite(q).all() for q in
             (s.left, s.right, s.error, s.bins)), "unusable_swath")
    first, last = _step(s, 3), _step(s, 6)
    cross = (last[0] == last[1]) & (last[0] != 0)
    sign = 1 if np.count_nonzero(cross & (last[0] > 0))*2 >= cross.sum() else -1
    matched = cross & (last[0] == sign)
    alternative = np.maximum((first == 1).sum(1), (first == -1).sum(1))
    a, b = slice(0, 3), slice(-3, None)
    wall = _vote(s, a, abs(s.error) < .45)
    background = _vote(s, b, s.error < -.90)
    extension = (s.good[..., b] & (s.error[..., b] >= -.45)).sum(axis=2)
    early = (s.good[..., 5] & (abs(s.error[..., 5]) >= .90)).sum(axis=1)
    mismatch = np.abs(s.left-s.right)
    middle = np.median(mismatch[..., 5], axis=1)
    outside = np.median(mismatch[..., b], axis=(1, 2))
    # Background consensus must be spread and present in *both* halves.
    # A temporal veto also applies to an early step into depth or to a
    # coplanar/nearer surface persisting beyond the proposed occluding edge.
    report.update(paired=int(matched.sum()), bands=_spread(matched),
                  competing=int(alternative.max()), reverse=int((last == -sign).sum(1).max()),
                  wall=list(wall), background=list(background),
                  continuation=int((extension > 0).sum(1).max()), early=int(early.max()),
                  middle_dn=middle.round(3).tolist(), outside_dn=outside.round(3).tolist())
    need(matched.sum() >= .40*len(matched) and _spread(matched) >= 3
         and max((last == -sign).sum(1)) <= .10*len(matched), "split_optical_step")
    need(matched.sum() > alternative.max()+.10*len(matched), "competing_step")
    need(wall[0] >= 6 and wall[1] >= 12 and wall[2] >= 2, "missing_front")
    need(background[0] >= 4 and background[1] >= 6 and background[2] >= 2, "missing_recession")
    need((extension > 0).sum(1).max() <= 2 and early.max() <= 2, "contradictory_depth")
    need(np.all(outside > middle+2.), "no_stereo_break")


def swath(args, ev, halves, x0, x1):
    _, cam, patch, rotation, lo, hi, axis, side, _ = args
    need(axis == 1 and side == 1 and x1-x0 >= 8., "ineligible_pair")
    line = np.linspace(lo[0], hi[0], 63)[4:-4]
    points = x0+np.array([-16., -12., -8., -1.5, 1.5, 0., 0., 0., 0., 0., 0.])
    points[5] = .5*(x0+x1)
    points[6:] = x1+np.array([-1.5, 1.5, 8., 12., 16.])
    chart = np.empty((55, len(points), 2))
    chart[:, :, 0] = line[:, None]
    chart[:, :, 1] = points
    xyz = patch.center+patch.scale*chart@(patch.basis@rotation).T
    need((xyz[..., 2] > 0).all(), "censored_swath")
    uv = [panels.project(xyz, cam, i).astype("f") for i in range(2)]
    need(all(((p >= 1.) & (p < [638., 478.])).all() for p in uv), "censored_swath")
    pixels = [np.stack([cv2.remap(q[i], p, None, cv2.INTER_LINEAR)
                        for q in halves]) for i, p in enumerate(uv)]
    x, y = np.rint(uv[0]).astype(int).transpose(2, 0, 1)
    n = patch.normal
    expected = n[0]*(x-cam["cx"])/cam["fx"] + n[1]*(y-cam["cy"])/cam["fy"] + n[2]
    expected = expected*(cam["fx"]*cam["baseline_mm"]/patch.distance) + cam["d_cx"]
    need(np.all((expected > 1.) & (expected < 95.)), "unsupported_disparity")
    return Swath(*pixels, ev.med[1:3, y, x].astype(float)/64.-expected,
                 ev.pairs[1:3, y, x], (y//8)*80+x//8)


def rescue(scan, args, ev, frames, peaks, report):
    """Only after a real ambiguity. All normal and lower-border searches stay intact."""
    data, cam, patch, rotation, lo, hi, axis, side, radius = args
    need(data is ev.eyes and axis == 1 and side == 1 and radius == 12. and len(frames) == 8,
         "not_upper_contact")
    need(len(peaks) >= 2 and peaks[1][1] >= .90*peaks[0][1] and
         (len(peaks) == 2 or peaks[2][1] < .90*peaks[0][1]), "not_two_contenders")
    inner, outer = sorted([peaks[0][0], peaks[1][0]])
    report["gap_px"] = round(float(outer-inner), 3)
    need(outer-inner >= 8. and abs(outer-hi[1]) <= radius, "ineligible_pair")
    halves = [tuple(np.mean([f[name] for f in frames[i:i+4]], axis=0, dtype="f")
                    for name in ("left", "right")) for i in (0, 4)]
    decide(swath(args, ev, halves, inner, outer), report)
    high = hi.copy()
    high[1] = outer
    # Refit both halves independently using the exact original support, slope
    # and sharpness checks. A local result cannot extend the original range.
    result = [scan(eyes, cam, patch, rotation, lo, high, axis, side, 4.)
              for eyes in (data, *halves)]
    d, a = np.asarray(result)[:, :2].T
    need(np.isfinite(result).all() and np.max(abs(d-outer)) <= 1.5 and
         np.max(abs(d-hi[1])) <= radius and np.ptp(d) <= .75 and
         np.max(abs(a)) < .065 and np.ptp(a)*(hi[0]-lo[0]) < 2.,
         "unrepeatable_cap")
    report["confirmed"] = True
    return result[0]
