"""Distinguish row-wide photometric bands from local movement.

Only the registered two-wall path uses this check. A 6x6 mean change
must be predicted by spatially separate patches OUTSIDE its column
group before it may be called illumination. Never edit image data or
create disparity. The global exposure, both time halves, geometry and
reprojection checks still run. No frequency or camera position priors.
"""
import cv2
import numpy as np

from ...panels import need
from ...quality import scoped_motion as sm
from ...v19 import cold_extra, tracked_motion
from . import photometry

# 318 sample locations, every other pixel. The outer 3 at either end
# don't train a row model. Leave a 2-sample gap on both sides per tile,
# so even the raw 6x6 supports at a tile boundary cannot overlap.
_GROUP = np.clip((np.arange(318)-3)//26, 0, 11)
_POLLS = np.arange(12)
_OTHERS = np.array([_POLLS[_POLLS != i] for i in _POLLS])
_CORE = np.ones((3, 3), "u1")


def _occluded(delta, center, rows, means):
    """Recover a local change concealed by a signed illumination band.

    A -13 change under a +12 band can evade the raw frame test. For each
    tile of twelve, require a consensus of other tiles to ADD motion.
    A 3x3 core of adjacent 6x6 tests excludes isolated sensor noise.
    """
    others = means[:, _OTHERS]
    med = np.partition(others, 5, axis=2)[:, :, 5]
    strong = (abs(med-center) > 9.) & (abs(med-center) <= 18.)
    if not np.any(strong):
        return None
    strong &= (abs(others-med[:, :, None]) <= 4.).sum(2) >= 6
    if not np.any(strong):
        return None
    # Consecutive *sensor* rows, not ranks of the rows with hits.
    hit = np.zeros(delta.shape, "u1")
    hit[rows] = strong[:, _GROUP] & (abs(delta[rows]-med[:, _GROUP]) > 9.)
    return cv2.morphologyEx(hit, cv2.MORPH_OPEN, _CORE, borderType=cv2.BORDER_CONSTANT,
                            borderValue=0).astype(bool)


def residual(delta, hot):
    """Keep the original hot mask except supported low-amplitude row bands.

    Other patch medians must agree on sign across the sensor. Require an
    absolute bound as well as a small prediction error. The conservative
    original mask wins on sparse rows and ambiguous cases.
    """
    if not hot.any():
        return hot
    y, x = np.nonzero(hot)
    rows, inv = np.unique(y, return_inverse=True)
    # 12 independent blocks per row, with 22 usable samples per block.
    strips = delta[rows, 3:315].reshape(-1, 12, 26)[:, :, 2:-2]
    means = np.median(strips, axis=2)
    # No correction when independent blocks across the row disagree or
    # when too much of the sensor changed to distinguish a local effect.
    center = float(np.median(delta[::3, ::3]))
    need(abs(center) <= 4., "global_lighting_change")
    signal = delta[y, x] - center
    signs = np.sign(signal)
    # One vote per (row, group, sign), not per pixel.
    tag = 24*inv + 2*_GROUP[x] + (signal > 0)
    tags, first, lookup = np.unique(tag, return_index=True, return_inverse=True)
    direction = signs[first]
    data = (means[tags//24]-center)*direction[:, None]
    good = (data >= 4.) & (data <= 18.) & (_POLLS != _GROUP[x[first], None])
    count = good.sum(1)
    span = np.where(good, _POLLS, 0).max(1)-np.where(good, _POLLS, 12).min(1)
    eligible = (count >= 6) & (span >= 6)
    if not eligible.any():
        return hot
    ordered = np.sort(np.where(good, data, np.inf), axis=1)
    estimate = ordered[np.arange(len(count)), count//2]
    agree = good & (abs(data-estimate[:, None]) <= 4.)
    eligible &= (agree.sum(1) >= 6)
    eligible &= np.where(agree, _POLLS, 0).max(1)-np.where(agree, _POLLS, 12).min(1) >= 6
    # A fitted illumination trend is a nuisance term, just like the
    # frame-wide median. Retain the original nine-level motion budget on
    # held residuals, with no inflation for high sensor noise. A site may
    # use more than four levels ONLY if its own wider block also follows
    # the independently predicted direction. This block cannot supply
    # any of the six outside votes.
    local = data[np.arange(len(tags)), _GROUP[x[first]]]
    supported = (local >= 4.) & (abs(local-estimate) <= 4.)
    distance = abs(abs(signal)-estimate[lookup])
    weak = (eligible[lookup] & (abs(signal) <= 18.) &
            ((distance <= 4.) | (supported[lookup] & (distance <= 9.)
                                 & (abs(abs(signal)-local[lookup]) <= 9.))))
    result = hot.copy()
    result[y[weak], x[weak]] = False
    hidden = _occluded(delta, center, rows, means)
    if hidden is not None:
        result[hidden] = True
    return result


def cold(scan, frames, rays, trace):
    """Test all seven comparisons to the same endpoint. Do not fit away gain."""
    if scan._kernel is None or type(rays) is not sm.Rays or "project" in vars(rays):
        return scan.inspect(rays)
    need(scan._retained <= 1., "global_lighting_change")
    after = np.zeros_like(scan._hits)
    for eye, name in enumerate(tracked_motion.NAMES):
        if not scan._hits[eye].any():
            continue
        last = np.ascontiguousarray(frames[-1][name])
        seen = np.zeros(scan._hits.shape[1:], bool)
        for f in frames[:-1]:
            raw = np.ascontiguousarray(f[name])
            delta = cv2.subtract(raw, last, dtype=cv2.CV_16S)
            diff = cv2.boxFilter(delta, cv2.CV_32F, (6, 6), normalize=True)[3:-2:2, 3:-2:2]
            cells = diff[::3, ::3]
            center = float(np.median(cells))
            need(abs(center) <= 4., "global_lighting_change")
            sigma = max(1., 1.4826*float(np.median(abs(cells-center))))
            hot = abs(diff.astype(float)-center)/(9.*sigma) > 1.
            blocked = residual(diff, hot)
            if blocked.any():
                reference = cv2.boxFilter(raw, cv2.CV_32F, (6, 6), normalize=True)[3:-2:2, 3:-2:2]
                blocked = photometry.peers(diff, hot, blocked, reference, _GROUP)
            after[eye] |= blocked
            seen |= hot
        # Neither numerical rounding nor a backend mismatch can erase an
        # unaccounted motion peak. Fall back to the unaltered guard.
        if not np.array_equal(seen, scan._hits[eye]):
            return scan.inspect(rays)
    trace["light_rows"] = dict(original=int(scan._hits.sum()), retained=int(after.sum()))
    a, b = scan._kernel.project(after, rays)
    need((a | b).mean() < .08, "broad_motion")
    blocked = cv2.dilate(b, cold_extra.DISPARITIES, anchor=(95, 0))
    protected = cv2.dilate(blocked | a, cold_extra.WINDOW).astype(bool)
    need(protected.mean() < .22, "broad_motion")
    return sm.Zones(scan.score, scan._retained, protected)


class Guard(tracked_motion.Guard):
    """Apply the same row test to a packed new frame versus the raw anchor."""

    allow_empty_projection = True

    def filtered(self, flags, masks):
        if not flags or self.packed is None:
            return flags, masks
        # pg200_changes exposes the original normalized 6x6 differences.
        # Only the binary footprint is private scratch, never change raw.
        active = 0
        for eye in (0, 1):
            if flags & (1 << eye):
                changed = masks[eye, 3:-2:2, 3:-2:2]
                delta = self.packed.work[eye]
                blocked = residual(delta, changed)
                if blocked.any() and hasattr(self.packed, "baseline"):
                    levels = (self.packed.baseline >> (eye*16)) & 65535
                    reference = levels.astype("f")/36.
                    blocked = photometry.peers(delta, changed, blocked, reference, _GROUP)
                changed[:] = blocked
                if changed.any():
                    active |= 1 << eye
        return active, masks

    def before(self, raw):
        protection = self.changes(raw)
        if protection is None:
            return None
        # Keep the same release veto over the entire 28px guard. If only
        # that outer safety margin is touched, do not publish this frame.
        # The original immutable key can face fresh challenges next frame.
        tracked_motion.disjoint(protection, self.outline)
        margin = tracked_motion.expanded(protection)
        try:
            tracked_motion.disjoint(margin, self.outline)
        except ValueError as exc:
            if str(exc) == "motion_at_object":
                raise ValueError("motion_near_object") from exc
            raise
        return margin
