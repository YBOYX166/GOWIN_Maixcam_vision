"""Exact two-frame equivalent of the spatial exclusion test, with cached addresses.

No optical or disparity pixel is synthesized here. Only binary motion masks
use this address table. All four raw taps remain protected even at weight 0.
"""
import cv2
import numpy as np

from ..panels import need
from ..quality import scoped_motion as reference
from . import tracked_kernel


SHAPE = (reference.HEIGHT, reference.WIDTH)
NAMES = ("raw_left", "raw_right")
HALO = np.ones((9, 9), "u1")
TAPS = np.ones((2, 2), "u1")
DISPARITIES = np.ones((1, 96), "u1")
WINDOW = np.ones((29, 29), "u1")
OUTLINE = np.ones((57, 57), "u1")


class Address:
    """Replace four strided gathers per eye by an OR and one integer fetch."""

    def __init__(self, rays):
        self.rays = rays
        if type(rays) is reference.Rays and "_calibration_only" in vars(rays):
            from . import calibration_only
            table = calibration_only.lookup(rays)
            if table is not None:
                self.maps = table.maps()
                return
        self.maps = []
        for eye in (0, 1):
            index = rays.index[..., eye]
            usable = rays.usable[..., eye]
            yy, xx = np.divmod(index, SHAPE[1])
            if np.any(usable & ((xx == SHAPE[1]-1) | (yy == SHAPE[0]-1))):
                # Preserve the historical flat-address interpretation on an
                # unusual map with row wrap. A valid Q4 grid avoids that case.
                self.maps.append(None)
                continue
            table = np.stack((xx, yy), axis=2).astype("i2")
            table[~usable] = -1
            self.maps.append(table)

    def project(self, hot, eye):
        need(hot.shape == SHAPE and hot.dtype == np.uint8 and eye in (0, 1), "motion_grid")
        table = self.maps[eye]
        if table is None:
            return self.rays.project(hot, eye).astype("u1")
        any_tap = cv2.dilate(hot, TAPS, anchor=(0, 0), borderType=cv2.BORDER_CONSTANT,
                              borderValue=0)
        return cv2.remap(any_tap, table, None, cv2.INTER_NEAREST,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def hot_samples(anchor, current):
    """The exact threshold of scoped_motion.footprint without diagnostic reductions."""
    delta = cv2.subtract(anchor, current, dtype=cv2.CV_16S)
    values = cv2.boxFilter(delta, cv2.CV_32F, (6, 6), normalize=True)[3:-2:2, 3:-2:2]
    sparse = values[::3, ::3]
    center = float(np.median(sparse))
    # By definition every element retained by ~hot has normalized error
    # <= 1. Global lighting is therefore the only possible retained veto.
    need(abs(center) <= 4., "global_lighting_change")
    sigma = 1.4826*float(np.median(abs(sparse-center)))
    err = values.astype("f8")
    err -= center
    np.abs(err, out=err)
    err /= 9.*max(1., sigma)
    return err > 1.


def regions(model):
    """Compute the same integer polygons as Zones.disjoint in small crops."""
    result = []
    for key in ("left", "right"):
        poly = np.asarray(model[key], float)
        need(poly.shape == (8, 2) and np.isfinite(poly).all() and (poly >= 0.).all() and
             (poly <= [SHAPE[1]-1, SHAPE[0]-1]).all(), "clipped_hull")
        hull = cv2.convexHull(np.rint(poly).astype("i"))
        x, y, w, h = cv2.boundingRect(hull)
        mask = np.zeros((h, w), "u1")
        cv2.fillConvexPoly(mask, hull-np.array([x, y], "i"), 1)
        result.append((np.s_[y:y+h, x:x+w], mask))
    return result


def expanded(protected):
    # The 57 x 57 footprint is symmetric. Intersecting a dilated hull with
    # a mask equals intersecting the unmodified hull with the dilated mask.
    return cv2.dilate(protected.astype("u1", copy=False), OUTLINE)


def disjoint(margin, projected):
    for rect, body in projected:
        need(not np.any(margin[rect] & body), "motion_at_object")


class Guard:
    """The same static-motion scope as the cold path on every new candidate."""

    def __init__(self, anchor, rays, proposal, zones, *, packed=True):
        self.packed = (tracked_kernel.Threshold(anchor)
                       if packed and tracked_kernel.library() is not None else None)
        if self.packed is None:
            self.original = tuple(np.ascontiguousarray(anchor[k]) for k in NAMES)
        self.address = Address(rays)
        self.fixed = expanded(zones.excluded)
        self.outline = regions(proposal)

    allow_empty_projection = False

    def filtered(self, flags, masks):
        return flags, masks

    def changes(self, raw):
        if self.packed is not None:
            status, samples = self.filtered(*self.packed.samples(raw))
            if not status:
                return None
            masks = [self.address.project(cv2.dilate(samples[i], HALO), i)
                     if status & (1 << i) else samples[i] for i in range(2)]
        else:
            masks = self.portable(raw)
            if not masks:
                return None
        left, right = masks
        count = cv2.countNonZero(left | right)
        if not count and self.allow_empty_projection:
            # All changed RAW sites, including their dilation and all four
            # remap taps, are outside the calibrated rectified field of view.
            return None
        need(count/left.size < .08, "broad_motion")
        blocked = cv2.dilate(right, DISPARITIES, anchor=(95, 0))
        protected = cv2.dilate(blocked | left, WINDOW)
        need(0. < cv2.countNonZero(protected)/protected.size < .22, "broad_motion")
        return protected

    def portable(self, raw):
        masks = []
        changed = False
        for eye, name in enumerate(NAMES):
            # Preserve the exact order, 6x6 test, global offset and sigma.
            hot = hot_samples(self.original[eye], np.ascontiguousarray(raw[name]))
            mask = np.zeros(SHAPE, "u1")
            if hot.any():
                changed = True
                mask[3:-2:2, 3:-2:2] = hot
                mask = self.address.project(cv2.dilate(mask, HALO), eye)
            masks.append(mask)
        return masks if changed else None

    def before(self, raw):
        protection = self.changes(raw)
        if protection is None:
            return None
        margin = expanded(protection)
        disjoint(margin, self.outline)
        return margin

    def after(self, box, margin):
        projected = regions(box)
        disjoint(self.fixed, projected)
        if margin is not None:
            disjoint(margin, projected)
